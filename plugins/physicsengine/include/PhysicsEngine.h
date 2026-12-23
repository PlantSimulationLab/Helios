/** \file "PhysicsEngine.h" Primary header file for the physics engine plug-in, which simulates rigid-body dynamics with MuJoCo.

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

#ifndef HELIOS_PHYSICS_ENGINE_H
#define HELIOS_PHYSICS_ENGINE_H

#include "Context.h"

// Forward declarations of the MuJoCo types, so that including this header does not require the MuJoCo headers. Code that uses the model and data directly includes <mujoco/mujoco.h>.
struct mjModel_;
struct mjData_;
struct mjSpec_;

//! Settings of the physics simulation
struct PhysicsEngineParameters {
    //! Physics time step in seconds
    float timestep = 0.002f;
    //! MuJoCo integrator: "discrete", "implicitfast", "implicit", "Euler", or "RK4". The discrete integrator treats joint stiffness implicitly, so stiff short segments need no joint armature.
    std::string integrator = "discrete";
    //! MuJoCo constraint solver: "PGS", "Newton", or "CG". With the discrete integrator all three treat joint stiffness implicitly, and PGS is several times faster for articulations with thousands of links.
    std::string solver = "PGS";
    //! Time constant in seconds over which contact penetration is corrected. Smaller values let less of an articulation sink into kinematic bodies. Must be at least twice the time step.
    float contact_time_constant = 0.004f;
    //! Let the links of articulations collide with each other, within and across articulations, in addition to colliding with kinematic bodies. Linked pairs are skipped as listed in PhysicsArticulation::contact_exclusions.
    bool articulation_collisions = false;
    //! Distance in meters at which colliding articulation links start to push each other apart when articulation_collisions is enabled, so that they come to rest separated rather than slightly overlapping
    float articulation_collision_margin = 0.001f;
    //! When articulation_collisions is enabled, let links that overlap as the articulations were added stay overlapped: each such pair never collides, while every other pair of links does. Organs built through each other are then left as they are rather than pushed apart, and links cannot be pushed into each other afterward. The pairs are found once, in initialize(); getExcludedInitialOverlapCount() gives how many there are.
    bool keep_initial_link_overlaps = false;
    //! Let articulation links collide with the ground plane at z = 0, so that detached links come to rest on it
    bool ground_collisions = false;
    //! Sliding friction coefficient of contacts
    float friction = 0.5f;
    //! Sliding friction coefficient of contacts with the ground when ground_collisions is enabled. Zero (the default) leaves the ground frictionless when articulation_collisions is enabled, since its contacts then take the articulation links' frictionless contact model, so that a link that reaches the ground slides on indefinitely. A positive value gives ground contacts sliding, torsional, and rolling friction.
    float ground_friction = 0.f;
    //! Rolling friction of contacts with the ground in meters (the lever arm of the resisting torque), used when ground_friction is positive. Without it a sphere, such as a fallen fruit, rolls on the ground indefinitely; a few millimeters stops it as soil and grass would.
    float ground_rolling_friction = 0.f;
    //! Physics steps in a row that a joint's elastic moment must exceed its PhysicsLink::rupture_moment before the joint breaks, so that a transient spike (a branch whipping back) does not break it
    int rupture_persistence_steps = 3;
    //! Share of its damping a joint keeps once it has broken: the torn joint swings limp, damped enough to settle
    float broken_joint_damping_fraction = 0.05f;
    //! Capsules of articulation links thinner than this radius in meters, such as twigs, make soft contact with the geometry of loaded models (robots) instead of rigid contact. Zero, the default, keeps every contact rigid.
    /**
     * A soft contact is a spring and a damper on the depth by which a robot geom overlaps the capsule and on the speed at which they close, capped at soft_contact_max_force, acting equal and opposite on the two
     * bodies. A robot then pushes thin wood aside with a bounded force rather than meeting it as a rigid obstacle, as OrchardBench models twigs (Munn et al.), which can be used to compare with it. The capsules
     * still collide rigidly with kinematic boxes, the ground, and (with articulation_collisions) other links. getSoftContactForce() gives the total force in the last step.
     */
    float soft_contact_radius = 0.f;
    //! Stiffness in N/m of soft contacts, per pair of robot geom and capsule (OrchardBench: 1200)
    float soft_contact_stiffness = 1200.f;
    //! Damping in N*s/m of soft contacts while the robot geom and capsule close on each other (OrchardBench: 45)
    float soft_contact_damping = 45.f;
    //! Largest force in N of a soft contact, per pair of robot geom and capsule (OrchardBench: 30)
    float soft_contact_max_force = 30.f;
    //! Apply gravity
    bool gravity = true;
    //! Simulate each link welded to its parent (\ref PHYSICS_JOINT_WELDED) as part of the body of the nearest link above it that can move, or as part of the static world if none can, rather than as a body of its own.
    /**
     * The simulation is the same, since a welded link cannot move relative to that body, but much faster for plants whose wood is mostly rigid (PlantPhysicsParameters::rigid_internodes): MuJoCo otherwise computes the pose of every welded link and
     * tests its collision shapes on their own at every step. Links keep working as before, through getLinkPosition(), ContactSensor, and Context geometry, but a merged link has no MuJoCo body of its own: getLinkBodyID() gives the body that
     * carries it, and hasOwnBody() is false.
     */
    bool merge_welded_links = true;
    //! Size in megabytes of the MuJoCo memory arena of each instance, which holds the contacts, the constraints, and the solver's working memory. Zero chooses it automatically: 512 MB when articulation_collisions is enabled, and otherwise enough for the collision search between every pair of shapes.
    /**
     * The arena is allocated in full for every instance, so many instances of a large model can exhaust the memory the operating system will commit (on Windows, physical memory plus the page file) although little of each arena is used.
     * Set a smaller size when simulating many instances; mjData::maxuse_arena (see getMuJoCoData()) gives the most each instance has used. When the contacts or constraints do not fit, step() raises an error, but MuJoCo ends the program if
     * its solver runs out of working memory, so leave a wide margin above the largest use seen.
     */
    float memory_arena_megabytes = 0.f;
};

//! Type of a link collision shape
enum PhysicsShapeType {
    //! Cylinder with hemispherical ends along the local z-axis
    PHYSICS_SHAPE_CAPSULE,
    //! Sphere
    PHYSICS_SHAPE_SPHERE,
    //! Rectangular box
    PHYSICS_SHAPE_BOX,
    //! Ellipsoid
    PHYSICS_SHAPE_ELLIPSOID,
    //! Convex hull of a set of vertices
    PHYSICS_SHAPE_CONVEX_MESH
};

//! Collision shape attached to a link
struct PhysicsCollisionShape {
    //! Type of the shape
    PhysicsShapeType type = PHYSICS_SHAPE_SPHERE;
    //! Dimensions in meters. Capsule: x is the radius and y the half-length of the shaft. Sphere: x is the radius. Box and ellipsoid: half-sizes along each axis. Not used for a convex mesh.
    helios::vec3 size;
    //! Position of the shape center in the link frame
    helios::vec3 position;
    //! Orientation of the shape in the link frame as a unit quaternion (w,x,y,z)
    double orientation[4] = {1, 0, 0, 0};
    //! Vertices of a convex mesh in the link frame
    std::vector<helios::vec3> mesh_vertices;
    //! Color in the MuJoCo viewer
    helios::RGBcolor color = helios::make_RGBcolor(0.45f, 0.32f, 0.2f);
};

//! How a link is connected to its parent
enum PhysicsJointType {
    //! Rigidly attached to the parent
    PHYSICS_JOINT_WELDED,
    //! Elastic ball joint that resists rotation away from the rest pose
    PHYSICS_JOINT_BALL,
    //! Held rigidly to the parent until released by PhysicsEngine::detachLink(), after which the link and its descendants move freely. Each one adds six degrees of freedom and a constraint to the model.
    PHYSICS_JOINT_DETACHABLE,
    //! Elastic hinge that turns about PhysicsLink::hinge_axis only, and resists rotation away from the rest pose. It bends one way, as between two strips of a leaf blade.
    PHYSICS_JOINT_HINGE
};

//! One rigid link of an articulation
struct PhysicsLink {
    //! Name of the link, unique within the articulation
    std::string name;
    //! Kind of thing the link is, such as "wood", "fruit", or "leaf" for the links of a plant. ContactSensor reports contact with links by this label. An empty label is reported as "articulation".
    std::string label;
    //! Index of the parent link, or -1 if the link is a root and is fixed to the world
    int parent_index = -1;
    //! World-space position of the link frame origin in the rest pose
    helios::vec3 position;
    //! World-space orientation of the link frame in the rest pose as a unit quaternion (w,x,y,z)
    float qw = 1, qx = 0, qy = 0, qz = 0;
    //! Mass in kg
    float mass = 0;
    //! Principal moments of inertia about the link frame axes in kg*m^2
    helios::vec3 inertia_diagonal;
    //! Connection to the parent link. Ignored for roots.
    PhysicsJointType joint_type = PHYSICS_JOINT_WELDED;
    //! Point in the parent link frame where the link meets its parent. This is where a ball joint or hinge pivots, and where PhysicsEngine::splitTubesAtLink() parts a tube.
    helios::vec3 anchor_in_parent;
    //! Axis of a hinge in the link frame. Need not be a unit vector. Not used by other joints.
    helios::vec3 hinge_axis;
    //! Rotational spring stiffness in N*m/rad
    float stiffness = 0;
    //! Moment in N*m, in the link frame, that the spring of a ball joint or hinge exerts on the link in the rest pose. Zero, the default, makes the rest pose the one in which the spring is relaxed.
    /**
     * A link described in the pose it takes under its own weight, such as a leaf that already droops, sags a second time when the simulation applies gravity to it. Giving its joint the moment that balances
     * that weight keeps it where it is. A hinge uses only the component along its axis. For a ball joint the moment must turn the spring by less than 3 radians (moment divided by stiffness).
     * Preloads are left out when PhysicsEngineParameters::gravity is off, as there is then no weight to carry and they would lift the links out of the rest pose.
     */
    helios::vec3 spring_preload;
    //! Rotational damping in N*m*s/rad
    float damping = 0;
    //! Artificial joint inertia in kg*m^2 that is needed for stiff joints with integrators that apply joint springs explicitly. Zero adds none.
    float armature = 0;
    //! Maximum joint rotation in radians, either way for a hinge. Zero leaves the joint unlimited.
    float max_rotation = 0;
    //! Elastic moment in N*m (stiffness times the joint's bend from its rest pose) past which a ball joint breaks, as wood breaks past its modulus of rupture. Zero, the default, never breaks.
    /**
     * A broken joint loses its spring and most of its damping and is no longer limited, so the link and its descendants hang from it as from a hinge. Breaking is separate in each simulation instance, and resetInstance()
     * restores the joint. See PhysicsEngineParameters::rupture_persistence_steps and PhysicsEngineParameters::broken_joint_damping_fraction.
     */
    float rupture_moment = 0;
    //! Collision shapes of the link
    std::vector<PhysicsCollisionShape> shapes;
};

//! Tree of rigid links connected by joints
struct PhysicsArticulation {
    //! Name of the articulation, unique within the simulation
    std::string name;
    //! Links ordered so that every parent precedes its children
    std::vector<PhysicsLink> links;
    //! Pairs of link indices that never collide. Only used when PhysicsEngineParameters::articulation_collisions is enabled. MuJoCo does not filter contacts with a parent that is fixed to the world or held by a detachable joint, so such pairs must be listed explicitly.
    std::vector<std::pair<uint, uint>> contact_exclusions;
};

//! Rigid-body physics simulation with the MuJoCo engine
/**
 * The plug-in is deliberately specific to MuJoCo: getMuJoCoModel() and getMuJoCoData() give direct access to the model and state for anything the class does not wrap.
 * The MuJoCo state is the source of truth. The Context is only a copy of it for rendering and other plug-ins, updated when updateContextGeometry() is called.
 *
 * One compiled model can have many independently stepped instances (see createInstance()), which is how environments are run in parallel.
 */
class PhysicsEngine {
public:
    //! Constructor
    /**
     * \param[in] context Pointer to the Helios context holding the geometry that follows the simulation.
     */
    explicit PhysicsEngine(helios::Context *context);

    //! Destructor
    ~PhysicsEngine();

    PhysicsEngine(const PhysicsEngine &) = delete;
    PhysicsEngine &operator=(const PhysicsEngine &) = delete;

    //! Self-test
    /**
     * \return 0 if test was successful, 1 if test failed.
     */
    static int selfTest(int argc = 0, char **argv = nullptr);

    //! Add an articulation to the simulation. Must be called before initialize().
    /**
     * \param[in] articulation Description of the articulation.
     * \return ID of the articulation.
     */
    uint addArticulation(const PhysicsArticulation &articulation);

    //! Add a kinematic box to the simulation, and a matching box object to the Context. Must be called before initialize().
    /**
     * \param[in] center Initial position of the box center.
     * \param[in] size Edge lengths of the box along x, y, and z.
     * \param[in] color Color of the Context box object.
     * \return ID of the kinematic box, used to move it with setKinematicBoxPosition().
     */
    uint addKinematicBox(const helios::vec3 &center, const helios::vec3 &size, const helios::RGBcolor &color = helios::make_RGBcolor(0.9f, 0.35f, 0.1f));

    //! Load a model from an MJCF or URDF file and add it to the simulation. Must be called before initialize().
    /**
     * Its geometry collides with articulations but not with itself, kinematic boxes, or other loaded models. Everything named in the file is given the prefix, so several copies can be loaded.
     * \param[in] filename Path of the MJCF or URDF file.
     * \param[in] prefix Text added to the start of every name in the model. Must be unique within the simulation and not empty.
     * \param[in] position Position in the world of the model's origin.
     * \param[in] yaw_degrees Rotation of the model about the world z-axis in degrees.
     * \param[in] gravity_compensation Cancel gravity on every body of the model, as a robot controller does.
     */
    void addModelFile(const std::string &filename, const std::string &prefix, const helios::vec3 &position = helios::nullorigin, float yaw_degrees = 0.f, bool gravity_compensation = false);

    //! Add a position servo to a joint of a loaded model. Must be called before initialize().
    /**
     * \param[in] joint_name Name of the joint, including the prefix given to addModelFile().
     * \param[in] stiffness Proportional gain, in N*m/rad for a hinge or N/m for a slide.
     * \param[in] damping Derivative gain, in N*m*s/rad for a hinge or N*s/m for a slide.
     * \param[in] force_limit Largest torque or force the servo can apply. Zero leaves it unlimited.
     * \param[in] armature Inertia of the motor reflected through its gearing, in kg*m^2 for a hinge or kg for a slide. On a real robot this usually far exceeds the inertia of the light links near the tool. The simulation is only stable when damping * timestep / (link inertia + armature) is well below one, so a stiff servo on a light link needs it.
     */
    void addPositionServo(const std::string &joint_name, float stiffness, float damping, float force_limit = 0.f, float armature = 0.f);

    //! Add a force and torque sensor at a point on a body of a loaded model. Must be called before initialize().
    /**
     * It measures what the body exerts on its parent, as a wrist force/torque sensor does, including the weight of the body and its descendants. The reading is in MuJoCo's sensor data, under the names \c name_force and \c name_torque, in a frame aligned with the body.
     * The reading is only reliable while the joints are at rest: with the discrete integrator and damped joints it has an error while they move, measured at about 0.3 N on a tool moving at 0.1 m/s. Use getExternalContactForce() to measure contact during motion.
     * \param[in] name Name of the sensor.
     * \param[in] body_name Name of the body, including the prefix given to addModelFile().
     * \param[in] position Position of the sensor in the body frame.
     */
    void addForceTorqueSensor(const std::string &name, const std::string &body_name, const helios::vec3 &position = helios::nullorigin);

    //! Make a Context object follow a link rigidly. Must be called before initialize().
    /**
     * \param[in] objID ID of the Context object.
     * \param[in] articulationID ID of the articulation returned by addArticulation().
     * \param[in] link_index Index of the link within the articulation.
     */
    void bindObjectToLink(uint objID, uint articulationID, uint link_index);

    //! Make a Context object follow a body of a loaded model rigidly. Must be called before initialize().
    /**
     * The object must be placed where the body is in the model's initial state, so that it moves with the body from there.
     * \param[in] objID ID of the Context object.
     * \param[in] body_name Name of the body, including the prefix given to addModelFile().
     */
    void bindObjectToBody(uint objID, const std::string &body_name);

    //! Make each node of a Context tube object follow a link, so that the tube bends with the articulation. Must be called before initialize().
    /**
     * \param[in] objID ID of the Context tube object.
     * \param[in] articulationID ID of the articulation returned by addArticulation().
     * \param[in] node_link_indices Index of the link that each tube node follows.
     */
    void bindTubeNodesToLinks(uint objID, uint articulationID, const std::vector<uint> &node_link_indices);

    //! Make each vertex of a Context polymesh object follow a link, so that the mesh bends with the articulation. Must be called before initialize().
    /**
     * Facets that meet at a vertex stay joined however the links move. The object must have shared vertices (see helios::Context::getPolymeshObjectVertices()). Vertex normals are not recomputed as the mesh bends.
     * \param[in] objID ID of the Context polymesh object.
     * \param[in] articulationID ID of the articulation returned by addArticulation().
     * \param[in] vertex_link_indices Index of the link that each vertex follows, parallel to helios::Context::getPolymeshObjectVertices().
     */
    void bindPolymeshVerticesToLinks(uint objID, uint articulationID, const std::vector<uint> &vertex_link_indices);

    //! Build and compile the MuJoCo model from what was added, and create the first simulation instance
    /**
     * \param[in] params Settings of the simulation.
     */
    void initialize(const PhysicsEngineParameters &params = PhysicsEngineParameters());

    //! Create another simulation instance of the compiled model, starting from the initial state
    /**
     * Instances share the model and have entirely separate state. Instance 0 is created by initialize(). A new instance starts in the pose set by setResetPose(), if one was set.
     * \return ID of the new instance.
     */
    uint createInstance();

    //! Get the number of simulation instances
    [[nodiscard]] uint getInstanceCount() const;

    //! Return an instance to its initial state
    /**
     * Every joint returns to the pose set by setResetPose(), or to the pose the model was built in if none was set, with no velocity. Detached links are attached again.
     * \param[in] instance ID of the simulation instance.
     */
    void resetInstance(uint instance = 0);

    //! Make the current joint positions of an instance the pose that resetInstance() returns every instance to
    /**
     * Use it after letting a plant settle under gravity, so that every episode starts from rest rather than from the pose the plant was built in, which swings as it settles. Velocities are not kept: instances reset to the pose at rest.
     * \param[in] instance ID of the simulation instance whose pose is kept.
     */
    void setResetPose(uint instance = 0);

    //! Return resetInstance() to the pose the model was built in
    void clearResetPose();

    //! Release a link that has a detachable joint, so that it and its descendants move freely
    /**
     * This takes effect in one instance only, and needs no change to the model, so instances can each detach different links. Resetting the instance restores the joint.
     * \param[in] articulationID ID of the articulation returned by addArticulation().
     * \param[in] link_index Index of the link within the articulation. Its joint type must be \ref PHYSICS_JOINT_DETACHABLE.
     * \param[in] instance ID of the simulation instance.
     */
    void detachLink(uint articulationID, uint link_index, uint instance = 0);

    //! Check whether a link with a detachable joint has been released
    /**
     * \param[in] articulationID ID of the articulation returned by addArticulation().
     * \param[in] link_index Index of the link within the articulation. Its joint type must be \ref PHYSICS_JOINT_DETACHABLE.
     * \param[in] instance ID of the simulation instance.
     */
    [[nodiscard]] bool isLinkDetached(uint articulationID, uint link_index, uint instance = 0) const;

    //! Get the force in the constraint holding a link with a detachable joint to its parent, in the last step
    /**
     * This is what breaks the connection in reality, such as the pull on a fruit's stem. Compare it with a limit and call detachLink() to model a connection that fails under load.
     * \param[in] articulationID ID of the articulation returned by addArticulation().
     * \param[in] link_index Index of the link within the articulation. Its joint type must be \ref PHYSICS_JOINT_DETACHABLE.
     * \param[in] instance ID of the simulation instance.
     * \return Force in N, or zero if the link has been released.
     */
    [[nodiscard]] float getDetachableLinkLoad(uint articulationID, uint link_index, uint instance = 0) const;

    //! Release a link with a detachable joint by itself as soon as the load holding it passes a force, such as a fruit whose stem fails
    /**
     * After every physics step, the load given by getDetachableLinkLoad() is compared with the force, and the link is detached when it is larger. The load at that step can still be read with getDetachableLinkLoad() until the next step.
     * The force is kept when the instance is reset, so it applies to every episode until it is changed or cleared.
     * \param[in] articulationID ID of the articulation returned by addArticulation().
     * \param[in] link_index Index of the link within the articulation. Its joint type must be 
ef PHYSICS_JOINT_DETACHABLE.
     * \param[in] force Load in N above which the link is released. Must be positive.
     * \param[in] instance ID of the simulation instance.
     */
    void setDetachForce(uint articulationID, uint link_index, float force, uint instance = 0);

    //! Stop releasing any link by load in an instance, undoing setDetachForce()
    /**
     * \param[in] instance ID of the simulation instance.
     */
    void clearDetachForces(uint instance = 0);

    //! Get the number of links that have been released by load (setDetachForce()) since the instance was created or last reset
    /**
     * \param[in] instance ID of the simulation instance.
     */
    [[nodiscard]] uint getLoadDetachmentCount(uint instance = 0) const;

    //! Split any Context tube object that spans a link and its parent, so that the part following the link separates cleanly when the link is detached
    /**
     * Without this, the tube segment between the link and its parent would stretch as they part. The split changes the Context, so it applies to every instance rendered from then on, and is not undone by resetInstance().
     * \param[in] articulationID ID of the articulation returned by addArticulation().
     * \param[in] link_index Index of the link within the articulation.
     */
    void splitTubesAtLink(uint articulationID, uint link_index);

    //! Set the position and velocity of a kinematic box. They take effect at the next step.
    /**
     * The box is placed at the given center and then moves at the given velocity, which is held through every step until
     * the next call. Giving the box's true velocity matters: contacts are resolved against the box's velocity, so a box
     * that is repositioned each step with zero velocity lets what it touches sink into it.
     * \param[in] boxID ID of the box returned by addKinematicBox().
     * \param[in] center New position of the box center.
     * \param[in] velocity Velocity of the box in m/s.
     * \param[in] instance ID of the simulation instance.
     */
    void setKinematicBoxPosition(uint boxID, const helios::vec3 &center, const helios::vec3 &velocity, uint instance = 0);

    //! Advance one simulation instance
    /**
     * \param[in] step_count Number of physics time steps to take.
     * \param[in] instance ID of the simulation instance.
     */
    void step(uint step_count = 1, uint instance = 0);

    //! Advance all simulation instances, in parallel
    /**
     * \param[in] step_count Number of physics time steps to take in each instance.
     * \param[in] thread_count Number of threads to use. Zero uses one per hardware thread.
     */
    void stepInstances(uint step_count = 1, uint thread_count = 0);

    //! Move the Context geometry that follows the simulation to the poses of one instance
    /**
     * Only geometry whose body has moved since the last call is touched. To find quickly what moved, as a renderer can, call Context::markGeometryClean() after each frame so that the Context's dirty flags mark only those primitives.
     * \param[in] instance ID of the simulation instance.
     */
    void updateContextGeometry(uint instance = 0);

    //! Get the number of bodies whose motion moves Context geometry: the links of articulations, kinematic boxes, and bodies of loaded models given geometry with bindObjectToBody()
    [[nodiscard]] uint getDisplayBodyCount() const;

    //! Get the MuJoCo names of the bodies whose motion moves Context geometry, in the order of getDisplayBodyPoses()
    [[nodiscard]] std::vector<std::string> getDisplayBodyNames() const;

    //! Get the world pose of every body whose motion moves Context geometry, for recording how a simulation looked
    /**
     * The poses are those found at the start of the last step, which are what updateContextGeometry() shows.
     * \param[out] poses getDisplayBodyCount() poses of 7 numbers each: x, y, z, then the orientation as a unit quaternion w, x, y, z.
     * \param[in] instance ID of the simulation instance.
     */
    void getDisplayBodyPoses(float *poses, uint instance = 0) const;

    //! Show a recorded pose of every body whose motion moves Context geometry, by moving that geometry (updateContextGeometry())
    /**
     * This is for showing, such as drawing the frames of a movie from poses recorded with getDisplayBodyPoses(), possibly in another simulator of the same scene. The joint state of the instance is not changed, but the body poses MuJoCo found are overwritten until the next step or reset, so an instance used for this should only be used for showing.
     * \param[in] poses getDisplayBodyCount() poses of 7 numbers each, as getDisplayBodyPoses() gives them. The quaternions need not be normalized.
     * \param[in] instance ID of the simulation instance.
     */
    void showDisplayBodyPoses(const float *poses, uint instance = 0);

    //! Set how far a body has to move before updateContextGeometry() moves its geometry
    /**
     * Small motion that nothing would notice still costs a renderer the update of that geometry, which adds up when switching between simulation instances that differ only slightly.
     * \param[in] tolerance Largest change in meters of a body's pose that is ignored, in its translation and in the entries of its rotation matrix (roughly radians). Zero, the default, moves geometry on any change.
     */
    void setContextUpdateTolerance(float tolerance);

    //! Write the compiled model in MuJoCo MJCF format, so it can be opened in the MuJoCo viewer
    /**
     * \param[in] filename Path of the output file (should have .xml extension).
     */
    void writeMJCF(const std::string &filename) const;

    //! Get the compiled MuJoCo model, for direct use of the MuJoCo API
    [[nodiscard]] mjModel_ *getMuJoCoModel() const;

    //! Get the MuJoCo model one simulation instance runs on
    /**
     * This is the shared model of getMuJoCoModel() until a joint of the instance breaks (PhysicsLink::rupture_moment); from then until resetInstance() the instance runs on its own copy, in which its broken joints have no spring. Anything that
     * computes dynamics on the instance's data (such as mj_forward()) should use this model.
     * \param[in] instance ID of the simulation instance.
     */
    [[nodiscard]] mjModel_ *getMuJoCoModel(uint instance) const;

    //! Get the MuJoCo state of an instance, for direct use of the MuJoCo API
    /**
     * \param[in] instance ID of the simulation instance.
     */
    [[nodiscard]] mjData_ *getMuJoCoData(uint instance = 0) const;

    //! Get the simulated time in seconds since the instance was created or reset
    /**
     * \param[in] instance ID of the simulation instance.
     */
    [[nodiscard]] float getSimulationTime(uint instance = 0) const;

    //! Get the physics time step in seconds
    [[nodiscard]] float getTimestep() const;

    //! Get the total number of articulation links in the simulation
    [[nodiscard]] uint getLinkCount() const;

    //! Get the number of articulations added with addArticulation()
    [[nodiscard]] uint getArticulationCount() const;

    //! Get the number of links of an articulation
    /**
     * \param[in] articulationID ID of the articulation returned by addArticulation().
     */
    [[nodiscard]] uint getArticulationLinkCount(uint articulationID) const;

    //! Get the label of an articulation link, as given in PhysicsLink::label
    /**
     * \param[in] articulationID ID of the articulation returned by addArticulation().
     * \param[in] link_index Index of the link within the articulation.
     */
    [[nodiscard]] std::string getLinkLabel(uint articulationID, uint link_index) const;

    //! Get the MuJoCo body ID of the body that carries an articulation link, for direct use of the MuJoCo API
    /**
     * This is the link's own body, unless the link is welded to its parent and was merged into the body of a link above it, or into the world body (0), by PhysicsEngineParameters::merge_welded_links; hasOwnBody() tells which.
     * \param[in] articulationID ID of the articulation returned by addArticulation().
     * \param[in] link_index Index of the link within the articulation.
     */
    [[nodiscard]] int getLinkBodyID(uint articulationID, uint link_index) const;

    //! Check whether an articulation link is simulated as a MuJoCo body of its own, rather than merged into the body of a link above it or into the world (PhysicsEngineParameters::merge_welded_links)
    /**
     * \param[in] articulationID ID of the articulation returned by addArticulation().
     * \param[in] link_index Index of the link within the articulation.
     */
    [[nodiscard]] bool hasOwnBody(uint articulationID, uint link_index) const;

    //! Find the articulation link that a MuJoCo collision shape (geom) belongs to
    /**
     * \param[in] geom_ID MuJoCo geom ID, such as one of the two geoms of a contact.
     * \param[out] articulationID ID of the articulation of the link, when there is one.
     * \param[out] link_index Index of the link within the articulation, when there is one.
     * \return Whether the geom belongs to an articulation link. Kinematic boxes, the ground, and loaded models do not.
     */
    bool getGeomLink(int geom_ID, uint &articulationID, uint &link_index) const;

    //! Get the number of contacts found in the last step
    /**
     * \param[in] instance ID of the simulation instance.
     */
    [[nodiscard]] uint getContactCount(uint instance = 0) const;

    //! Get the largest displacement of any articulation link from its rest position, in meters
    /**
     * \param[in] instance ID of the simulation instance.
     */
    [[nodiscard]] float getMaxLinkDisplacement(uint instance = 0) const;

    //! Get the largest speed of any articulation link in m/s, which falls to zero as the articulations come to rest
    /**
     * \param[in] instance ID of the simulation instance.
     */
    [[nodiscard]] float getMaxLinkSpeed(uint instance = 0) const;

    //! Get the deepest penetration of an articulation into a kinematic box or loaded model among the contacts of the last step, in meters
    /**
     * \param[in] instance ID of the simulation instance.
     */
    [[nodiscard]] float getMaxKinematicBoxPenetration(uint instance = 0) const;

    //! Get the number of contacts between articulation links that overlap by more than a given depth, among the contacts of the last step
    /**
     * Links only collide with each other when PhysicsEngineParameters::articulation_collisions is enabled; otherwise the count is zero. Overlap is measured between the collision shapes, not the Context geometry.
     * Right after initialize() the count is that of the articulations as they were added.
     * \param[in] min_depth Overlap depth in meters below which a contact is not counted.
     * \param[in] instance ID of the simulation instance.
     */
    [[nodiscard]] uint getLinkOverlapCount(float min_depth = 0.f, uint instance = 0) const;

    //! Get the deepest overlap between two articulation links among the contacts of the last step, in meters
    /**
     * \param[in] instance ID of the simulation instance.
     */
    [[nodiscard]] float getMaxLinkOverlapDepth(uint instance = 0) const;

    //! Get the number of pairs of links that were overlapping as the articulations were added, and so never collide with each other
    /**
     * Zero unless PhysicsEngineParameters::articulation_collisions and PhysicsEngineParameters::keep_initial_link_overlaps are both enabled.
     */
    [[nodiscard]] uint getExcludedInitialOverlapCount() const;

    //! Get the total force on an articulation from kinematic boxes and loaded models, among the contacts of the last step
    /**
     * \param[in] articulationID ID of the articulation returned by addArticulation().
     * \param[in] instance ID of the simulation instance.
     * \return Force on the articulation in N, in the world frame.
     */
    [[nodiscard]] helios::vec3 getExternalContactForce(uint articulationID, uint instance = 0) const;

    //! Get the current world position of an articulation link
    /**
     * \param[in] articulationID ID of the articulation returned by addArticulation().
     * \param[in] link_index Index of the link within the articulation.
     * \param[in] instance ID of the simulation instance.
     */
    [[nodiscard]] helios::vec3 getLinkPosition(uint articulationID, uint link_index, uint instance = 0) const;

    //! Get the current world position of a point fixed to an articulation link
    /**
     * The point moves rigidly with the link, so this is where a point on the link's surface or axis is now.
     * \param[in] articulationID ID of the articulation returned by addArticulation().
     * \param[in] link_index Index of the link within the articulation.
     * \param[in] rest_point Position of the point in world coordinates when the link is in its rest pose (PhysicsLink::position and orientation).
     * \param[in] instance ID of the simulation instance.
     */
    [[nodiscard]] helios::vec3 getLinkPointPosition(uint articulationID, uint link_index, const helios::vec3 &rest_point, uint instance = 0) const;

    //! Check whether a link's joint has broken (see PhysicsLink::rupture_moment)
    /**
     * \param[in] articulationID ID of the articulation returned by addArticulation().
     * \param[in] link_index Index of the link within the articulation.
     * \param[in] instance ID of the simulation instance.
     */
    [[nodiscard]] bool isLinkBroken(uint articulationID, uint link_index, uint instance = 0) const;

    //! Get the number of joints broken in a simulation instance since it was created or last reset
    /**
     * \param[in] instance ID of the simulation instance.
     */
    [[nodiscard]] uint getBrokenLinkCount(uint instance = 0) const;

    //! Get the total magnitude in N of the soft contact forces (PhysicsEngineParameters::soft_contact_radius) in the last physics step of an instance
    /**
     * \param[in] instance ID of the simulation instance.
     */
    [[nodiscard]] float getSoftContactForce(uint instance = 0) const;

    //! Get the rupture moment of a link's joint in N*m (PhysicsLink::rupture_moment); zero if it never breaks
    [[nodiscard]] float getLinkRuptureMoment(uint articulationID, uint link_index) const;

    //! Turn breaking of joints on or off for every instance (on by default). With it off, joints bend past their rupture moment without breaking, for example while a plant settles under gravity.
    void setBreakageEnabled(bool enabled);

    //! Check whether joints break past their rupture moment (see setBreakageEnabled())
    [[nodiscard]] bool isBreakageEnabled() const;

    //! Disable informational messages
    void disableMessages();

    //! Enable informational messages
    void enableMessages();

private:
    struct ArticulationRecord {
        PhysicsArticulation description;
        std::vector<int> link_body_IDs; // MuJoCo body ID of the body that carries each link: its own, its host's, or the world (0)
        std::vector<int> link_host; // index of the link whose body carries each link: the link itself if it has its own body, or -1 for the world
        std::vector<helios::vec3> link_offset; // position of each link in the frame of the body that carries it
        std::vector<size_t> link_rest_pose_indices;
        std::vector<int> link_detach_equality_IDs; // MuJoCo equality ID of each detachable link, otherwise -1
    };

    struct ModelFileRecord {
        std::string filename;
        std::string prefix;
        helios::vec3 position;
        float yaw_degrees;
        bool gravity_compensation;
    };

    struct ServoRequest {
        std::string joint_name;
        float stiffness;
        float damping;
        float force_limit;
        float armature;
    };

    struct SensorRequest {
        std::string name;
        std::string body_name;
        helios::vec3 position;
    };

    struct ObjectBodyRequest {
        uint objID;
        std::string body_name;
    };

    struct BoxRecord {
        helios::vec3 center;
        helios::vec3 size;
        uint objID;
        int body_ID = -1;
        int qpos_address = -1; // first of the box's three slide joints
        int dof_address = -1;
    };

    // A link released by itself when the load holding it passes a force
    struct DetachForce {
        int equality_ID;
        float force;
    };

    // State of one simulation instance
    struct Instance {
        mjData_ *data = nullptr;
        std::vector<helios::vec3> box_velocities;
        std::vector<DetachForce> detach_forces;
        uint load_detachments = 0; // links released by load since the instance was created or reset
        mjModel_ *own_model = nullptr; // the instance's own copy of the model once a joint has broken, with its broken joints unsprung; otherwise it runs on the shared model
        std::vector<char> broken; // per entry of breakable_joints
        std::vector<int> overloaded_steps; // consecutive steps each breakable joint has been past its rupture moment
        uint broken_count = 0;
        float soft_contact_force = 0.f; // total of the soft contact forces in the last step
    };

    // Soft contact between robot geoms and thin capsules (PhysicsEngineParameters::soft_contact_radius)
    std::vector<int> soft_robot_geoms;
    std::vector<int> soft_capsule_geoms;
    float soft_contact_stiffness = 1200.f;
    float soft_contact_damping = 45.f;
    float soft_contact_max_force = 30.f;
    void applySoftContacts(Instance &instance) const;

    // A joint that breaks past its rupture moment
    struct BreakableJoint {
        uint articulationID;
        uint link_index;
        int joint_ID;
        int qpos_address;
        int dof_address;
        float rupture_moment;
    };
    std::vector<BreakableJoint> breakable_joints;
    int rupture_persistence_steps = 3;
    float broken_joint_damping_fraction = 0.05f;
    bool breakage_enabled = true;

    // The model an instance runs on: its own copy once a joint has broken, otherwise the shared one
    [[nodiscard]] mjModel_ *instanceModel(const Instance &instance) const;
    void checkRupture(Instance &instance) const;
    void breakJoint(Instance &instance, size_t breakable) const;

    // Rest pose of a MuJoCo body, against which its current pose gives the rigid motion applied to its geometry
    struct BodyRestPose {
        int body_ID;
        helios::vec3 position;
        float rotation[9]; // row-major
    };

    struct ObjectLinkRequest {
        uint objID;
        uint articulationID;
        uint link_index;
    };

    struct TubeLinkRequest {
        uint objID;
        uint articulationID;
        std::vector<uint> node_link_indices;
    };

    struct PolymeshLinkRequest {
        uint objID;
        uint articulationID;
        std::vector<uint> vertex_link_indices;
    };

    struct PrimitiveBinding {
        uint UUID;
        size_t rest_pose_index;
        float rest_transform[16];
    };

    //! A Context object whose primitives are all bound to one body, whose own transform is moved with them
    struct ObjectBinding {
        uint objID;
        size_t rest_pose_index;
        float rest_transform[16];
    };

    struct TubeBinding {
        uint objID;
        std::vector<size_t> node_rest_pose_index;
        std::vector<helios::vec3> node_local_position;
    };

    struct PolymeshBinding {
        uint objID;
        std::vector<size_t> vertex_rest_pose_index;
        std::vector<helios::vec3> vertex_local_position;
    };

    [[nodiscard]] std::string buildMJCF(const PhysicsEngineParameters &params) const;
    void attachModelFiles(const PhysicsEngineParameters &params);
    void addServosAndSensors();
    void excludeInitialLinkOverlaps();
    void applySpringPreloads();
    void computeLinkHosts(bool merge_welded_links);
    void writeLinkBody(std::ostringstream &xml, std::ostringstream &assets, const ArticulationRecord &record, size_t link_index, const std::vector<std::vector<size_t>> &children, const std::vector<std::vector<size_t>> &members, int depth) const;
    void writeLinkShapes(std::ostringstream &xml, std::ostringstream &assets, const ArticulationRecord &record, size_t link_index, int host, const std::string &indent) const;
    [[nodiscard]] std::string hostBodyName(const ArticulationRecord &record, size_t link_index) const;
    [[nodiscard]] helios::vec3 linkWorldPosition(const mjData_ *data, const ArticulationRecord &record, size_t link_index) const;
    void bindContextGeometry();
    void bindObjectPrimitives(uint objID, size_t rest_pose_index);
    size_t addRestPose(int body_ID);
    void stepInstance(Instance &instance, uint step_count) const;
    void applyResetPose(Instance &instance) const;
    [[nodiscard]] int detachEqualityID(uint articulationID, uint link_index, const std::string &method) const;
    [[nodiscard]] float equalityLoad(const mjData_ *data, int equality_ID) const;
    void checkSimulationHealth(const mjData_ *data) const;
    [[nodiscard]] bool isLinkContact(const mjData_ *data, int contact_index) const;
    void requireInitialized(const std::string &method) const;
    void requireNotInitialized(const std::string &method) const;
    [[nodiscard]] const Instance &getInstance(uint instance, const std::string &method) const;
    void requireLink(uint articulationID, uint link_index, const std::string &method) const;

    helios::Context *context;

    std::vector<ArticulationRecord> articulations;
    std::vector<BoxRecord> boxes;
    std::vector<ObjectLinkRequest> object_link_requests;
    std::vector<TubeLinkRequest> tube_link_requests;
    std::vector<PolymeshLinkRequest> polymesh_link_requests;
    std::vector<ModelFileRecord> model_files;
    std::vector<ServoRequest> servo_requests;
    std::vector<SensorRequest> sensor_requests;
    std::vector<ObjectBodyRequest> object_body_requests;

    std::vector<BodyRestPose> rest_poses;
    std::vector<int> display_body_IDs; // the bodies of rest_poses, each once, in order of first appearance
    std::vector<std::array<float, 16>> synced_transforms; // rigid motion of each rest pose that the Context geometry shows, empty before the first updateContextGeometry()
    float context_update_tolerance = 0.f;
    std::vector<PrimitiveBinding> primitive_bindings;
    std::vector<ObjectBinding> object_bindings;
    std::vector<TubeBinding> tube_bindings;
    std::vector<PolymeshBinding> polymesh_bindings;
    std::vector<char> body_is_external; // indexed by MuJoCo body ID: true for kinematic boxes and bodies of loaded models
    std::vector<int> geom_link_articulation; // indexed by MuJoCo geom ID: the articulation of the link the geom belongs to, otherwise -1
    std::vector<int> geom_link_index; // indexed by MuJoCo geom ID: the index of the link the geom belongs to, otherwise -1

    std::string mjcf_text; // MJCF model that was compiled, before any exclusions excludeInitialLinkOverlaps() added to the spec
    uint excluded_initial_overlaps = 0; // pairs of links excluded from colliding because they overlapped as built

    mjSpec_ *spec = nullptr; // kept for writing models with loaded files
    std::vector<mjSpec_ *> model_file_specs; // each is attached to spec, which refers to it until both are deleted
    mjModel_ *model = nullptr;
    std::vector<Instance> instances;
    std::vector<double> reset_qpos; // joint positions resetInstance() returns to, empty for the pose the model was built in

    bool printmessages = true;
};

#endif
