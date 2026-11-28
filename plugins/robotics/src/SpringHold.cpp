/** \file "SpringHold.cpp" Springs that hold a body where an end effector has it, shared by VacuumCup and ParallelGripper.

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

#include "SpringHold.h"

using namespace helios;

namespace robotics_internal {

    namespace {
        vec3 toVec3(const mjtNum *p) {
            return make_vec3(float(p[0]), float(p[1]), float(p[2]));
        }
    } // namespace

    SpringHoldLoad applySpringHold(const mjModel *model, mjData *data, int holder_body, int target_body, const double center_local[3], const double orientation_local[4], float stiffness, float damping, float ramp) {
        // Where the target should be, and how fast that point moves with the holder
        mjtNum offset[3];
        mju_mulMatVec3(offset, data->xmat + 9 * holder_body, center_local);
        const vec3 held = toVec3(data->xpos + 3 * holder_body) + toVec3(offset);
        mjtNum velocity_target[6], velocity_holder[6];
        mj_objectVelocity(model, data, mjOBJ_BODY, target_body, velocity_target, 0);
        mj_objectVelocity(model, data, mjOBJ_BODY, holder_body, velocity_holder, 0);
        const vec3 holder_center = toVec3(data->xipos + 3 * holder_body);
        const vec3 holder_spin = toVec3(velocity_holder);
        const vec3 held_velocity = toVec3(velocity_holder + 3) + cross(holder_spin, held - holder_center);
        const vec3 target = toVec3(data->xipos + 3 * target_body);
        const vec3 on_target = ramp * (stiffness * (held - target) + damping * (held_velocity - toVec3(velocity_target + 3)));

        // The orientation the target should have, and the rotation from where it is to there. The rotational springs have the time constants of the linear ones for this target's inertia.
        mjtNum held_orientation[4], target_inverse[4], error[4], error_rotation[3];
        mju_mulQuat(held_orientation, data->xquat + 4 * holder_body, orientation_local);
        mju_negQuat(target_inverse, data->xquat + 4 * target_body);
        mju_mulQuat(error, held_orientation, target_inverse);
        mju_quat2Vel(error_rotation, error, 1.0);
        const float mass = float(model->body_mass[target_body]);
        const float inertia = float(model->body_inertia[3 * target_body] + model->body_inertia[3 * target_body + 1] + model->body_inertia[3 * target_body + 2]) / 3.f;
        const vec3 torque_on_target = ramp * (inertia / mass) * (stiffness * toVec3(error_rotation) + damping * (holder_spin - toVec3(velocity_target)));

        const float target_load[6] = {on_target.x, on_target.y, on_target.z, torque_on_target.x, torque_on_target.y, torque_on_target.z};
        // The reaction acts where the target is held rather than at the holder's center of mass, so it also carries a torque
        const vec3 on_holder = -1.f * on_target;
        const vec3 torque_on_holder = cross(held - holder_center, on_holder) - torque_on_target;
        const float holder_load[6] = {on_holder.x, on_holder.y, on_holder.z, torque_on_holder.x, torque_on_holder.y, torque_on_holder.z};
        for (int k = 0; k < 6; k++) {
            data->xfrc_applied[6 * target_body + k] = target_load[k];
            data->xfrc_applied[6 * holder_body + k] = holder_load[k];
        }
        return {held, on_target, torque_on_target};
    }

    void clearSpringHold(mjData *data, int holder_body, int target_body) {
        mju_zero(data->xfrc_applied + 6 * holder_body, 6);
        if (target_body >= 0) {
            mju_zero(data->xfrc_applied + 6 * target_body, 6);
        }
    }

} // namespace robotics_internal
