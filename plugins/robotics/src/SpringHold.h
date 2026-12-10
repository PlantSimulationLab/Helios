/** \file "SpringHold.h" Springs that hold a body where an end effector has it, shared by VacuumCup and ParallelGripper.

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

#ifndef HELIOS_ROBOTICS_SPRING_HOLD_H
#define HELIOS_ROBOTICS_SPRING_HOLD_H

#include "global.h"

#include <mujoco/mujoco.h>

namespace robotics_internal {

    //! The loads of a spring hold in one physics step
    struct SpringHoldLoad {
        //! World position where the target's center of mass is held
        helios::vec3 held;
        //! Force of the springs on the target, in the world frame
        helios::vec3 force_on_target;
        //! Torque of the springs on the target, in the world frame
        helios::vec3 torque_on_target;
    };

    //! Apply springs that hold a target body at a point and orientation fixed to a holder body, and their reaction on the holder
    /**
     * The linear springs pull the target's center of mass toward the held point; the rotational springs, with the time constants of the linear ones for the target's inertia, turn it toward
     * the held orientation. Both are written to xfrc_applied of the target and, in reaction (acting at the held point), of the holder, replacing what was there.
     * \param[in] model Compiled model.
     * \param[in,out] data Data of the simulation instance.
     * \param[in] holder_body ID of the body that holds the target.
     * \param[in] target_body ID of the held body.
     * \param[in] center_local Held position of the target's center of mass, in the holder body's frame.
     * \param[in] orientation_local Held orientation of the target relative to the holder body.
     * \param[in] stiffness Linear spring stiffness in N/m.
     * \param[in] damping Linear damping in N*s/m.
     * \param[in] ramp Fraction in [0, 1] of the full springs, for a grip that builds up.
     */
    SpringHoldLoad applySpringHold(const mjModel *model, mjData *data, int holder_body, int target_body, const double center_local[3], const double orientation_local[4], float stiffness, float damping, float ramp);

    //! Zero the applied force and torque of a holder body and of a target body (when it is not negative)
    void clearSpringHold(mjData *data, int holder_body, int target_body);

} // namespace robotics_internal

#endif
