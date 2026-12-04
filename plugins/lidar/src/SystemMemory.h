/** \file "SystemMemory.h" Query of the machine's physical memory for the LiDAR plug-in.

    Copyright (C) 2016-2025 Brian Bailey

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

#ifndef HELIOS_LIDAR_SYSTEM_MEMORY_H
#define HELIOS_LIDAR_SYSTEM_MEMORY_H

#include <cstddef>

//! Physical memory installed in the machine, in bytes
/** Kept in its own translation unit because the Windows query needs <windows.h>, whose min/max macros and type names
    must not reach the rest of the plug-in.
 * \return Bytes of physical memory, or 0 if the operating system does not report it.
 */
size_t lidarPhysicalMemoryBytes();

#endif // HELIOS_LIDAR_SYSTEM_MEMORY_H
