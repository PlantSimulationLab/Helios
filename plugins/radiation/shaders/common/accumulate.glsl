/*
 * Copyright (C) 2016-2026 Brian Bailey
 *
 * This library is free software; you can redistribute it and/or
 * modify it under the terms of the GNU Lesser General Public
 * License as published by the Free Software Foundation; either
 * version 2.1 of the License, or (at your option) any later version.
 *
 * This library is distributed in the hope that it will be useful,
 * but WITHOUT ANY WARRANTY; without even the implied warranty of
 * MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the GNU
 * Lesser General Public License for more details.
 *
 * SPDX-License-Identifier: LGPL-2.1-or-later
 */

/** accumulate.glsl - Atomic accumulation of float energy into storage buffers
 *
 * Float atomicAdd (GL_EXT_shader_atomic_float) needs the device feature shaderBufferFloat32AtomicAdd, which many devices lack
 * (e.g. Intel integrated GPUs on Windows, SwiftShader). Each shader that accumulates energy is therefore compiled twice
 * (see CMakeLists.txt): once as is, and once with HELIOS_CAS_FLOAT_ATOMICS defined, which stores the accumulators as the
 * bit patterns of floats in uint elements and adds to them with an atomicCompSwap loop. VulkanComputeBackend picks the
 * variant from VulkanDevice::supportsAtomicFloat().
 *
 * Every buffer element that is the target of ACCUM_ADD must be declared ACCUM_FLOAT, read with ACCUM_LOAD and written
 * non-atomically with ACCUM_STORE, so that both variants see the same float values. The host side is unchanged: the
 * buffers hold the same 32-bit float bit patterns either way.
 */

#ifndef ACCUMULATE_GLSL
#define ACCUMULATE_GLSL

#ifdef HELIOS_CAS_FLOAT_ATOMICS

#define ACCUM_FLOAT uint
#define ACCUM_LOAD(element) uintBitsToFloat(element)
#define ACCUM_STORE(element, value) element = floatBitsToUint(value)
// Lock-free: each failed compare-and-swap means another invocation's add succeeded, so the loop always terminates
#define ACCUM_ADD(element, value) \
    do { \
        float accum_add_value = (value); \
        uint accum_expected = (element); \
        while (true) { \
            uint accum_found = atomicCompSwap(element, accum_expected, floatBitsToUint(uintBitsToFloat(accum_expected) + accum_add_value)); \
            if (accum_found == accum_expected) { \
                break; \
            } \
            accum_expected = accum_found; \
        } \
    } while (false)

#else

#define ACCUM_FLOAT float
#define ACCUM_LOAD(element) (element)
#define ACCUM_STORE(element, value) element = (value)
#define ACCUM_ADD(element, value) atomicAdd(element, (value))

#endif

#endif // ACCUMULATE_GLSL
