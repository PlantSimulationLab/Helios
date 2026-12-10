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

/** optical_row.glsl - Optical rows of the material buffers (see RayTracingMaterial::optical_row)
 *
 * The reflectivity, transmissivity and translucent-cover buffers hold one entry per optical row rather than per primitive:
 * primitives whose optical properties all come from one material share its row. The row of each primitive is held in the
 * packed buffer of binding 17 (VulkanComputeBackend::surface_layer_buffer), whose header is 8 uint words: the surface-layer
 * table size, the global band count, the starts of the band and albedo tables (see surface_layer.glsl), the start of the
 * optical rows (0 when each primitive's row is its index), and the number of rows; the surface model of each row follows from word 8.
 */

#ifndef OPTICAL_ROW_GLSL
#define OPTICAL_ROW_GLSL

layout(set = 1, binding = 17) readonly buffer SurfaceLayerBuffer {
    uint words[];
} surface_layer_buf;

// Optical row of primitive prim
uint optical_row(uint prim) {
    uint start = surface_layer_buf.words[4];
    return start == 0u ? prim : surface_layer_buf.words[start + prim];
}

// Number of optical rows, the stride of a slot in the material buffers
uint optical_row_count() {
    return surface_layer_buf.words[5];
}

#endif // OPTICAL_ROW_GLSL
