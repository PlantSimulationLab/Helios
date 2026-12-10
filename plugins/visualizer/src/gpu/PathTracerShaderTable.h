/** \file "PathTracerShaderTable.h" Table of the SPIR-V shaders embedded in the Visualizer library (internal header).

    The table is defined in PathTracerShaderBinaries.cpp, which CMake generates in the build directory from the committed SPIR-V in
    src/gpu/shaders/spirv (see src/gpu/shaders/compile_shaders.cmake).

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

#ifndef HELIOS_VISUALIZER_PATHTRACERSHADERTABLE_H
#define HELIOS_VISUALIZER_PATHTRACERSHADERTABLE_H

#include <cstddef>
#include <cstdint>

namespace helios::pathtracer_gpu {

    //! One embedded shader: its name (the .comp file name without the extension) and its SPIR-V words
    struct EmbeddedShaderWords {
        const char *name;
        const uint32_t *words;
        size_t word_count;
    };

    //! The embedded shaders
    extern const EmbeddedShaderWords embedded_shader_table[];
    //! Number of entries in embedded_shader_table
    extern const size_t embedded_shader_count;

} // namespace helios::pathtracer_gpu

#endif
