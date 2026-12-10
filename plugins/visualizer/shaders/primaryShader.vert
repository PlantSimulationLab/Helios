#version 330 core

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

layout(location = 0) in vec3 vertexPosition_modelspace;

layout(location = 1) in vec2 uv;

layout(location = 2) in int face_index;

layout(location = 3) in vec3 vertexNormal;

uniform mat4 MVP;
uniform mat4 view;
uniform mat4 projection;

//The depth pre-pass (depthPrepass.frag) draws the scene with this vertex shader ahead of the color pass, and the color pass keeps
//a fragment only where its depth is no greater than the one drawn then. The two programs must therefore arrive at the same
//position for a vertex to the last bit.
invariant gl_Position;

out vec2 texcoord;
out vec2 uv_scale;

//World-space fragment position, used by the fragment shader to form the view vector for the
//specular term. Vertex positions are already in world space -- there is no separate model matrix,
//MVP is applied directly -- so the raw vertex position is passed through unchanged.
out vec3 worldPosition;

//Per-vertex normal, interpolated across the primitive by the rasterizer. The fragment shader uses
//this when smooth shading is enabled, and the flat per-face normal otherwise.
out vec3 interpolatedNormal;

flat out int faceID;

uniform isamplerBuffer texture_ID_texture_object;
uniform isamplerBuffer coordinate_flag_texture_object;
uniform isamplerBuffer sky_geometry_flag_texture_object;

uniform samplerBuffer uv_rescale;

void main(){

  faceID = face_index;

  int textureID = texelFetch(texture_ID_texture_object, faceID).r;
  int coordinateFlag = texelFetch(coordinate_flag_texture_object, faceID).r;
  int skyGeometryFlag = texelFetch(sky_geometry_flag_texture_object, faceID).r;

  vec4 v = vec4(vertexPosition_modelspace,1); // Transform a homogeneous 4D vector

  if( skyGeometryFlag == 1 ){
    // Sky geometry: remove translation from view matrix and force to far plane
    // Extract rotation-only matrix by taking upper-left 3x3 of view matrix
    mat4 viewNoTranslation = mat4(mat3(view));
    gl_Position = projection * viewNoTranslation * v;
    // Force depth to 1.0 (far plane) using xyww trick
    gl_Position = gl_Position.xyww;
  }else if( coordinateFlag==0 ){
    gl_Position = v;
  }else{
    gl_Position = MVP * v;
  }

  vec4 scale = texelFetch(uv_rescale, textureID);
  texcoord = uv;            // pass original texture coordinates
  uv_scale = scale.rg;      // scale factors for this texture layer

  worldPosition = vertexPosition_modelspace;

  interpolatedNormal = vertexNormal;

}
