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


// Draws the shadow map of a sphere, rectangle or disk light source: the scene as seen from the center of the source, one face of a
// cube at a time. See lightSourceShadow.frag for what is stored.

// Input vertex data, different for all executions of this shader.
layout(location = 0) in vec3 vertexPosition_modelspace;

layout(location = 1) in vec2 uv;

layout(location = 2) in int face_index;

// Takes world coordinates to the clip coordinates of the cube face being drawn
uniform mat4 MVP;

uniform isamplerBuffer texture_ID_texture_object;
uniform samplerBuffer uv_rescale;

// Output data
out vec2 texcoord;

// Vertex positions are already in world space
out vec3 worldPosition;

flat out int faceID;

void main(){
  faceID = face_index;
  int textureID = texelFetch(texture_ID_texture_object, faceID).r;
  vec4 scale = texelFetch(uv_rescale, textureID);
  texcoord = vec2(uv.x*scale.r, uv.y*scale.g);
  worldPosition = vertexPosition_modelspace;
  gl_Position =  MVP * vec4(vertexPosition_modelspace,1);
}
