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


// Draws the shadow map of a sphere, rectangle or disk light source. The depth written for a fragment is its distance from the
// center of the source as a fraction of lightSourceFarDistance, rather than the depth of the projection. That distance is the
// same whichever face of the cube a direction falls on, so a shadow lookup needs no knowledge of the faces' projections and
// there is no seam where two faces meet, and it is linear in distance, which the penumbra estimate relies on.

in vec2 texcoord;

in vec3 worldPosition;

uniform isamplerBuffer texture_flag_texture_object;
uniform isamplerBuffer texture_ID_texture_object;
uniform isamplerBuffer coordinate_flag_texture_object;
uniform isamplerBuffer sky_geometry_flag_texture_object;
uniform isamplerBuffer hidden_flag_texture_object;

uniform sampler2DArray textureSampler;

// Center of the light source
uniform vec3 lightSourcePosition;
// Unit normal of the emitting face of a rectangle or disk
uniform vec3 lightSourceNormal;
// 1 for a rectangle or disk, which emits from one face of a plane, and 0 for a sphere
uniform int lightSourceIsPlanar;
// Extent of the inside of the source: geometry nearer the center of a sphere than this, or less than this far in front of the
// emitting face of a rectangle or disk, is inside or behind the source
uniform float lightSourceInteriorExtent;
// Distance that a stored depth of 1 stands for
uniform float lightSourceFarDistance;

flat in int faceID;

void main(){

  // Delete hidden/deleted primitives
  if( texelFetch(hidden_flag_texture_object, faceID).r == 0 ){
    discard;
  }

  int textureFlag = texelFetch(texture_flag_texture_object, faceID).r;
  int textureID = texelFetch(texture_ID_texture_object, faceID).r;
  int coordinateFlag = texelFetch(coordinate_flag_texture_object, faceID).r;
  int skyGeometryFlag = texelFetch(sky_geometry_flag_texture_object, faceID).r;

  vec3 texcoord3 = vec3(texcoord, textureID);

  // The same geometry casts shadows as for the directional light (see shadow.frag): not the sky, not geometry in window
  // coordinates, and not the part of an element that its texture masks out
  if( skyGeometryFlag == 1 ){
    discard;
  }
  if( coordinateFlag==0 || coordinateFlag==2 ){
    discard;
  }else if( ( textureFlag==1 || textureFlag==2 ) && texture(textureSampler, texcoord3).a<0.05f ){
    discard;
  }else if( textureFlag==3 && texture(textureSampler, texcoord3).r<0.9f ){
    discard;
  }

  // Geometry inside a sphere source, or in or behind the emitting face of a rectangle or disk, is not between the source and
  // anything it lights, so it casts no shadow. Without this, geometry drawn to show where a light source is, such as a sphere
  // of the source's own size around it or a panel in the plane of a rectangle, would shut all of its light in.
  vec3 fromLightSource = worldPosition - lightSourcePosition;
  float distanceFromLightSource = length(fromLightSource);
  if( lightSourceIsPlanar == 1 ){
    if( dot(fromLightSource, lightSourceNormal) <= lightSourceInteriorExtent ){
      discard;
    }
  }else if( distanceFromLightSource <= lightSourceInteriorExtent ){
    discard;
  }

  gl_FragDepth = min(distanceFromLightSource/lightSourceFarDistance, 1.0);
}
