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


// Draws the depth of the opaque surfaces of the scene ahead of the color pass (Visualizer::renderDepthPrepass()), with the vertex
// shader of the color pass, so that the color pass shades only the fragments that end up visible. A scene of many overlapping
// leaves otherwise has every one of them lit and shadowed at each pixel, nearest or not.
//
// Only fragments that the color pass draws fully opaque write their depth here. A fragment it blends with what is behind it
// (a translucent color, or a texel at the soft edge of a texture's mask) must not hide what it is blended with, and is left to
// the color pass, which draws it exactly as it would without this pass.

in vec2 texcoord;
in vec2 uv_scale;

uniform sampler2DArray textureSampler;

uniform samplerBuffer color_texture_object;
uniform isamplerBuffer texture_flag_texture_object;
uniform isamplerBuffer texture_ID_texture_object;
uniform isamplerBuffer hidden_flag_texture_object;

flat in int faceID;

void main(){

    // Hidden/deleted primitives are not drawn
    if( texelFetch(hidden_flag_texture_object, faceID).r == 0 ){
        discard;
    }

    // The alpha the color pass gives this fragment (see the textureFlag cases of primaryShader.frag): that of its color, or of
    // its texture where it has one. Glyphs (3) and blended image overlays (4) are never opaque.
    int textureFlag = texelFetch(texture_flag_texture_object, faceID).r;
    float alpha = 0.0;
    if( textureFlag==0 ){
        alpha = texelFetch(color_texture_object, faceID).a;
    }else if( textureFlag==1 || textureFlag==2 ){
        int textureID = texelFetch(texture_ID_texture_object, faceID).r;
        alpha = texture(textureSampler, vec3(fract(texcoord)*uv_scale, float(textureID))).a;
    }
    if( alpha < 1.0 ){
        discard;
    }
}
