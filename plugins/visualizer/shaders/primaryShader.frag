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

out vec4 color;

in vec2 texcoord;
in vec2 uv_scale;

uniform sampler2DArray textureSampler;

//Cascaded shadow maps. The view is split in depth into cascades, each with its own layer of the
//shadow map fitted to that depth range, so that surfaces near the camera get fine shadow texels.
//The cascade count must match Visualizer::shadow_cascade_count.
const int SHADOW_CASCADE_COUNT = 4;
uniform sampler2DArrayShadow shadowMap;
//World coordinates to shadow-map texture coordinates (xy) and depth (z), per cascade.
uniform mat4 shadowCascadeMatrices[SHADOW_CASCADE_COUNT];
//Far boundary of each cascade, as distance along the camera's viewing direction. Zero when no
//geometry casts shadows, so that no cascade is selected.
uniform float shadowCascadeFarDepths[SHADOW_CASCADE_COUNT];
//World-space width of one shadow-map texel in each cascade.
uniform float shadowCascadeTexelSizes[SHADOW_CASCADE_COUNT];
//Unit vector along the camera's viewing direction.
uniform vec3 cameraForward;

uniform vec3 lightDirection;

uniform int lightingModel;

uniform float lightIntensity;

//Multiplier applied to vertex-interpolated colors. Normally 1.5, which brightens ordinary
//renders. Visualizer::enableExactColorMode() sets it to 1.0 so that a color written into the
//Context is read back out of the framebuffer unchanged, which is required when the framebuffer
//is used to carry data (e.g. object ID codes) rather than to be looked at.
uniform float colorBoost;

uniform int Rbound;

//Enables the linear-light rendering pipeline: albedo is decoded from sRGB to linear before
//shading, and the shaded result is tone-mapped and re-encoded to sRGB at the end of this shader.
//Disabled by Visualizer::enableExactColorMode(), where the framebuffer carries data (e.g. object
//ID codes) rather than an image and must read back bit-unchanged.
uniform int linearPipeline;

//Exposure applied in linear light before tone mapping.
uniform float exposure;

in vec3 worldPosition;

//Per-vertex normal interpolated by the rasterizer, used when smooth shading is enabled.
in vec3 interpolatedNormal;

//Selects between smooth (interpolated per-vertex) and flat (per-face) normals. Geometry with no
//authored vertex normals carries the face normal replicated across its vertices, so it shades the
//same either way; the setting only changes the appearance of meshes that supply true vertex
//normals, such as a Polymesh loaded from a file that provides them.
uniform int smoothShading;

//Camera position in world space, used to form the view vector for the specular term.
uniform vec3 cameraPosition;

//Global material parameters. ambient/diffuse are reflectance weights applied to the corresponding
//lighting terms. The specular highlight is a GGX microfacet lobe: specularRoughness is the GGX
//roughness (alpha), and specularN the refractive index that sets the Fresnel reflectance, as in the
//radiation plug-in's specular surface layer. A refractive index of 1 gives no highlight.
uniform float materialAmbient;
uniform float materialDiffuse;
uniform float materialSpecularRoughness;
uniform float materialSpecularN;

//Packed per-material parameter table, one RGBA texel per material holding
//(ambient, diffuse, specular roughness, refractive index), together with the per-primitive index into it. A
//primitive whose index is negative uses the global uniforms above. The parameters are stored once
//per material rather than once per primitive, so a scene with millions of primitives and a handful
//of materials pays for the handful.
uniform samplerBuffer phongMaterialTable;
uniform int phongMaterialTableSize;
uniform isamplerBuffer material_index_texture_object;

//Normal and bump maps (Visualizer::enableNormalMaps()). Each map fills one layer of the array as RG8, holding the x and y of the
//tangent-space normal mapped to [0,1]; z is reconstructed. normalMapMaterialTable gives the layer for each entry of the Phong
//material table (indexed like phongMaterialTable), or -1 for a material without a map. The tangent space is that of OpenGL,
//glTF and Blender: +x along increasing u, +y along increasing v, +z along the surface normal.
uniform sampler2DArray normalMapSampler;
uniform samplerBuffer normalMapMaterialTable;
uniform int normalMapsEnabled;

//Screen-space derivatives of the position and the texture coordinates, taken at the top of main() while every fragment of the
//quad is still running (derivatives are undefined after a fragment discards), for the tangent frame of a normal map.
vec3 dPositionDx;
vec3 dPositionDy;
vec2 dTexcoordDx;
vec2 dTexcoordDy;

//Shading normal from a normal map, tilted from the surface normal N in the tangent frame of the texture coordinates.
//dP/du is solved exactly from the derivatives of position and (u,v) across the pixel; the visualizer stores t = 1 - v, so
//dv = -dt. The frame is orthonormal, as in MikkTSpace and glTF: T is dP/du projected into the plane of N, and the bitangent
//is cross(N, T) turned to the side of dP/dv, whose sign is that of the (u,v) Jacobian, so mirrored texture coordinates flip it.
//This is the convention of helios::applyTangentSpaceNormal() and the radiation model.
vec3 normalMappedNormal(vec3 N, float layer){
    vec2 duvDx = vec2(dTexcoordDx.x, -dTexcoordDx.y);
    vec2 duvDy = vec2(dTexcoordDy.x, -dTexcoordDy.y);
    float jacobian = duvDx.x*duvDy.y - duvDy.x*duvDx.y;
    if( abs(jacobian) < 1e-20 ){
        return N;
    }
    //dP/du up to the positive factor 1/|jacobian|, which the normalization removes
    vec3 dPdu = (dPositionDx*duvDy.y - dPositionDy*duvDx.y)*sign(jacobian);
    vec3 T = dPdu - N*dot(N, dPdu);
    float lengthT = dot(T, T);
    if( lengthT < 1e-30 ){
        return N;
    }
    T *= inversesqrt(lengthT);
    //dP/dv = (dPdy*dudx - dPdx*dudy)/jacobian; the bitangent takes its side of cross(N, T)
    vec3 dPdv = (dPositionDy*duvDx.x - dPositionDx*duvDy.x)*sign(jacobian);
    vec3 B = cross(N, T)*(dot(cross(N, T), dPdv) < 0.0 ? -1.0 : 1.0);
    vec2 xy = textureGrad(normalMapSampler, vec3(texcoord, layer), dTexcoordDx, dTexcoordDy).rg*2.0 - 1.0;
    float z = sqrt(max(0.0, 1.0 - dot(xy, xy)));
    return normalize(xy.x*T + xy.y*B + z*N);
}

//Shadow-terminator term of Chiang, Li and Burley (2019), "Taming the Shadow Terminator". A shading normal Ns can face the light
//where the surface (normal Ng) does not, or face it more steeply than the surface does; the cosine falloff would then end in a
//hard edge. This factor goes smoothly to zero at the surface's own terminator and is 1 where Ns and Ng agree.
float shadowTerminatorTerm(vec3 Ng, vec3 Ns, vec3 L){
    float NgL = dot(Ng, L);
    if( NgL <= 0.0 ){
        return 0.0;
    }
    float NsL = dot(Ns, L);
    float NsNg = dot(Ns, Ng);
    if( NsL <= 0.0 || NsNg <= 0.0 ){
        return 0.0;
    }
    float G = min(1.0, NgL/(NsL*NsNg));
    return -G*G*G + G*G + G;
}

//Hemispheric ambient: incoming ambient light is approximated as a sky color from above and a
//ground-bounce color from below, blended by the surface normal's vertical component. This gives
//unlit surfaces soft directional grounding instead of the flat, uniform fill a constant ambient
//term produces.
uniform vec3 ambientSkyColor;
uniform vec3 ambientGroundColor;

//sRGB transfer functions (IEC 61966-2-1). Applied per-component to color only, never to alpha,
//which is a coverage value and is already linear.
//Fresnel reflectance of unpolarized light arriving from air at a smooth dielectric of refractive index n, at an angle whose
//cosine is c to the surface normal. This is the exact expression (Walter et al. 2007, Eq. 22) rather than Schlick's
//approximation, so the reflectance at normal incidence is ((n-1)/(n+1))^2, it rises to 1 at grazing incidence, and n = 1
//gives none, as in the radiation plug-in's surface layer.
float fresnelDielectric(float c, float n){
    c = clamp(c, 0.0, 1.0);
    float g = sqrt(max(n*n - 1.0 + c*c, 0.0));
    float a = (g - c)/(g + c);
    float b = (c*(g + c) - 1.0)/(c*(g - c) + 1.0);
    return 0.5*a*a*(1.0 + b*b);
}

//Specular reflection of a GGX microfacet surface, as pi*f_s*cos(theta_l): the factor of pi puts it on the same footing as the
//diffuse term, whose weight times N.L is the Lambertian BRDF (albedo/pi) times pi. The BRDF is D*Vis*F, with the GGX
//distribution D of roughness alpha, the height-correlated Smith visibility Vis = G/(4 N.L N.V), and the Fresnel reflectance F
//at the angle between the view direction and the half-vector. Zero when the light or the viewer is behind the surface.
float ggxSpecular(vec3 N, vec3 L, vec3 V, float alpha, float n){
    float NdotL = dot(N, L);
    float NdotV = dot(N, V);
    if( NdotL <= 0.0 || NdotV <= 0.0 ){
        return 0.0;
    }
    vec3 H = normalize(L + V);
    float NdotH = max(dot(N, H), 0.0);
    float VdotH = max(dot(V, H), 0.0);
    float alpha2 = alpha*alpha;
    float d = NdotH*NdotH*(alpha2 - 1.0) + 1.0;
    float piD = alpha2/(d*d); //pi times the GGX distribution
    float visibility = 0.5/(NdotL*sqrt(NdotV*NdotV*(1.0 - alpha2) + alpha2) + NdotV*sqrt(NdotL*NdotL*(1.0 - alpha2) + alpha2));
    return piD*visibility*fresnelDielectric(VdotH, n)*NdotL;
}

vec3 srgbToLinear(vec3 c){
    bvec3 cutoff = lessThanEqual(c, vec3(0.04045));
    vec3 low  = c/12.92;
    vec3 high = pow((c+vec3(0.055))/1.055, vec3(2.4));
    return mix(high, low, vec3(cutoff));
}

vec3 linearToSrgb(vec3 c){
    c = max(c, vec3(0.0));
    bvec3 cutoff = lessThanEqual(c, vec3(0.0031308));
    vec3 low  = c*12.92;
    vec3 high = 1.055*pow(c, vec3(1.0/2.4)) - vec3(0.055);
    return mix(high, low, vec3(cutoff));
}

//ACES filmic tone curve (Narkowicz 2015 fit). Maps unbounded linear radiance into [0,1] with a
//soft highlight rolloff, so bright sunlit surfaces desaturate gracefully instead of clipping flat
//to white the way a hard clamp does.
//
//The published coefficients fit a PRE-EXPOSED version of the ACES RRT+ODT, chosen so that an input
//of 1 lands near 0.8 for the author's art direction. Fed raw linear radiance they brighten
//everything below about 0.73 rather than tone-mapping it - mid-grey came out lighter than it went
//in, which is the opposite of what a tone curve should do. Narkowicz's note gives the correction
//for matching the unmodified ACES response: scale the input by 0.6 first. The output remains
//linear and is encoded to sRGB separately by the caller; no transfer function is baked in here.
const float ACES_PRE_EXPOSURE = 0.6;

vec3 tonemapACES(vec3 x){
    x *= ACES_PRE_EXPOSURE;
    const float a = 2.51;
    const float b = 0.03;
    const float c = 2.43;
    const float d = 0.59;
    const float e = 0.14;
    return clamp((x*(a*x+b))/(x*(c*x+d)+e), 0.0, 1.0);
}

//Percentage-closer filtering taps on a spiral filling the unit disk, scaled to SHADOW_PCF_RADIUS
//texels. Each tap is itself a bilinear 2x2 depth comparison done by the hardware.
const int SHADOW_PCF_TAP_COUNT = 8;
const vec2 shadowPcfOffsets[SHADOW_PCF_TAP_COUNT] = vec2[](
vec2(-0.7071, 0.7071), vec2(-0.0000, -0.8750), vec2(0.5303, 0.5303), vec2(-0.6250, -0.0000),
vec2(0.3536, -0.3536), vec2(-0.0000, 0.3750), vec2(-0.1768, -0.1768), vec2(0.1250, 0.0000)
);
const float SHADOW_PCF_RADIUS = 1.5;

//Fraction of light reaching a world position, from one cascade. Positions outside the cascade's
//box are treated as lit.
float sampleShadowCascade(int cascade, vec3 position){
    vec3 projected = (shadowCascadeMatrices[cascade]*vec4(position,1.0)).xyz; // orthographic, so w == 1
    if( any(lessThan(projected, vec3(0.0))) || any(greaterThan(projected, vec3(1.0))) ){
        return 1.0;
    }
    vec2 texelUV = 1.0/vec2(textureSize(shadowMap, 0).xy);
    float lit = 0.0;
    for( int i=0; i<SHADOW_PCF_TAP_COUNT; i++ ){
        lit += texture(shadowMap, vec4(projected.xy + shadowPcfOffsets[i]*SHADOW_PCF_RADIUS*texelUV, float(cascade), projected.z));
    }
    return lit/float(SHADOW_PCF_TAP_COUNT);
}

//Fraction of light reaching a surface point. The lookup point is pushed off the surface along its
//normal by a distance proportional to the cascade's texel size (normal-offset biasing), which keeps
//a lit surface from shadowing itself across the PCF footprint without a fixed depth bias that
//would be wrong at some scale. Near a cascade's far boundary the result is blended with the next
//cascade so the change in resolution does not show as a seam.
float shadowVisibility(vec3 position, vec3 normal){
    float viewDepth = dot(position - cameraPosition, cameraForward);
    for( int cascade=0; cascade<SHADOW_CASCADE_COUNT; cascade++ ){
        if( viewDepth > shadowCascadeFarDepths[cascade] ){
            continue;
        }
        float offsetTexels = SHADOW_PCF_RADIUS + 1.0;
        float visibility = sampleShadowCascade(cascade, position + normal*offsetTexels*shadowCascadeTexelSizes[cascade]);
        float cascadeStart = cascade==0 ? 0.0 : shadowCascadeFarDepths[cascade-1];
        float blendWidth = 0.1*(shadowCascadeFarDepths[cascade] - cascadeStart);
        float weight = (shadowCascadeFarDepths[cascade] - viewDepth)/blendWidth;
        if( cascade+1<SHADOW_CASCADE_COUNT && weight<1.0 ){
            float nextVisibility = sampleShadowCascade(cascade+1, position + normal*offsetTexels*shadowCascadeTexelSizes[cascade+1]);
            visibility = mix(nextVisibility, visibility, weight);
        }
        return visibility;
    }
    return 1.0; // beyond the last cascade, where no geometry casts a shadow
}

uniform samplerBuffer color_texture_object;
uniform samplerBuffer normal_texture_object;
uniform isamplerBuffer texture_flag_texture_object;
uniform isamplerBuffer texture_ID_texture_object;
uniform isamplerBuffer coordinate_flag_texture_object;
uniform isamplerBuffer sky_geometry_flag_texture_object;
uniform isamplerBuffer hidden_flag_texture_object;

flat in int faceID;

void main(){

    dPositionDx = dFdx(worldPosition);
    dPositionDy = dFdy(worldPosition);
    dTexcoordDx = dFdx(texcoord);
    dTexcoordDy = dFdy(texcoord);

    // Delete hidden/deleted primitives
    if( texelFetch(hidden_flag_texture_object, faceID).r == 0 ){
        discard;
    }

    vec4 fragmentColor = texelFetch(color_texture_object, faceID);
    vec3 normal = texelFetch(normal_texture_object, faceID).rgb;
    int textureFlag = texelFetch(texture_flag_texture_object, faceID).r;
    int textureID = texelFetch(texture_ID_texture_object, faceID).r;
    int coordinateFlag = texelFetch(coordinate_flag_texture_object, faceID).r;
    int skyGeometryFlag = texelFetch(sky_geometry_flag_texture_object, faceID).r;

    //There are several confusing flags that determine how this shader colors fragments
    // textureFlag:
    //    = 0 -> color fragments based on their RGB color value
    //    = 1 -> color fragments based on texture map color, set transparency according to texture alpha-value
    //    = 2 -> color fragments based on their RGB color value, set transparency according to texture alpha-value
    //    = 3 -> color fragments based on their RGB color value, set transparency according to texture r-value
    //    = 4 -> color fragments based on texture map color, blending the texture alpha rather than
    //           thresholding it (image overlays whose edges are genuinely partially transparent)
    // coordinateFlag:
    //    = 0 -> 2D projection in window-normalized coordinates
    //    = 1 -> 3D Cartesian coordinates
    //    = 2 -> special case using 3D coordinates but with no shading applied (used for sky dome)
    // lightingModel:
    //    = 0 -> color fragments based only on their RGBA color value (no shading, etc.)
    //    = 1 -> use a simplified Phong lighting model to shade fragments
    //    = 2 -> use a simplified Phong lighting model plus the shadow map to shade/shadow fragments

    vec3 ld = lightDirection;

    vec3 viewDirection = normalize(cameraPosition - worldPosition);

    //Two normals are needed, and conflating them is a bug: how much light a surface receives is a
    //property of the geometry and the light source alone, while whether the front or the back of a
    //single-sided surface is being looked at is a property of the camera.
    //
    //geometricNormal is the true surface orientation and drives everything sun-dependent: the
    //diffuse and specular terms and the shadow-map lookup. It is never flipped, so a leaf turned
    //away from the sun receives no direct light no matter where it is viewed from.
    vec3 geometricNormal = normalize(smoothShading==1 ? interpolatedNormal : normal);

    //viewFacingNormal points toward the camera and drives only the hemispheric ambient term, so
    //that the unlit back of a single-sided primitive picks up ambient light from the side it is
    //actually being viewed from rather than rendering black.
    vec3 viewFacingNormal = geometricNormal;
    if( lightingModel>0 && coordinateFlag==1 && dot(viewFacingNormal, viewDirection) < 0.0 ){
        viewFacingNormal = -viewFacingNormal;
    }

    float visibility = 1.0;
    if(lightingModel==2 && coordinateFlag==1 && dot(geometricNormal,ld)>0 ){ //Blinn-Phong lighting model + shadows
        visibility = shadowVisibility(worldPosition, geometricNormal);
    }

    vec2 wrapped = fract(texcoord) * uv_scale;
    vec3 texcoord3 = vec3(wrapped, float(textureID));

    // Only 3D geometry (coordinateFlag==1) is decoded to linear light here, because the output stage at the end
    // re-encodes to sRGB only for coordinateFlag==1. Window-normalized geometry is authored in display space.
    if( textureFlag==0 ){//Color by interpolating the colors at vertices
        color = fragmentColor;
        color.rgb = color.rgb*colorBoost;
        if( linearPipeline==1 && coordinateFlag==1 ){
            color.rgb = srgbToLinear(clamp(color.rgb,0.0,1.0));
        }
    }else if( textureFlag==1 ){//Color by texture map
        color = texture(textureSampler, texcoord3);
        if(color.a<0.5 ){
            discard;
        }
        if( linearPipeline==1 && coordinateFlag==1 ){
            color.rgb = srgbToLinear(color.rgb);
        }
    }else if( textureFlag==2 ){//Color by interpolating the colors at vertices, and set the transparency according to the red channel of the texture map given by textureSampler
        color = fragmentColor*colorBoost;
        color.a = texture(textureSampler, texcoord3).a;
        if( color.a<0.5 ){
            discard;
        }
        if( linearPipeline==1 && coordinateFlag==1 ){
            color.rgb = srgbToLinear(clamp(color.rgb,0.0,1.0));
        }
    }else if( textureFlag==4 ){//Color by texture map, blending the texture's alpha rather than testing it
        //Used for image overlays such as the watermark. textureFlag==1 discards fragments below a
        //fixed alpha threshold, which is correct for the alpha-masked cutouts of leaf and bark
        //textures but destroys the antialiasing of an image whose edges are genuinely partially
        //transparent: those edge pixels are exactly the ones the test throws away, leaving a
        //jagged boundary. Here the alpha is used as-is and left to the blend function.
        color = texture(textureSampler, texcoord3);
        if( color.a < 0.004 ){
            discard;
        }
    }else if( textureFlag==3 ){//Color by interpolating the colors at vertices, and set the transparency according to the red channel of the texture map given by textureSampler
        //The red channel holds the per-pixel antialiased coverage computed by FreeType, not a
        //signed distance field, so it is used directly as the alpha value. Thresholding it would
        //discard the antialiasing and leave hard, aliased glyph edges. The color is not
        //premultiplied by alpha here because the blend function is GL_SRC_ALPHA/
        //GL_ONE_MINUS_SRC_ALPHA, which applies that multiply itself.
        float alpha = texture(textureSampler, texcoord3).r;
        color = vec4(fragmentColor.rgb, clamp(alpha,0,1));
        if( color.a < 0.01 ){
            discard;
        }
    }

    // Apply lighting only to non-sky geometry
    if( lightingModel>0 && coordinateFlag==1 && skyGeometryFlag==0 ){ //Blinn-Phong lighting model
        vec3 intensity = lightIntensity*vec3(1.0,0.9,0.8);
        vec3 albedo = color.rgb;

        //Per-material parameters, falling back to the global ones when this primitive's
        //material specifies none. The bounds check keeps a stale index from a previous build from
        //sampling outside the table.
        float phongAmbient = materialAmbient;
        float phongDiffuse = materialDiffuse;
        float specularRoughness = materialSpecularRoughness;
        float specularN = materialSpecularN;
        int materialIndex = texelFetch(material_index_texture_object, faceID).r;
        if( materialIndex >= 0 && materialIndex < phongMaterialTableSize ){
            vec4 phongParams = texelFetch(phongMaterialTable, materialIndex);
            phongAmbient = phongParams.r;
            phongDiffuse = phongParams.g;
            specularRoughness = phongParams.b;
            specularN = phongParams.a;
        }

        //A normal map tilts the shading normal from the geometric one. The shadow lookup above keeps
        //the geometric normal, since it asks whether light reaches the surface, not how it shades.
        vec3 shadingNormal = geometricNormal;
        bool normalMapped = false;
        if( normalMapsEnabled==1 && materialIndex >= 0 && materialIndex < phongMaterialTableSize ){
            float normalMapLayer = texelFetch(normalMapMaterialTable, materialIndex).r;
            if( normalMapLayer >= 0.0 ){
                shadingNormal = normalMappedNormal(geometricNormal, normalMapLayer);
                normalMapped = true;
            }
        }

        //Hemispheric ambient uses the view-facing normal: it describes light arriving at the side
        //of the surface being looked at, so the shaded back of a leaf picks up ground bounce rather
        //than rendering black. normal.z is the vertical component in Helios' z-up convention;
        //remapping it from [-1,1] to [0,1] blends ground bounce into sky light. The back of a thin
        //normal-mapped surface sees the mirror of its relief, so it takes the negated shading normal.
        vec3 ambientNormal = viewFacingNormal;
        if( normalMapped ){
            ambientNormal = dot(viewFacingNormal, geometricNormal) < 0.0 ? -shadingNormal : shadingNormal;
        }
        float hemisphereBlend = 0.5*ambientNormal.z + 0.5;
        vec3 ambient = phongAmbient*mix(ambientGroundColor, ambientSkyColor, hemisphereBlend)*albedo;

        //Direct illumination uses the true geometric normal (or the normal map's tilt of it), so a
        //surface turned away from the light receives none of it regardless of which side the camera
        //is on. With a normal map the terminator term fades the light out where the shading normal
        //faces the light but the surface does not.
        vec3 N = shadingNormal;
        float terminator = normalMapped ? shadowTerminatorTerm(geometricNormal, shadingNormal, ld) : 1.0;

        float NdotL = max(0.0, dot(N, ld))*terminator;
        vec3 diffuse = phongDiffuse*NdotL*albedo;

        //GGX specular. The highlight is white rather than albedo-tinted, which is correct for the
        //dielectric surfaces (leaves, bark, soil) this renders. It is gated on NdotL so that a highlight
        //cannot appear on a surface turned away from the light, is zero for a viewer behind the surface
        //(the unlit back of a single-sided leaf), and is attenuated by the same shadow visibility and
        //terminator term as the diffuse term.
        vec3 specular = vec3(0.0);
        if( NdotL > 0.0 ){
            specular = vec3(ggxSpecular(N, ld, viewDirection, specularRoughness, specularN)*terminator);
        }

        color = vec4( intensity*( ambient + visibility*(diffuse + specular) ), color.a );
    }

    // Linear-light output stage: expose, tone-map, and re-encode to sRGB. Only fragments that were
    // decoded to linear light above may pass through here; glyph coverage (textureFlag==3) and
    // blended image overlays (textureFlag==4) are authored in display space and are left untouched,
    // as is all 2D screen-space geometry. Alpha is never transformed.
    if( linearPipeline==1 && textureFlag!=3 && textureFlag!=4 && coordinateFlag==1 ){
        color.rgb = linearToSrgb(tonemapACES(color.rgb*exposure));
    }

}