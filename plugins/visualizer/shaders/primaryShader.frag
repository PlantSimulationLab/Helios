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

//Color of the directional light. It tints the light that arrives directly from that light (the diffuse and specular terms),
//not the ambient light.
uniform vec3 lightColor;

//Tint of the ambient light, fixed at the default color of the directional light.
const vec3 AMBIENT_TINT = vec3(1.0, 0.9, 0.8);

uniform int lightingModel;

uniform float lightIntensity;

//Sphere, rectangle and disk light sources (Visualizer::addSphereLightSource() and the like). The count must match
//Visualizer::max_light_sources.
const int MAX_LIGHT_SOURCES = 25;
//Values of Visualizer::LightSourceType
const int LIGHT_SOURCE_SPHERE = 0;
const int LIGHT_SOURCE_RECTANGLE = 1;
const int LIGHT_SOURCE_DISK = 2;
uniform int lightSourceCount;
//Position of the center of each source (xyz) and its type (w).
uniform vec4 lightSourcePositionType[MAX_LIGHT_SOURCES];
//Unit vectors along the local x- and y-axis of each source (xyz) and its half-length along that axis (w). A rectangle or disk
//lies in the plane of the two axes and emits from the side their cross product points to. For a sphere or disk both
//half-lengths are the radius.
uniform vec4 lightSourceAxisU[MAX_LIGHT_SOURCES];
uniform vec4 lightSourceAxisV[MAX_LIGHT_SOURCES];
//Radiance of the surface of each source: its color times its intensity.
uniform vec3 lightSourceRadiance[MAX_LIGHT_SOURCES];
//Shadow maps of the light sources (Visualizer::renderLightSourceShadowMaps()). Each source that casts shadows has six layers,
//the faces of a cube around it whose axes are the local axes of the source, holding the distance from the center of the source
//to the nearest geometry in each direction as a fraction of a far distance.
uniform sampler2DArrayShadow lightSourceShadowMap;
//The same texture read as plain depths, without the comparison, to find how far in front of a surface what shadows it is.
uniform sampler2DArray lightSourceShadowDepth;
//With these two, this shader reads 15 textures, one fewer than the 16 that OpenGL 3.3 guarantees a fragment shader.
//For each source: the first of its six layers, or -1 if it casts no shadows (x); the far distance (y); and the width of one
//texel of its map at unit distance from the source (z).
uniform vec3 lightSourceShadowParameters[MAX_LIGHT_SOURCES];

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

const float PI = 3.14159265358979;

//Form factor of a sphere as seen from a surface: the light the surface receives from a uniformly bright sphere, as a fraction of
//what it would receive if that brightness filled its whole view. cosTheta is the cosine of the angle between the surface
//normal and the direction to the center of the sphere, and sinSigmaSqr the squared sine of the angle the sphere's radius
//subtends, (radius/distance)^2. A sphere wholly above the surface's horizon gives sinSigmaSqr*cosTheta; one the horizon cuts
//is integrated over the part above it (Snyder 1996, "Area Light Sources for Real-Time Graphics"), so the light fades smoothly
//to zero as the sphere sets rather than at the moment its center does. The result stays bounded as the distance goes to zero.
float sphereFormFactor(float cosTheta, float sinSigmaSqr){
    if( sinSigmaSqr <= 0.0 ){
        return 0.0;
    }
    sinSigmaSqr = min(sinSigmaSqr, 0.9999);
    if( cosTheta*cosTheta > sinSigmaSqr ){
        return sinSigmaSqr*max(cosTheta, 0.0);
    }
    float sinTheta = sqrt(1.0 - cosTheta*cosTheta);
    float cotSigma = sqrt(1.0/sinSigmaSqr - 1.0);
    float y = clamp(-cotSigma*cosTheta/sinTheta, -1.0, 1.0);
    float q = sinTheta*sqrt(1.0 - y*y);
    return max(0.0, ((cosTheta*acos(y) - cotSigma*q)*sinSigmaSqr + atan(q, cotSigma))/PI);
}

//Unit vector along v, or zero where v has no length (a surface point that coincides with a corner of a light source).
vec3 unitOrZero(vec3 v){
    float lengthSqr = dot(v, v);
    return lengthSqr > 1e-12 ? v*inversesqrt(lengthSqr) : vec3(0.0);
}

//Contribution of one edge of a polygon to its vector form factor, for unit vectors a and b from the surface point to the ends
//of the edge: the normal of the plane through the edge and the point, scaled by the angle the edge subtends.
vec3 polygonEdgeIntegral(vec3 a, vec3 b){
    float cosAngle = clamp(dot(a, b), -0.9999, 0.9999);
    return cross(a, b)*(acos(cosAngle)*inversesqrt(1.0 - cosAngle*cosAngle));
}

//Corners of a rectangle, and of the octagon that stands in for a disk, in units of the half-lengths of the source along its
//local axes. The octagon has the area of the disk it replaces, which keeps the light it gives close to the disk's.
const vec2 LIGHT_SOURCE_RECTANGLE_CORNERS[4] = vec2[]( vec2(-1.0, -1.0), vec2(1.0, -1.0), vec2(1.0, 1.0), vec2(-1.0, 1.0) );
const float LIGHT_SOURCE_OCTAGON_RADIUS = 1.0539;
const vec2 LIGHT_SOURCE_OCTAGON_CORNERS[8] = vec2[](
vec2(1.0, 0.0), vec2(0.7071, 0.7071), vec2(0.0, 1.0), vec2(-0.7071, 0.7071),
vec2(-1.0, 0.0), vec2(-0.7071, -0.7071), vec2(0.0, -1.0), vec2(0.7071, -0.7071)
);

//Where a light source is and how large it looks from the surface point P. Returns false when the source cannot light the
//point at all. direction is the unit vector from P toward the source, and sinSigmaSqr the squared sine of the angular radius
//of the sphere that lights a surface as the source does: sphereFormFactor(dot(N, direction), sinSigmaSqr) is then the form
//factor of the source for a surface of normal N.
//
//A sphere is that sphere. A rectangle or disk emits from one side only, and is replaced by the sphere with the same vector
//form factor (the sum of polygonEdgeIntegral() over its edges), which gives its form factor exactly wherever the whole source
//is above the surface's horizon and closely where the horizon cuts it (Heitz 2017, "Geometric Derivation of the Irradiance of
//Polygonal Lights").
bool lightSourceExtent(int light, vec3 P, out vec3 direction, out float sinSigmaSqr){
    int type = int(lightSourcePositionType[light].w);
    vec3 center = lightSourcePositionType[light].xyz;
    vec3 toCenter = center - P;
    if( type == LIGHT_SOURCE_SPHERE ){
        float radius = lightSourceAxisU[light].w;
        float distanceSqr = max(dot(toCenter, toCenter), 1e-12);
        direction = toCenter*inversesqrt(distanceSqr);
        sinSigmaSqr = radius*radius/distanceSqr;
        return true;
    }

    vec3 axisU = lightSourceAxisU[light].xyz;
    vec3 axisV = lightSourceAxisV[light].xyz;
    if( dot(toCenter, cross(axisU, axisV)) >= 0.0 ){
        return false; //the point is behind the emitting face, or in its plane
    }
    vec3 extentU = axisU*lightSourceAxisU[light].w;
    vec3 extentV = axisV*lightSourceAxisV[light].w;
    int cornerCount = 4;
    if( type == LIGHT_SOURCE_DISK ){
        cornerCount = 8;
        extentU *= LIGHT_SOURCE_OCTAGON_RADIUS;
        extentV *= LIGHT_SOURCE_OCTAGON_RADIUS;
    }

    vec3 formFactor = vec3(0.0);
    vec3 firstCorner = vec3(0.0);
    vec3 previousCorner = vec3(0.0);
    for( int i=0; i<cornerCount; i++ ){
        vec2 corner = type == LIGHT_SOURCE_DISK ? LIGHT_SOURCE_OCTAGON_CORNERS[i] : LIGHT_SOURCE_RECTANGLE_CORNERS[i];
        vec3 toCorner = unitOrZero(toCenter + corner.x*extentU + corner.y*extentV);
        if( i == 0 ){
            firstCorner = toCorner;
        }else{
            formFactor += polygonEdgeIntegral(previousCorner, toCorner);
        }
        previousCorner = toCorner;
    }
    formFactor += polygonEdgeIntegral(previousCorner, firstCorner);
    formFactor /= 2.0*PI;

    sinSigmaSqr = length(formFactor);
    if( sinSigmaSqr <= 0.0 ){
        return false;
    }
    //The sum points toward the source or away from it according to the order of the corners as seen from P
    direction = formFactor/sinSigmaSqr*sign(dot(formFactor, toCenter));
    return dot(formFactor, toCenter) != 0.0;
}

//Unit vector from the surface point P toward the point of a light source nearest the ray along reflection, the mirror
//reflection of the view direction. The specular highlight of a source is evaluated as if all of its light came from that
//point (Karis 2013, "Real Shading in Unreal Engine 4"), so the highlight takes the shape and size of the source.
vec3 lightSourceRepresentativeDirection(int light, vec3 P, vec3 reflection){
    int type = int(lightSourcePositionType[light].w);
    vec3 toCenter = lightSourcePositionType[light].xyz - P;
    if( type == LIGHT_SOURCE_SPHERE ){
        float radius = lightSourceAxisU[light].w;
        vec3 centerToRay = dot(toCenter, reflection)*reflection - toCenter;
        float centerToRayLength = max(length(centerToRay), 1e-12);
        return unitOrZero(toCenter + centerToRay*min(radius/centerToRayLength, 1.0));
    }

    vec3 axisU = lightSourceAxisU[light].xyz;
    vec3 axisV = lightSourceAxisV[light].xyz;
    vec3 sourceNormal = cross(axisU, axisV);
    //Where the reflected ray meets the plane of the source; if it leaves the plane behind, the point of the ray nearest the
    //center of the source instead
    float planeDistance = dot(toCenter, sourceNormal);
    float rayAlongNormal = dot(reflection, sourceNormal);
    float rayDistance = planeDistance*rayAlongNormal > 0.0 ? planeDistance/rayAlongNormal : max(dot(toCenter, reflection), 0.0);
    vec3 fromCenter = reflection*rayDistance - toCenter;
    vec2 local = vec2(dot(fromCenter, axisU), dot(fromCenter, axisV));
    if( type == LIGHT_SOURCE_DISK ){
        float radius = lightSourceAxisU[light].w;
        local *= min(radius/max(length(local), 1e-12), 1.0);
    }else{
        vec2 halfSize = vec2(lightSourceAxisU[light].w, lightSourceAxisV[light].w);
        local = clamp(local, -halfSize, halfSize);
    }
    return unitOrZero(toCenter + local.x*axisU + local.y*axisV);
}

//Where in the shadow map of a source the direction fromSource is found: the place on a face of the cube (xy) and the layer that
//face is in (z). The face is the one along the local axis of the source that the direction is nearest to, and the place on it
//is given by the components along the other two axes, which is how Visualizer::renderLightSourceShadowMaps() draws each face.
vec3 lightSourceShadowCoordinate(int light, vec3 fromSource){
    vec3 axisU = lightSourceAxisU[light].xyz;
    vec3 axisV = lightSourceAxisV[light].xyz;
    vec3 local = vec3(dot(fromSource, axisU), dot(fromSource, axisV), dot(fromSource, cross(axisU, axisV)));
    vec3 magnitude = abs(local);
    float face;
    vec2 onFace;
    if( magnitude.x >= magnitude.y && magnitude.x >= magnitude.z ){
        face = local.x > 0.0 ? 0.0 : 1.0;
        onFace = local.yz/magnitude.x;
    }else if( magnitude.y >= magnitude.z ){
        face = local.y > 0.0 ? 2.0 : 3.0;
        onFace = local.xz/magnitude.y;
    }else{
        face = local.z > 0.0 ? 4.0 : 5.0;
        onFace = local.xy/magnitude.z;
    }
    return vec3(0.5*onFace + 0.5, lightSourceShadowParameters[light].x + face);
}

//Points spread evenly over the unit disk (a Vogel spiral), turned by a different angle at each pixel. A penumbra is the
//average of a few lookups over an area that can be many texels wide; with the same points at every pixel the gaps between
//them show as bands, and turning them trades the bands for a fine grain.
const int LIGHT_SOURCE_BLOCKER_TAP_COUNT = 16;
const int LIGHT_SOURCE_SHADOW_TAP_COUNT = 32;
vec2 diskPoint(int index, int count, float turn){
    float angle = float(index)*2.39996323 + turn;
    return sqrt((float(index) + 0.5)/float(count))*vec2(cos(angle), sin(angle));
}

//The widest penumbra drawn, as a multiple of the size of the source. A penumbra is as wide as the source times the ratio of
//the distance from what casts the shadow to the surface it falls on, to the distance from the source to what casts it. The
//search for what casts the shadow has to cover the widest penumbra there could be, and a wider search finds less of what is
//there with the same number of lookups, so the ratio is capped: the shadow of something nearer the source than a third of
//the way to the surface is drawn sharper than it would be.
const float LIGHT_SOURCE_PENUMBRA_MAX_RATIO = 2.0;

//Fraction of the light of a source that reaches the surface point P of surface normal Ng, with the penumbra a source of some
//size gives: the edge of a shadow is sharp where what casts it touches the surface and widens with the distance between them
//and with the size of the source (percentage-closer soft shadows, Fernando 2005).
//
//The shadow map is drawn from the center of the source. From there, something that hides a point of the source a distance l
//from its center appears displaced over the surface by l times the ratio above. The depths in the map over the area that
//displacement can cover, the source's own outline scaled by the largest ratio, are searched for any nearer the source than
//the surface, and their average gives the ratio. The lit fraction is then the fraction of the source's outline scaled by
//that ratio that the map shows to be unshadowed. Every lookup is at a point on the plane of the surface around P and is
//compared at its own distance from the source, so that a flat surface does not shadow itself and the lookups cross from one
//face of the cube to the next without a seam.
//
//Two things keep a lit surface from shadowing itself where the map is too coarse to tell it from its own stored depth: the
//points are lifted off the surface along its normal, and each comparison is made a little nearer the source. Both are in
//proportion to the width of a texel of the map where it meets the surface, and the second grows with the slope of the surface
//to the light, across which the stored depth changes fastest.
float lightSourceShadowVisibility(int light, vec3 P, vec3 Ng){
    if( lightSourceShadowParameters[light].x < 0.0 ){
        return 1.0;
    }
    vec3 center = lightSourcePositionType[light].xyz;
    float farDistance = lightSourceShadowParameters[light].y;
    vec3 toSource = center - P;
    float distanceToSource = max(length(toSource), 1e-12);
    vec3 towardSource = toSource/distanceToSource;
    float cosIncidence = dot(Ng, towardSource);
    if( cosIncidence <= 0.0 ){
        return 1.0; //the surface faces away from the center of the source, which the map is drawn from
    }
    float texelWidth = lightSourceShadowParameters[light].z*distanceToSource;
    float slope = sqrt(max(0.0, 1.0 - cosIncidence*cosIncidence))/max(cosIncidence, 0.05);
    float biasDistance = texelWidth*(1.0 + 2.0*slope);
    vec3 origin = P + Ng*(texelWidth*1.5);

    //Any two unit vectors that span the plane of the surface
    vec3 tangent = normalize(cross(Ng, abs(Ng.z) < 0.9 ? vec3(0.0, 0.0, 1.0) : vec3(1.0, 0.0, 0.0)));
    vec3 bitangent = cross(Ng, tangent);

    //The outline of the source as two vectors from its center: its own axes for a rectangle or disk, and for a sphere, which
    //looks the same from every side, two across the line of sight. A disk of points scaled a little covers the area of a
    //rectangle.
    int type = int(lightSourcePositionType[light].w);
    vec3 outlineU;
    vec3 outlineV;
    if( type == LIGHT_SOURCE_SPHERE ){
        float radius = lightSourceAxisU[light].w;
        outlineU = normalize(cross(towardSource, abs(towardSource.z) < 0.9 ? vec3(0.0, 0.0, 1.0) : vec3(1.0, 0.0, 0.0)))*radius;
        outlineV = cross(towardSource, outlineU);
    }else{
        float cover = type == LIGHT_SOURCE_RECTANGLE ? 1.128 : 1.0;
        outlineU = lightSourceAxisU[light].xyz*(lightSourceAxisU[light].w*cover);
        outlineV = lightSourceAxisV[light].xyz*(lightSourceAxisV[light].w*cover);
    }
    //Carried along the line to the source onto the plane of the surface, which stretches them where the light is slanting.
    //The stretch is bounded, since at a grazing angle it has no limit.
    float carry = 1.0/max(cosIncidence, 0.25);
    outlineU -= towardSource*(dot(outlineU, Ng)*carry);
    outlineV -= towardSource*(dot(outlineV, Ng)*carry);

    float turn = 6.2831853*fract(52.9829189*fract(dot(gl_FragCoord.xy, vec2(0.06711056, 0.00583715))));

    //How far in front of the surface, as a fraction of the distance from the source, what shadows it is
    float blockerDepthRatio = 0.0;
    int blockerCount = 0;
    for( int i=0; i<LIGHT_SOURCE_BLOCKER_TAP_COUNT; i++ ){
        vec2 offset = diskPoint(i, LIGHT_SOURCE_BLOCKER_TAP_COUNT, turn)*LIGHT_SOURCE_PENUMBRA_MAX_RATIO;
        vec3 fromSource = origin + outlineU*offset.x + outlineV*offset.y - center;
        float distanceFromSource = length(fromSource);
        float blockerDistance = texture(lightSourceShadowDepth, lightSourceShadowCoordinate(light, fromSource)).r*farDistance;
        if( blockerDistance < distanceFromSource - biasDistance ){
            blockerDepthRatio += blockerDistance/distanceFromSource;
            blockerCount++;
        }
    }
    if( blockerCount == 0 ){
        return 1.0;
    }
    blockerDepthRatio /= float(blockerCount);
    float penumbraRatio = min((1.0 - blockerDepthRatio)/max(blockerDepthRatio, 1e-6), LIGHT_SOURCE_PENUMBRA_MAX_RATIO);

    //The edge of the sharpest shadow is still softened over a texel or two of the map, as that of the directional light is
    float sharpestRadius = SHADOW_PCF_RADIUS*texelWidth;
    float lit = 0.0;
    for( int i=0; i<LIGHT_SOURCE_SHADOW_TAP_COUNT; i++ ){
        vec2 offset = diskPoint(i, LIGHT_SOURCE_SHADOW_TAP_COUNT, turn);
        vec3 fromSource = origin + (outlineU*offset.x + outlineV*offset.y)*penumbraRatio + (tangent*offset.x + bitangent*offset.y)*sharpestRadius - center;
        float depth = (length(fromSource) - biasDistance)/farDistance;
        lit += texture(lightSourceShadowMap, vec4(lightSourceShadowCoordinate(light, fromSource), depth));
    }
    return lit/float(LIGHT_SOURCE_SHADOW_TAP_COUNT);
}

//Light reflected toward the viewer from the sphere, rectangle and disk light sources, by a surface point P of shading normal N
//and surface normal Ng seen along the unit vector V. The diffuse term is the weight diffuse times the form factor of each source
//(see lightSourceExtent()), which takes the place of the N.L of a directional light: it carries the falloff with distance, the
//angle of the surface and the size of the source, and it stays finite as the surface approaches the source.
//
//The specular term is the GGX lobe toward the representative point of the source, scaled by the fraction of the view the source
//fills. A source of some size spreads its highlight wider than a point would, which is accounted for by the ratio of the
//squared roughness to the squared roughness widened by half the sine of the source's angular radius; this makes the highlight
//of a small distant source that of a directional light of the same irradiance, and bounds that of a large near one by the
//radiance of the source, which is what a mirror would show.
//
//With the LIGHTING_PHONG_SHADOWED lighting model, the light of a source that casts shadows is cut by the fraction of it that
//geometry blocks (lightSourceShadowVisibility()).
vec3 lightSourceShading(vec3 P, vec3 N, vec3 Ng, bool normalMapped, vec3 V, vec3 albedo, float diffuse, float specularRoughness, float specularN){
    vec3 reflection = reflect(-V, N);
    vec3 shaded = vec3(0.0);
    for( int light=0; light<MAX_LIGHT_SOURCES; light++ ){
        if( light >= lightSourceCount ){
            break;
        }
        vec3 direction;
        float sinSigmaSqr;
        if( !lightSourceExtent(light, P, direction, sinSigmaSqr) ){
            continue;
        }
        sinSigmaSqr = min(sinSigmaSqr, 1.0);
        float terminator = normalMapped ? shadowTerminatorTerm(Ng, N, direction) : 1.0;
        float formFactor = sphereFormFactor(dot(N, direction), sinSigmaSqr);

        float specular = 0.0;
        if( specularN > 1.0 ){
            vec3 representative = lightSourceRepresentativeDirection(light, P, reflection);
            float widenedRoughness = min(1.0, specularRoughness + 0.5*sqrt(sinSigmaSqr));
            float widening = specularRoughness*specularRoughness/(widenedRoughness*widenedRoughness);
            specular = min(ggxSpecular(N, representative, V, specularRoughness, specularN)*sinSigmaSqr*widening, 1.0);
        }

        vec3 reflected = lightSourceRadiance[light]*terminator*(diffuse*formFactor*albedo + vec3(specular));
        //The shadow lookup is the costly part, and is skipped where there is no light for a shadow to remove
        if( reflected.r + reflected.g + reflected.b > 0.0 ){
            shaded += reflected*lightSourceShadowVisibility(light, P, Ng);
        }
    }
    return shaded;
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
    //
    //A line or point has no surface and carries a normal of zero. Normalizing that gives a normal
    //that is not a number, and with it a color that is not one, which some graphics drivers draw
    //black. It is left at zero instead: nothing then reaches it directly from a light, and it takes
    //the ambient light of a surface facing neither up nor down.
    vec3 authoredNormal = smoothShading==1 ? interpolatedNormal : normal;
    bool hasNormal = dot(authoredNormal, authoredNormal) > 0.0;
    vec3 geometricNormal = hasNormal ? normalize(authoredNormal) : vec3(0.0);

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
        if( normalMapsEnabled==1 && hasNormal && materialIndex >= 0 && materialIndex < phongMaterialTableSize ){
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

        color.rgb = lightIntensity*( AMBIENT_TINT*ambient + lightColor*(visibility*(diffuse + specular)) );

        //Sphere, rectangle and disk light sources. Lines and points have no normal to be lit by.
        if( lightSourceCount > 0 && hasNormal ){
            color.rgb += lightSourceShading(worldPosition, N, geometricNormal, normalMapped, viewDirection, albedo, phongDiffuse, specularRoughness, specularN);
        }
    }

    // Linear-light output stage: expose, tone-map, and re-encode to sRGB. Only fragments that were
    // decoded to linear light above may pass through here; glyph coverage (textureFlag==3) and
    // blended image overlays (textureFlag==4) are authored in display space and are left untouched,
    // as is all 2D screen-space geometry. Alpha is never transformed.
    if( linearPipeline==1 && textureFlag!=3 && textureFlag!=4 && coordinateFlag==1 ){
        color.rgb = linearToSrgb(tonemapACES(color.rgb*exposure));
    }

}