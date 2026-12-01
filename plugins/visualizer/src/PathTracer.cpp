/** \file "PathTracer.cpp" Ray-traced rendering of Context geometry for the Visualizer plug-in.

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

#include "PathTracer.h"

#include "CollisionDetection.h"

using namespace helios;

namespace {
    constexpr uint MISS_UUID = 0xFFFFFFFFu;

    //! Lower-case file extension including the dot, e.g. ".png"
    std::string lowerCaseExtension(const std::string &file) {
        std::string extension = getFileExtension(file);
        std::transform(extension.begin(), extension.end(), extension.begin(), [](unsigned char character) { return static_cast<char>(std::tolower(character)); });
        return extension;
    }
} // namespace

float helios::srgbToLinear(float encoded) {
    encoded = std::min(std::max(encoded, 0.f), 1.f);
    return (encoded <= 0.04045f) ? encoded / 12.92f : std::pow((encoded + 0.055f) / 1.055f, 2.4f);
}

PathTracer::PathTracer(Context *context_ptr) : context(context_ptr) {
    if (context == nullptr) {
        helios_runtime_error("ERROR (PathTracer::PathTracer): The Context pointer is null.");
    }
}

PathTracer::~PathTracer() = default;

void PathTracer::setScene(const std::vector<PathTracerPrimitive> &primitives) {
    records.clear();
    record_of_UUID.clear();

    std::vector<uint> scene_UUIDs;
    scene_UUIDs.reserve(primitives.size());
    records.reserve(primitives.size());
    for (const PathTracerPrimitive &primitive: primitives) {
        const uint UUID = primitive.UUID;
        if (!context->doesPrimitiveExist(UUID)) {
            helios_runtime_error("ERROR (PathTracer::setScene): Primitive " + std::to_string(UUID) + " does not exist in the Context.");
        }
        if (UUID >= record_of_UUID.size()) {
            record_of_UUID.resize(size_t(UUID) + 1, 0);
        }
        if (record_of_UUID[UUID] != 0) {
            helios_runtime_error("ERROR (PathTracer::setScene): Primitive " + std::to_string(UUID) + " is listed more than once. List each primitive once with its appearance.");
        }

        ShadingRecord record;
        record.UUID = UUID;
        record.type = context->getPrimitiveType(UUID);
        record.vertices = context->getPrimitiveVertices(UUID);
        record.linear_color = make_RGBcolor(srgbToLinear(primitive.color.r), srgbToLinear(primitive.color.g), srgbToLinear(primitive.color.b));

        if (primitive.use_texture_color) {
            const std::string color_texture_file = context->getPrimitiveColorTextureFile(UUID);
            if (color_texture_file.empty()) {
                helios_runtime_error("ERROR (PathTracer::setScene): Primitive " + std::to_string(UUID) + " is to be colored by its texture, but it has none. Set use_texture_color to false for it.");
            }
            if (record.type == PRIMITIVE_TYPE_VOXEL) {
                helios_runtime_error("ERROR (PathTracer::setScene): Primitive " + std::to_string(UUID) + " is a voxel colored by a texture, which the path tracer does not support yet. Set use_texture_color to false for it.");
            }
            record.uvs = context->getPrimitiveTextureUV(UUID);
            if (record.uvs.empty() && record.type == PRIMITIVE_TYPE_PATCH) {
                // A patch without (u,v) coordinates maps the whole image, as the Visualizer and the transparency test draw it
                record.uvs = {make_vec2(0, 0), make_vec2(1, 0), make_vec2(1, 1), make_vec2(0, 1)};
            }
            const size_t expected_uv_count = (record.type == PRIMITIVE_TYPE_PATCH) ? 4 : 3;
            if (record.uvs.size() != expected_uv_count) {
                helios_runtime_error("ERROR (PathTracer::setScene): Primitive " + std::to_string(UUID) + " is to be colored by its texture but has " + std::to_string(record.uvs.size()) + " texture (u,v) coordinates instead of " +
                                     std::to_string(expected_uv_count) + ".");
            }
            record.color_texture = loadTexture(color_texture_file);
        }

        records.push_back(std::move(record));
        record_of_UUID[UUID] = static_cast<uint>(records.size()); // index plus one
        scene_UUIDs.push_back(UUID);
    }

    if (scene_UUIDs.empty()) {
        collision.reset(); // nothing to trace; an empty UUID list would make buildBVH() take every primitive
        return;
    }
    collision = std::make_unique<CollisionDetection>(context);
    collision->disableMessages();
    collision->disableGPUAcceleration(); // CPU-only, so that a render is the same with and without a GPU
    collision->disableAutomaticBVHRebuilds();
    collision->buildBVH(scene_UUIDs);
}

size_t PathTracer::getScenePrimitiveCount() const {
    return records.size();
}

int PathTracer::loadTexture(const std::string &texture_file) {
    const auto existing = texture_of_file.find(texture_file);
    if (existing != texture_of_file.end()) {
        return existing->second;
    }

    LinearTexture texture;
    const std::string extension = lowerCaseExtension(texture_file);
    if (extension == ".png") {
        std::vector<RGBAcolor> pixels;
        readPNG(texture_file, texture.width, texture.height, pixels);
        texture.texels.resize(pixels.size());
        for (size_t i = 0; i < pixels.size(); i++) {
            texture.texels[i] = make_RGBcolor(srgbToLinear(pixels[i].r), srgbToLinear(pixels[i].g), srgbToLinear(pixels[i].b));
        }
    } else if (extension == ".jpg" || extension == ".jpeg") {
        std::vector<RGBcolor> pixels;
        readJPEG(texture_file, texture.width, texture.height, pixels);
        texture.texels.resize(pixels.size());
        for (size_t i = 0; i < pixels.size(); i++) {
            texture.texels[i] = make_RGBcolor(srgbToLinear(pixels[i].r), srgbToLinear(pixels[i].g), srgbToLinear(pixels[i].b));
        }
    } else {
        helios_runtime_error("ERROR (PathTracer::loadTexture): Texture file '" + texture_file + "' is not a PNG or JPEG image.");
    }
    if (texture.width == 0 || texture.height == 0 || texture.texels.size() != size_t(texture.width) * texture.height) {
        helios_runtime_error("ERROR (PathTracer::loadTexture): Texture file '" + texture_file + "' holds no image data.");
    }

    textures.push_back(std::move(texture));
    const int index = static_cast<int>(textures.size()) - 1;
    texture_of_file[texture_file] = index;
    return index;
}

void PathTracer::cameraBasis(const PathTracerCamera &camera, vec3 &forward, vec3 &right, vec3 &up) {
    if (camera.resolution.x == 0 || camera.resolution.y == 0) {
        helios_runtime_error("ERROR (PathTracer): The camera resolution is " + std::to_string(camera.resolution.x) + " x " + std::to_string(camera.resolution.y) + " pixels; both must be positive.");
    }
    if (!(camera.vertical_fov_degrees > 0.f && camera.vertical_fov_degrees < 180.f)) {
        helios_runtime_error("ERROR (PathTracer): The camera field of view is " + std::to_string(camera.vertical_fov_degrees) + " degrees; it must lie strictly between 0 and 180.");
    }
    forward = camera.lookat - camera.position;
    const float forward_length = forward.magnitude();
    if (!(forward_length > 1e-9f)) {
        helios_runtime_error("ERROR (PathTracer): The camera looks at its own position, so it has no viewing direction. Give a look-at point different from the camera position.");
    }
    const float up_length = camera.up.magnitude();
    // The tolerance of Visualizer::cameraUpVector(), so that the two accept the same cameras
    if (!(up_length > 0.f) || cross(forward, camera.up).magnitude() <= 1e-6f * forward_length * up_length) {
        helios_runtime_error("ERROR (PathTracer): The camera up direction is zero or parallel to the viewing direction, so it does not fix the camera's roll. Give an up direction perpendicular to the view.");
    }
    // The basis of glm::lookAt(), which the Visualizer's view matrix is built with
    forward = forward / forward_length;
    right = cross(forward, camera.up);
    right = right / right.magnitude();
    up = cross(right, forward);
}

vec2 PathTracer::surfaceUV(const ShadingRecord &record, const vec3 &point) {
    // The same mapping as CollisionDetection::isHitTexelOpaque(), so that a texel's color and its transparency agree
    const std::vector<vec3> &v = record.vertices;
    const std::vector<vec2> &uv = record.uvs;
    if (record.type == PRIMITIVE_TYPE_PATCH) {
        // Patch corners are (BL, BR, TR, TL); project the point onto the (BL->BR, BL->TL) basis
        const vec3 e1 = v[1] - v[0];
        const vec3 e2 = v[3] - v[0];
        const vec3 d = point - v[0];
        const float e1_sq = e1 * e1;
        const float e2_sq = e2 * e2;
        const float s = std::min(std::max((e1_sq > 0.f) ? (d * e1) / e1_sq : 0.f, 0.f), 1.f);
        const float t = std::min(std::max((e2_sq > 0.f) ? (d * e2) / e2_sq : 0.f, 0.f), 1.f);
        return (1.f - s) * (1.f - t) * uv[0] + s * (1.f - t) * uv[1] + s * t * uv[2] + (1.f - s) * t * uv[3];
    }
    // Triangle: barycentric coordinates of the point
    const vec3 e1 = v[1] - v[0];
    const vec3 e2 = v[2] - v[0];
    const vec3 d = point - v[0];
    const float dot11 = e1 * e1;
    const float dot12 = e1 * e2;
    const float dot22 = e2 * e2;
    const float denominator = dot11 * dot22 - dot12 * dot12;
    if (std::fabs(denominator) < 1e-20f) {
        return uv[0]; // degenerate triangle: it has no area to be seen on
    }
    const float beta = (dot22 * (d * e1) - dot12 * (d * e2)) / denominator;
    const float gamma = (dot11 * (d * e2) - dot12 * (d * e1)) / denominator;
    return uv[0] + beta * (uv[1] - uv[0]) + gamma * (uv[2] - uv[0]);
}

RGBcolor PathTracer::surfaceAlbedo(const ShadingRecord &record, const vec3 &point) const {
    if (record.color_texture < 0) {
        return record.linear_color;
    }
    const LinearTexture &texture = textures[record.color_texture];
    vec2 uv = surfaceUV(record, point);
    // Repeat the image outside [0,1), as the transparency test does
    uv.x -= std::floor(uv.x);
    uv.y -= std::floor(uv.y);
    // Bilinear interpolation between texel centres; image row 0 is the top, where v = 1
    const float x = uv.x * float(texture.width) - 0.5f;
    const float y = (1.f - uv.y) * float(texture.height) - 0.5f;
    const float x_floor = std::floor(x);
    const float y_floor = std::floor(y);
    const float fx = x - x_floor;
    const float fy = y - y_floor;
    auto wrap = [](int coordinate, uint size) { return static_cast<size_t>(((coordinate % int(size)) + int(size)) % int(size)); };
    const size_t x0 = wrap(int(x_floor), texture.width);
    const size_t x1 = wrap(int(x_floor) + 1, texture.width);
    const size_t y0 = wrap(int(y_floor), texture.height);
    const size_t y1 = wrap(int(y_floor) + 1, texture.height);
    const RGBcolor &c00 = texture.texels[y0 * texture.width + x0];
    const RGBcolor &c10 = texture.texels[y0 * texture.width + x1];
    const RGBcolor &c01 = texture.texels[y1 * texture.width + x0];
    const RGBcolor &c11 = texture.texels[y1 * texture.width + x1];
    auto blend = [&](float a00, float a10, float a01, float a11) { return (1.f - fy) * ((1.f - fx) * a00 + fx * a10) + fy * ((1.f - fx) * a01 + fx * a11); };
    return make_RGBcolor(blend(c00.r, c10.r, c01.r, c11.r), blend(c00.g, c10.g, c01.g, c11.g), blend(c00.b, c10.b, c01.b, c11.b));
}

void PathTracer::renderFirstHit(const PathTracerCamera &camera, PathTracerFirstHit &result) {
    vec3 forward, right, up;
    cameraBasis(camera, forward, right, up);

    const uint width = camera.resolution.x;
    const uint height = camera.resolution.y;
    const size_t pixel_count = size_t(width) * height;
    result.albedo.assign(pixel_count, make_RGBcolor(0, 0, 0));
    result.pixel_UUIDs.assign(pixel_count, 0);
    result.depth.assign(pixel_count, -1.f);
    if (collision == nullptr) {
        return; // empty scene
    }

    // The projection of Visualizer::updatePerspectiveTransformation(): normalized device coordinates run from -1 at the left (bottom)
    // to +1 at the right (top), the principal point is where the optical axis lands, and a point at depth d along the viewing direction
    // and offsets (a, b) d along right and up lands at x = principal_x + a / (aspect tan(fov/2)), y = principal_y + b / tan(fov/2).
    const float tan_half_fov = std::tan(0.5f * deg2rad(camera.vertical_fov_degrees));
    const float aspect = float(width) / float(height);
    float principal_x = 0.f, principal_y = 0.f;
    if (camera.principal_point_set) {
        principal_x = 2.f * camera.principal_point.x / float(width) - 1.f;
        principal_y = 1.f - 2.f * camera.principal_point.y / float(height);
    }

    std::vector<vec3> origins(pixel_count, camera.position);
    std::vector<vec3> directions(pixel_count);
#pragma omp parallel for
    for (long long pixel = 0; pixel < static_cast<long long>(pixel_count); pixel++) {
        const uint row = static_cast<uint>(pixel / width);
        const uint column = static_cast<uint>(pixel % width);
        const float x_ndc = 2.f * (float(column) + 0.5f) / float(width) - 1.f;
        const float y_ndc = 1.f - 2.f * (float(row) + 0.5f) / float(height);
        const float a = (x_ndc - principal_x) * aspect * tan_half_fov;
        const float b = (y_ndc - principal_y) * tan_half_fov;
        directions[pixel] = forward + a * right + b * up; // unit length along the viewing direction, so depth = distance / |direction|
    }

    std::vector<float> hit_distance(pixel_count);
    std::vector<vec3> hit_normal(pixel_count);
    std::vector<uint> hit_UUID(pixel_count);
    collision->castRaysSoA(origins.data(), directions.data(), pixel_count, -1.f, hit_distance.data(), hit_normal.data(), hit_UUID.data());

    // An exception cannot leave an OpenMP parallel region, so a hit on a primitive outside the scene is recorded and raised afterwards
    uint UUID_outside_scene = MISS_UUID;
#pragma omp parallel for
    for (long long pixel = 0; pixel < static_cast<long long>(pixel_count); pixel++) {
        const uint UUID = hit_UUID[pixel];
        if (UUID == MISS_UUID) {
            continue;
        }
        if (UUID >= record_of_UUID.size() || record_of_UUID[UUID] == 0) {
#pragma omp critical(path_tracer_outside_scene)
            UUID_outside_scene = UUID;
            continue;
        }
        const ShadingRecord &record = records[record_of_UUID[UUID] - 1];
        const float direction_length = directions[pixel].magnitude();
        const vec3 hit_point = camera.position + (hit_distance[pixel] / direction_length) * directions[pixel];
        result.pixel_UUIDs[pixel] = UUID + 1;
        result.depth[pixel] = hit_distance[pixel] / direction_length;
        result.albedo[pixel] = surfaceAlbedo(record, hit_point);
    }
    if (UUID_outside_scene != MISS_UUID) {
        helios_runtime_error("ERROR (PathTracer::renderFirstHit): A ray hit primitive " + std::to_string(UUID_outside_scene) + ", which is not in the scene given to setScene(). This is a bug in the path tracer.");
    }
}
