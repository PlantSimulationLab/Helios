/** \file "PathTracerLightSource.cpp" Light sources of a finite size in the path tracer of the Visualizer plug-in.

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

// Everything a ray needs of a light source is computed the same way on the GPU: any change here must be made in
// gpu/shaders/common/light_source.glsl too.

#include "PathTracerLightSource.h"

using namespace helios;

namespace {
    //! The part of a sphere seen from a point outside it: the cone it fills
    struct SphereCone {
        vec3 axis; //!< Unit vector toward the center
        float center_distance;
        float one_minus_cos; //!< 1 - cos of the half-angle, computed so that a small or distant sphere keeps its precision
    };

    //! False from inside the sphere, whose surface emits outward only
    bool sphereCone(const vec3 &center, float radius, const vec3 &point, SphereCone &cone) {
        const vec3 to_center = center - point;
        cone.center_distance = to_center.magnitude();
        if (!(cone.center_distance > radius)) {
            return false;
        }
        cone.axis = to_center / cone.center_distance;
        const float sine = radius / cone.center_distance;
        cone.one_minus_cos = sine * sine / (1.f + std::sqrt(std::max(0.f, 1.f - sine * sine)));
        return cone.one_minus_cos > 0.f;
    }

    bool finite(const vec3 &v) {
        return std::isfinite(v.x) && std::isfinite(v.y) && std::isfinite(v.z);
    }
} // namespace

PathTracerLightSet::PathTracerLightSet(const std::vector<PathTracerLightSource> &sources) {
    for (size_t index = 0; index < sources.size(); index++) {
        const PathTracerLightSource &source = sources[index];
        const std::string which = "ERROR (PathTracer::renderRadiance): Light source " + std::to_string(index) + " ";
        if (!finite(source.position)) {
            helios_runtime_error(which + "has a position that is not finite.");
        }
        if (!(source.half_x > 0.f) || !(source.half_y > 0.f) || !std::isfinite(source.half_x) || !std::isfinite(source.half_y)) {
            helios_runtime_error(which + "has a size that is not positive and finite.");
        }
        if (!finite(source.exitance) || source.exitance.x < 0.f || source.exitance.y < 0.f || source.exitance.z < 0.f) {
            helios_runtime_error(which + "gives off light that is not finite and non-negative.");
        }
        Light light;
        light.source = source;
        if (source.shape != PathTracerLightSource::SPHERE) {
            // Written so that an axis that is not finite is refused too
            const bool perpendicular_units = std::fabs(source.axis_x.magnitude() - 1.f) < 1e-3f && std::fabs(source.axis_y.magnitude() - 1.f) < 1e-3f && std::fabs(source.axis_x * source.axis_y) < 1e-3f;
            if (!perpendicular_units) {
                helios_runtime_error(which + "has axes that are not perpendicular unit vectors.");
            }
            light.normal = cross(source.axis_x, source.axis_y);
            light.normal = light.normal / light.normal.magnitude();
        }
        switch (source.shape) {
            case PathTracerLightSource::SPHERE:
                light.area = 4.f * PI_F * source.half_x * source.half_x;
                break;
            case PathTracerLightSource::RECTANGLE:
                light.area = 4.f * source.half_x * source.half_y;
                break;
            case PathTracerLightSource::DISK:
                light.area = PI_F * source.half_x * source.half_x;
                break;
        }
        light.radiance = source.exitance / PI_F;
        light.strength = 0.2126f * source.exitance.x + 0.7152f * source.exitance.y + 0.0722f * source.exitance.z;
        if (light.strength > 0.f) {
            light_list.push_back(light);
        }
    }
}

float PathTracerLightSet::reach(size_t index, const vec3 &point) const {
    const Light &light = light_list[index];
    const PathTracerLightSource &source = light.source;
    const vec3 from_center = point - source.position;
    if (source.shape == PathTracerLightSource::SPHERE) {
        const float distance_squared = from_center * from_center;
        const float radius_squared = source.half_x * source.half_x;
        return (distance_squared > radius_squared) ? light.strength * radius_squared / distance_squared : 0.f;
    }
    const float height = from_center * light.normal;
    if (!(height > 0.f)) {
        return 0.f; // behind the emitting face
    }
    // From the point of the source nearest to the point lit, so that a long lamp counts fully all along its length
    const float x = from_center * source.axis_x;
    const float y = from_center * source.axis_y;
    float beyond_x, beyond_y;
    if (source.shape == PathTracerLightSource::DISK) {
        const float radial = std::sqrt(x * x + y * y);
        beyond_x = std::max(radial - source.half_x, 0.f);
        beyond_y = 0.f;
    } else {
        beyond_x = std::max(std::fabs(x) - source.half_x, 0.f);
        beyond_y = std::max(std::fabs(y) - source.half_y, 0.f);
    }
    const float distance_squared = height * height + beyond_x * beyond_x + beyond_y * beyond_y;
    return light.strength * (height / std::sqrt(distance_squared)) * light.area / (PI_F * distance_squared + light.area);
}

float PathTracerLightSet::totalReach(const vec3 &point) const {
    float total = 0.f;
    for (size_t index = 0; index < light_list.size(); index++) {
        total += reach(index, point);
    }
    return total;
}

bool PathTracerLightSet::sample(const vec3 &point, float u_choice, float u1, float u2, vec3 &direction, float &distance, float &pdf_out, vec3 &radiance) const {
    const float total = totalReach(point);
    if (!(total > 0.f)) {
        return false;
    }
    // The last source with any reach is taken when rounding leaves the sum short of the number drawn
    const float target = u_choice * total;
    float running = 0.f;
    size_t chosen = light_list.size();
    for (size_t index = 0; index < light_list.size(); index++) {
        const float share = reach(index, point);
        if (share > 0.f) {
            chosen = index;
            running += share;
            if (running > target) {
                break;
            }
        }
    }
    const Light &light = light_list[chosen];
    const PathTracerLightSource &source = light.source;
    radiance = light.radiance;
    if (source.shape == PathTracerLightSource::SPHERE) {
        // Uniform in solid angle over the cone the sphere fills
        SphereCone cone;
        if (!sphereCone(source.position, source.half_x, point, cone)) {
            return false;
        }
        const float one_minus_cos_theta = u1 * cone.one_minus_cos;
        const float cos_theta = 1.f - one_minus_cos_theta;
        const float sin_theta_squared = std::max(0.f, one_minus_cos_theta * (2.f - one_minus_cos_theta));
        const float sin_theta = std::sqrt(sin_theta_squared);
        const float phi = 2.f * PI_F * u2;
        const vec3 helper = (std::fabs(cone.axis.x) > 0.9f) ? make_vec3(0, 1, 0) : make_vec3(1, 0, 0);
        vec3 tangent = cross(helper, cone.axis);
        tangent = tangent / tangent.magnitude();
        const vec3 bitangent = cross(cone.axis, tangent);
        direction = sin_theta * std::cos(phi) * tangent + sin_theta * std::sin(phi) * bitangent + cos_theta * cone.axis;
        const float half_chord_squared = source.half_x * source.half_x - cone.center_distance * cone.center_distance * sin_theta_squared;
        distance = cone.center_distance * cos_theta - std::sqrt(std::max(0.f, half_chord_squared));
    } else {
        // Uniform over the area
        float x, y;
        if (source.shape == PathTracerLightSource::DISK) {
            const float radius = source.half_x * std::sqrt(u1);
            const float phi = 2.f * PI_F * u2;
            x = radius * std::cos(phi);
            y = radius * std::sin(phi);
        } else {
            x = (2.f * u1 - 1.f) * source.half_x;
            y = (2.f * u2 - 1.f) * source.half_y;
        }
        const vec3 to_source = source.position + x * source.axis_x + y * source.axis_y - point;
        distance = to_source.magnitude();
        if (!(distance > 0.f)) {
            return false;
        }
        direction = to_source / distance;
    }
    pdf_out = pdf(chosen, point, direction, distance, total);
    return pdf_out > 0.f && std::isfinite(pdf_out);
}

float PathTracerLightSet::pdf(size_t index, const vec3 &point, const vec3 &direction, float distance, float total) const {
    const float choice = reach(index, point) / total;
    if (!(choice > 0.f)) {
        return 0.f;
    }
    const Light &light = light_list[index];
    if (light.source.shape == PathTracerLightSource::SPHERE) {
        SphereCone cone;
        return sphereCone(light.source.position, light.source.half_x, point, cone) ? choice / (2.f * PI_F * cone.one_minus_cos) : 0.f;
    }
    const float cosine = -1.f * (direction * light.normal);
    return (cosine > 0.f) ? choice * distance * distance / (light.area * cosine) : 0.f;
}

bool PathTracerLightSet::intersect(size_t index, const vec3 &origin, const vec3 &direction, float &distance) const {
    const Light &light = light_list[index];
    const PathTracerLightSource &source = light.source;
    const vec3 to_center = source.position - origin;
    if (source.shape == PathTracerLightSource::SPHERE) {
        const float radius_squared = source.half_x * source.half_x;
        const float along = to_center * direction;
        if (!(along > 0.f) || to_center * to_center <= radius_squared) {
            return false;
        }
        const vec3 perpendicular = to_center - along * direction;
        const float half_chord_squared = radius_squared - perpendicular * perpendicular;
        if (half_chord_squared < 0.f) {
            return false;
        }
        distance = along - std::sqrt(half_chord_squared);
        return distance > 0.f;
    }
    const float approach = -1.f * (direction * light.normal);
    if (!(approach > 0.f)) {
        return false; // from behind, or along the face
    }
    distance = -1.f * (to_center * light.normal) / approach;
    if (!(distance > 0.f) || !std::isfinite(distance)) {
        return false;
    }
    const vec3 on_plane = distance * direction - to_center;
    const float x = on_plane * source.axis_x;
    const float y = on_plane * source.axis_y;
    if (source.shape == PathTracerLightSource::DISK) {
        return x * x + y * y <= source.half_x * source.half_x;
    }
    return std::fabs(x) <= source.half_x && std::fabs(y) <= source.half_y;
}
