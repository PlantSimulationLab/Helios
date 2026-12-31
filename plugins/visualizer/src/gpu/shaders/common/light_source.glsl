// Light sources of a finite size on the GPU: a line-by-line port of PathTracerLightSet in plugins/visualizer/src/PathTracerLightSource.cpp.
// Any change there must be made here too. Needs lighting.glsl (the parameters buffer, which holds the sources) and material.glsl (PI).

const uint LIGHT_SPHERE = 0u;
const uint LIGHT_RECTANGLE = 1u;
const uint LIGHT_DISK = 2u;

uint lightCount() {
    return parameters.scene_info.z;
}

bool lightSphereCone(vec3 center, float radius, vec3 point, out vec3 axis, out float center_distance, out float one_minus_cos) {
    vec3 to_center = center - point;
    center_distance = length(to_center);
    if (!(center_distance > radius)) {
        return false;
    }
    axis = to_center / center_distance;
    float sine = radius / center_distance;
    one_minus_cos = sine * sine / (1.0 + sqrt(max(0.0, 1.0 - sine * sine)));
    return one_minus_cos > 0.0;
}

float lightReach(uint index, vec3 point) {
    LightSource light = parameters.lights[index];
    vec3 from_center = point - light.position_shape.xyz;
    uint shape = uint(light.position_shape.w);
    float strength = light.radiance_strength.w;
    float half_x = light.axis_x.w;
    if (shape == LIGHT_SPHERE) {
        float distance_squared = dot(from_center, from_center);
        float radius_squared = half_x * half_x;
        return (distance_squared > radius_squared) ? strength * radius_squared / distance_squared : 0.0;
    }
    float height = dot(from_center, light.normal_area.xyz);
    if (!(height > 0.0)) {
        return 0.0;
    }
    float x = dot(from_center, light.axis_x.xyz);
    float y = dot(from_center, light.axis_y.xyz);
    float beyond_x;
    float beyond_y;
    if (shape == LIGHT_DISK) {
        float radial = sqrt(x * x + y * y);
        beyond_x = max(radial - half_x, 0.0);
        beyond_y = 0.0;
    } else {
        beyond_x = max(abs(x) - half_x, 0.0);
        beyond_y = max(abs(y) - light.axis_y.w, 0.0);
    }
    float distance_squared = height * height + beyond_x * beyond_x + beyond_y * beyond_y;
    float area = light.normal_area.w;
    return strength * (height / sqrt(distance_squared)) * area / (PI * distance_squared + area);
}

float lightTotalReach(vec3 point) {
    float total = 0.0;
    for (uint index = 0u; index < lightCount(); index++) {
        total += lightReach(index, point);
    }
    return total;
}

float lightPdf(uint index, vec3 point, vec3 direction, float distance, float total) {
    float choice = lightReach(index, point) / total;
    if (!(choice > 0.0)) {
        return 0.0;
    }
    LightSource light = parameters.lights[index];
    if (uint(light.position_shape.w) == LIGHT_SPHERE) {
        vec3 axis;
        float center_distance;
        float one_minus_cos;
        return lightSphereCone(light.position_shape.xyz, light.axis_x.w, point, axis, center_distance, one_minus_cos) ? choice / (2.0 * PI * one_minus_cos) : 0.0;
    }
    float cosine = -dot(direction, light.normal_area.xyz);
    return (cosine > 0.0) ? choice * distance * distance / (light.normal_area.w * cosine) : 0.0;
}

bool lightSample(vec3 point, float u_choice, float u1, float u2, out vec3 direction, out float distance, out float pdf, out vec3 radiance) {
    float total = lightTotalReach(point);
    if (!(total > 0.0)) {
        return false;
    }
    float target = u_choice * total;
    float running = 0.0;
    uint chosen = lightCount();
    for (uint index = 0u; index < lightCount(); index++) {
        float share = lightReach(index, point);
        if (share > 0.0) {
            chosen = index;
            running += share;
            if (running > target) {
                break;
            }
        }
    }
    LightSource light = parameters.lights[chosen];
    uint shape = uint(light.position_shape.w);
    float half_x = light.axis_x.w;
    radiance = light.radiance_strength.xyz;
    if (shape == LIGHT_SPHERE) {
        vec3 axis;
        float center_distance;
        float one_minus_cos;
        if (!lightSphereCone(light.position_shape.xyz, half_x, point, axis, center_distance, one_minus_cos)) {
            return false;
        }
        float one_minus_cos_theta = u1 * one_minus_cos;
        float cos_theta = 1.0 - one_minus_cos_theta;
        float sin_theta_squared = max(0.0, one_minus_cos_theta * (2.0 - one_minus_cos_theta));
        float sin_theta = sqrt(sin_theta_squared);
        float phi = 2.0 * PI * u2;
        vec3 helper = (abs(axis.x) > 0.9) ? vec3(0.0, 1.0, 0.0) : vec3(1.0, 0.0, 0.0);
        vec3 tangent = cross(helper, axis);
        tangent = tangent / length(tangent);
        vec3 bitangent = cross(axis, tangent);
        direction = sin_theta * cos(phi) * tangent + sin_theta * sin(phi) * bitangent + cos_theta * axis;
        float half_chord_squared = half_x * half_x - center_distance * center_distance * sin_theta_squared;
        distance = center_distance * cos_theta - sqrt(max(0.0, half_chord_squared));
    } else {
        float x;
        float y;
        if (shape == LIGHT_DISK) {
            float radius = half_x * sqrt(u1);
            float phi = 2.0 * PI * u2;
            x = radius * cos(phi);
            y = radius * sin(phi);
        } else {
            x = (2.0 * u1 - 1.0) * half_x;
            y = (2.0 * u2 - 1.0) * light.axis_y.w;
        }
        vec3 to_source = light.position_shape.xyz + x * light.axis_x.xyz + y * light.axis_y.xyz - point;
        distance = length(to_source);
        if (!(distance > 0.0)) {
            return false;
        }
        direction = to_source / distance;
    }
    pdf = lightPdf(chosen, point, direction, distance, total);
    return pdf > 0.0 && !isinf(pdf);
}

bool lightIntersect(uint index, vec3 origin, vec3 direction, out float distance) {
    LightSource light = parameters.lights[index];
    vec3 to_center = light.position_shape.xyz - origin;
    uint shape = uint(light.position_shape.w);
    float half_x = light.axis_x.w;
    if (shape == LIGHT_SPHERE) {
        float radius_squared = half_x * half_x;
        float along = dot(to_center, direction);
        if (!(along > 0.0) || dot(to_center, to_center) <= radius_squared) {
            return false;
        }
        vec3 perpendicular = to_center - along * direction;
        float half_chord_squared = radius_squared - dot(perpendicular, perpendicular);
        if (half_chord_squared < 0.0) {
            return false;
        }
        distance = along - sqrt(half_chord_squared);
        return distance > 0.0;
    }
    float approach = -dot(direction, light.normal_area.xyz);
    if (!(approach > 0.0)) {
        return false;
    }
    distance = -dot(to_center, light.normal_area.xyz) / approach;
    if (!(distance > 0.0) || isinf(distance)) {
        return false;
    }
    vec3 on_plane = distance * direction - to_center;
    float x = dot(on_plane, light.axis_x.xyz);
    float y = dot(on_plane, light.axis_y.xyz);
    if (shape == LIGHT_DISK) {
        return x * x + y * y <= half_x * half_x;
    }
    return abs(x) <= half_x && abs(y) <= light.axis_y.w;
}
