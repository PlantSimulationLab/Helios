/** \file "main.cpp" Ray-throughput benchmark and Blender export for the Visualizer path tracer (Stage 0).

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

// Builds the reference scenes used to compare the planned Visualizer path tracer against Blender Cycles, and either
//  (a) measures how fast CollisionDetection traces the ray waves a path tracer would issue for one sample per pixel, or
//  (b) exports the scene (OBJ + MTL + textures) and a JSON description of camera and sun for blender_render.py, and/or
//  (c) writes the fraction of each pixel covered by geometry (supersampled camera rays) as a PNG, which
//      blender_render.py --coverage-check compares with Cycles' film alpha to confirm both see the same pixels.
//
// Usage: pathtracer_vs_cycles <scene> [--throughput] [--export <directory>] [--coverage <png>] [--coverage-samples N]
//                                     [--no-ground] [--bounces N] [--width W] [--height H] [--repeats N] [--results <csv file>]
//   scene: bean_canopy | almond_tree | leaf_field | leaf_field_nomask | flat_ground | sky_view
//
// --render <file> renders the view with Visualizer::renderPathTraced() (".exr" for linear radiance), lit by a uniform white sky of
// radiance --sky-strength and, when --sun-irradiance is positive, the sun in the scene's sun direction; --samples and --bounces set
// the samples per pixel and the bounce limit. The flat_ground scene is a single 4 x 4 m patch of albedo 0.5 with no plants and no extra
// ground, whose radiance under that lighting is known exactly: 0.5 (E cos(theta) / pi + L_sky). --flat-albedo A sets its albedo (0 leaves
// only the specular coat of the default material).
//
// Renders use the 1-pixel box filter of blender_render.py --match-helios-pathtracer unless --blackman-harris asks for the Visualizer's
// default (Cycles' default) filter, and PNG/JPEG renders use the AgX view transform unless --standard-view is given. The Visualizer's
// denoiser is off unless --denoise is given.
//
// --nishita lights the render with the Visualizer's physical sky (setPathTraceSkyNishita() with default settings: a clear day at sea
// level), the counterpart of blender_render.py without --world-strength, instead of the uniform sky and sun. The sky_view scene looks
// at the sky with nothing in view (one patch far below the camera, out of sight), toward the horizon below a sun at 20 degrees, so a
// render compares the sky itself. --no-sun-disc leaves the sun disc out of the physical sky (dome light only), and --sun-elevation D
// moves the sun to D degrees above the horizon at the same azimuth (default 50, and 20 for sky_view); blender_render.py reads both from
// the exported scene.json. --sun-intensity I multiplies the Helios sun disc only (0.8 brings its light close to Blender's, which darkens
// the limb of the disc), and --nishita-strength S the whole sky, sun included (blender_render.py --nishita-strength S sets the
// same on Blender's sky). --ground-color R G B (sRGB) sets the physical sky's ground below the horizon, and --no-ground-fade shows
// that ground to the camera instead of fading it toward black.
//
// Materials: Helios renders use the path tracer's material data defaults (a Principled-like coat, roughness 0.5, specular 0.5).
// --matte sets render_specular to 0 on every material (Lambertian surfaces, for comparison with blender_render.py
// --match-helios-pathtracer), and --leaf-transmission T sets render_transmission to T on every textured material (the leaves; compare
// with blender_render.py --leaf-translucency T; plant leaves carry 0.4 by default, which --leaf-transmission 0 removes), and
// --leaf-roughness R sets their render_roughness (0.4 by default for plant leaves; 0.5 matches blender_render.py's Principled BSDF). --leaf-specular S sets render_specular to S on the textured materials (Blender's
// translucency mix weakens the leaves' coat to (1 - T) of its strength, so S = 0.5 (1 - T) approximates it).

#include "CollisionDetection.h"
#include "PlantArchitecture.h"
#include "Visualizer.h"

using namespace helios;

namespace {

    constexpr uint MISS_UUID = 0xFFFFFFFFu;

    //! Camera and sun shared by the throughput benchmark and the Blender export, so both see the same view.
    struct SceneView {
        vec3 camera_position;
        vec3 camera_lookat;
        vec3 camera_up = make_vec3(0, 0, 1);
        float vertical_fov_degrees = 35.f;
        vec3 sun_direction; //!< Unit vector pointing toward the sun
    };

    struct BenchmarkOptions {
        std::string scene;
        bool throughput = false;
        std::string export_directory;
        uint width = 1920;
        uint height = 1080;
        uint repeats = 3;
        uint bounces = 4; //!< Diffuse bounces per path, matching the Cycles diffuse bounce limit in blender_render.py
        std::string results_file = "../results/ray_throughput.csv";
        std::string coverage_file;
        uint coverage_samples = 8; //!< Sub-pixel rays per axis for the coverage image
        bool add_ground = true; //!< false (--no-ground) leaves the plants alone, so a coverage check tests leaf alpha against an empty background
        std::string render_file; //!< Path-traced render through the Visualizer
        uint render_samples = 64;
        uint render_seed = 0; //!< Seed of the path tracer's sampler (--seed)
        bool write_aovs = false; //!< Write albedo, normal, depth and primitive channels into an EXR render (--aovs)
        float sky_strength = 0.f; //!< Radiance of the uniform white sky
        float sun_irradiance = 0.f; //!< Irradiance of the sun on a surface facing it; 0 for no sun
        float sun_diameter = 0.545f; //!< Angular diameter of the sun in degrees
        float exposure = 0.f; //!< Exposure in stops for a PNG or JPEG render
        bool nishita = false; //!< Light the render with the physical sky instead of the uniform sky and sun
        bool matte = false; //!< Lambertian surfaces (render_specular 0) instead of the material data defaults
        bool blackman_harris = false; //!< Blackman-Harris pixel filter of width 1.5 (Cycles' default) instead of the 1-pixel box filter of blender_render.py --match-helios-pathtracer
        bool standard_view = false; //!< Standard view transform for PNG/JPEG renders instead of AgX
        bool denoise = false; //!< Denoise the Helios render (--denoise); off by default, so that comparisons with Cycles see the raw estimate
        std::string device = "cpu"; //!< Device of the Helios render (--device cpu|vulkan|auto); the CPU by default, so that numbers never change backend silently
        bool software_traversal = false; //!< Trace rays in software on a GPU that has ray-tracing hardware (--software-traversal)
        bool smooth_shading = false; //!< Shade curved objects and meshes with vertex normals smoothly, as the Visualizer does by default (--smooth-shading)
        float leaf_transmission = -1.f; //!< render_transmission of textured materials (--leaf-transmission); not set when negative
        float leaf_roughness = -1.f; //!< render_roughness of textured materials (--leaf-roughness); not set when negative
        float leaf_specular = -1.f; //!< render_specular of textured materials (--leaf-specular); not set when negative
        float flat_albedo = 0.5f; //!< Linear albedo of the flat_ground patch (--flat-albedo)
        bool nishita_sun_disc = true; //!< false (--no-sun-disc) leaves the sun disc out of the physical sky
        float nishita_sun_intensity = 1.f; //!< Multiplier of the physical sky's sun disc (--sun-intensity)
        float nishita_strength = 1.f; //!< Multiplier of the whole physical sky, sun included (--nishita-strength)
        float sun_elevation_degrees = -1000.f; //!< Sun elevation override (--sun-elevation); the view's default when below -90
        bool ground_color_set = false; //!< Whether --ground-color was given
        RGBcolor ground_color; //!< Color of the physical sky's ground (--ground-color)
        bool ground_fade = true; //!< false (--no-ground-fade) shows the physical sky's ground to the camera
    };

    void usageError(const std::string &message) {
        helios_runtime_error(
                "ERROR (pathtracer_vs_cycles): " + message +
                "\nUsage: pathtracer_vs_cycles <bean_canopy|almond_tree|leaf_field|leaf_field_nomask|flat_ground|sky_view> [--throughput] [--export <directory>] [--coverage <png>] [--coverage-samples N] [--render <file>] [--nishita] [--blackman-harris] [--standard-view] [--denoise] [--device cpu|vulkan|auto] [--software-traversal] [--smooth-shading] [--matte] [--leaf-transmission T] [--leaf-roughness R] [--leaf-specular S] [--flat-albedo A] [--no-sun-disc] [--sun-intensity I] [--nishita-strength S] [--sun-elevation D] [--ground-color R G B] [--no-ground-fade] [--samples N] [--seed S] [--aovs] [--sky-strength L] [--sun-irradiance E] [--sun-diameter D] [--exposure EV] [--no-ground] [--bounces N] [--width W] [--height H] [--repeats N] [--results <csv file>]");
    }

    BenchmarkOptions parseArguments(int argc, char **argv) {
        BenchmarkOptions options;
        if (argc < 2) {
            usageError("No scene given.");
        }
        options.scene = argv[1];
        for (int i = 2; i < argc; i++) {
            const std::string argument = argv[i];
            auto nextValue = [&]() -> std::string {
                if (i + 1 >= argc) {
                    usageError("Option " + argument + " needs a value.");
                }
                return argv[++i];
            };
            if (argument == "--throughput") {
                options.throughput = true;
            } else if (argument == "--export") {
                options.export_directory = nextValue();
            } else if (argument == "--width") {
                options.width = static_cast<uint>(std::stoul(nextValue()));
            } else if (argument == "--height") {
                options.height = static_cast<uint>(std::stoul(nextValue()));
            } else if (argument == "--bounces") {
                options.bounces = static_cast<uint>(std::stoul(nextValue()));
            } else if (argument == "--repeats") {
                options.repeats = static_cast<uint>(std::stoul(nextValue()));
            } else if (argument == "--results") {
                options.results_file = nextValue();
            } else if (argument == "--coverage") {
                options.coverage_file = nextValue();
            } else if (argument == "--render") {
                options.render_file = nextValue();
            } else if (argument == "--samples") {
                options.render_samples = static_cast<uint>(std::stoul(nextValue()));
            } else if (argument == "--seed") {
                options.render_seed = static_cast<uint>(std::stoul(nextValue()));
            } else if (argument == "--aovs") {
                options.write_aovs = true;
            } else if (argument == "--sky-strength") {
                options.sky_strength = std::stof(nextValue());
            } else if (argument == "--sun-irradiance") {
                options.sun_irradiance = std::stof(nextValue());
            } else if (argument == "--exposure") {
                options.exposure = std::stof(nextValue());
            } else if (argument == "--sun-diameter") {
                options.sun_diameter = std::stof(nextValue());
            } else if (argument == "--nishita") {
                options.nishita = true;
            } else if (argument == "--flat-albedo") {
                options.flat_albedo = std::stof(nextValue());
                if (!(options.flat_albedo >= 0.f && options.flat_albedo <= 1.f)) {
                    usageError("--flat-albedo must lie between 0 and 1.");
                }
            } else if (argument == "--blackman-harris") {
                options.blackman_harris = true;
            } else if (argument == "--standard-view") {
                options.standard_view = true;
            } else if (argument == "--device") {
                options.device = nextValue();
                if (options.device != "cpu" && options.device != "auto" && options.device != "vulkan") {
                    usageError("--device must be cpu, vulkan or auto.");
                }
            } else if (argument == "--software-traversal") {
                options.software_traversal = true;
            } else if (argument == "--smooth-shading") {
                options.smooth_shading = true;
            } else if (argument == "--denoise") {
                options.denoise = true;
            } else if (argument == "--matte") {
                options.matte = true;
            } else if (argument == "--leaf-roughness") {
                options.leaf_roughness = std::stof(nextValue());
                if (!(options.leaf_roughness >= 0.f && options.leaf_roughness <= 1.f)) {
                    usageError("--leaf-roughness must lie between 0 and 1.");
                }
            } else if (argument == "--leaf-specular") {
                options.leaf_specular = std::stof(nextValue());
                if (!(options.leaf_specular >= 0.f && options.leaf_specular <= 1.f)) {
                    usageError("--leaf-specular must lie between 0 and 1.");
                }
            } else if (argument == "--leaf-transmission") {
                options.leaf_transmission = std::stof(nextValue());
                if (!(options.leaf_transmission >= 0.f && options.leaf_transmission <= 1.f)) {
                    usageError("--leaf-transmission must lie between 0 and 1.");
                }
            } else if (argument == "--ground-color") {
                const float red = std::stof(nextValue());
                const float green = std::stof(nextValue());
                const float blue = std::stof(nextValue());
                options.ground_color = make_RGBcolor(red, green, blue);
                options.ground_color_set = true;
            } else if (argument == "--no-ground-fade") {
                options.ground_fade = false;
            } else if (argument == "--nishita-strength") {
                options.nishita_strength = std::stof(nextValue());
                if (!(options.nishita_strength >= 0.f)) {
                    usageError("--nishita-strength must not be negative.");
                }
            } else if (argument == "--sun-intensity") {
                options.nishita_sun_intensity = std::stof(nextValue());
                if (!(options.nishita_sun_intensity >= 0.f)) {
                    usageError("--sun-intensity must not be negative.");
                }
            } else if (argument == "--no-sun-disc") {
                options.nishita_sun_disc = false;
            } else if (argument == "--sun-elevation") {
                options.sun_elevation_degrees = std::stof(nextValue());
                if (!(options.sun_elevation_degrees >= -90.f && options.sun_elevation_degrees <= 90.f)) {
                    usageError("--sun-elevation must lie between -90 and 90 degrees.");
                }
            } else if (argument == "--no-ground") {
                options.add_ground = false;
            } else if (argument == "--coverage-samples") {
                options.coverage_samples = static_cast<uint>(std::stoul(nextValue()));
            } else {
                usageError("Unknown option " + argument + ".");
            }
        }
        if (!options.throughput && options.export_directory.empty() && options.coverage_file.empty() && options.render_file.empty()) {
            usageError("Nothing to do: give --throughput, --export <directory>, --coverage <png> and/or --render <file>.");
        }
        if (options.nishita && (options.sky_strength > 0.f || options.sun_irradiance > 0.f)) {
            usageError("--nishita replaces the uniform sky and sun; do not combine it with --sky-strength or --sun-irradiance.");
        }
        if (options.width == 0 || options.height == 0 || options.repeats == 0 || options.coverage_samples == 0) {
            usageError("--width, --height, --repeats and --coverage-samples must be positive.");
        }
        return options;
    }

    //! Square ground tile centred below the plants, three times their horizontal extent, in 0.5 m subdivisions.
    void addGround(Context &context) {
        vec2 xbounds, ybounds, zbounds;
        context.getDomainBoundingBox(xbounds, ybounds, zbounds);
        const float side = 3.f * std::max(xbounds.y - xbounds.x, ybounds.y - ybounds.x);
        const vec3 center(0.5f * (xbounds.x + xbounds.y), 0.5f * (ybounds.x + ybounds.y), 0.f);
        const int subdivisions = std::max(1, int(side / 0.5f));
        context.addTile(center, make_vec2(side, side), make_SphericalCoord(0, 0), make_int2(subdivisions, subdivisions), make_RGBcolor(0.35f, 0.27f, 0.2f));
    }

    //! Canopy of bean plants: PlantArchitecture geometry with alpha-masked leaf textures.
    void buildBeanCanopy(Context &context) {
        PlantArchitecture plantarchitecture(&context);
        plantarchitecture.disableMessages();
        plantarchitecture.loadPlantModelFromLibrary("bean");
        plantarchitecture.buildPlantCanopyFromLibrary(make_vec3(0, 0, 0), make_vec2(0.3f, 0.3f), make_int2(8, 8), 45.f);
    }

    //! Single almond tree in leaf.
    void buildAlmondTree(Context &context) {
        PlantArchitecture plantarchitecture(&context);
        plantarchitecture.disableMessages();
        plantarchitecture.loadPlantModelFromLibrary("almond");
        plantarchitecture.buildPlantInstanceFromLibrary(make_vec3(0, 0, 0), 913.f);
    }

    //! Dense field of randomly oriented leaf patches (LAI 3): the alpha-test-heavy case. Without masks the same patches are solid.
    void buildLeafField(Context &context, bool use_alpha_masks) {
        const float domain_width = 6.f;
        const float canopy_height = 1.f;
        const float leaf_area_index = 3.f;
        const vec2 leaf_size = make_vec2(0.06f, 0.04f);
        const char *leaf_texture = "plugins/plantarchitecture/assets/textures/AppleLeaf.png";

        // The masked leaf covers only part of its patch, so the patch count is set from the masked (one-sided) area.
        const uint prototype_UUID = context.addPatch(make_vec3(0, 0, 0), leaf_size, make_SphericalCoord(0, 0), leaf_texture);
        const float leaf_area = context.getPrimitiveArea(prototype_UUID);
        context.deletePrimitive(prototype_UUID);
        const uint leaf_count = static_cast<uint>(std::round(leaf_area_index * domain_width * domain_width / leaf_area));

        std::minstd_rand0 generator(17);
        helios::uniform_real_distribution<float> unit(0.f, 1.f);
        for (uint i = 0; i < leaf_count; i++) {
            const vec3 position((unit(generator) - 0.5f) * domain_width, (unit(generator) - 0.5f) * domain_width, 0.5f * leaf_size.x + unit(generator) * canopy_height);
            const SphericalCoord rotation(1.f, std::acos(1.f - unit(generator)), 2.f * PI_F * unit(generator));
            if (use_alpha_masks) {
                context.addPatch(position, leaf_size, rotation, leaf_texture);
            } else {
                context.addPatch(position, leaf_size, rotation, make_RGBcolor(0.2f, 0.45f, 0.15f));
            }
        }
    }

    void buildScene(Context &context, const std::string &scene, float flat_albedo) {
        if (scene == "bean_canopy") {
            buildBeanCanopy(context);
        } else if (scene == "almond_tree") {
            buildAlmondTree(context);
        } else if (scene == "leaf_field") {
            buildLeafField(context, true);
        } else if (scene == "leaf_field_nomask") {
            buildLeafField(context, false);
        } else if (scene == "flat_ground") {
            // sRGB encoding of the linear albedo (0.5 by default, 0.735356983)
            const float encoded = (flat_albedo <= 0.0031308f) ? 12.92f * flat_albedo : 1.055f * std::pow(flat_albedo, 1.f / 2.4f) - 0.055f;
            static_cast<void>(context.addPatch(make_vec3(0, 0, 0), make_vec2(4, 4), make_SphericalCoord(0, 0), make_RGBcolor(encoded, encoded, encoded)));
        } else if (scene == "sky_view") {
            static_cast<void>(context.addPatch(make_vec3(0, 0, -1000), make_vec2(1, 1))); // straight below the camera, out of view
        } else {
            usageError("Unknown scene '" + scene + "'.");
        }
    }

    //! Oblique view that frames the bounding sphere of the plants (call before adding the ground), and a sun at 50 degrees elevation.
    SceneView frameScene(const Context &context, float aspect_ratio) {
        vec2 xbounds, ybounds, zbounds;
        context.getDomainBoundingBox(xbounds, ybounds, zbounds);
        const vec3 box_min(xbounds.x, ybounds.x, zbounds.x);
        const vec3 box_max(xbounds.y, ybounds.y, zbounds.y);
        const vec3 center = 0.5f * (box_min + box_max);
        const float radius = 0.5f * (box_max - box_min).magnitude();

        SceneView view;
        view.camera_lookat = center;
        const float half_fov = 0.5f * deg2rad(view.vertical_fov_degrees);
        // Fit the bounding sphere in the narrower of the vertical and horizontal fields of view.
        const float half_fov_narrow = (aspect_ratio >= 1.f) ? half_fov : std::atan(std::tan(half_fov) * aspect_ratio);
        const float distance = 0.65f * radius / std::sin(half_fov_narrow); // slightly inside the sphere, so the plants fill the frame
        const float elevation = deg2rad(25.f);
        const float azimuth = deg2rad(30.f);
        view.camera_position = center + distance * make_vec3(std::cos(elevation) * std::sin(azimuth), -std::cos(elevation) * std::cos(azimuth), std::sin(elevation));

        const float sun_elevation = deg2rad(50.f);
        const float sun_azimuth = deg2rad(140.f); // clockwise from +y (north)
        view.sun_direction = make_vec3(std::cos(sun_elevation) * std::sin(sun_azimuth), std::cos(sun_elevation) * std::cos(sun_azimuth), std::sin(sun_elevation));
        return view;
    }

    //! View of the sky for the sky_view scene: a camera 1.5 m up, pitched 15 degrees above the horizon toward a sun at 20 degrees elevation
    SceneView skyView() {
        SceneView view;
        const float sun_elevation = deg2rad(20.f);
        const float sun_azimuth = deg2rad(140.f); // clockwise from +y (north)
        view.sun_direction = make_vec3(std::cos(sun_elevation) * std::sin(sun_azimuth), std::cos(sun_elevation) * std::cos(sun_azimuth), std::sin(sun_elevation));
        const float pitch = deg2rad(15.f);
        view.camera_position = make_vec3(0, 0, 1.5f);
        view.camera_lookat = view.camera_position + make_vec3(std::cos(pitch) * std::sin(sun_azimuth), std::cos(pitch) * std::cos(sun_azimuth), std::sin(pitch));
        view.vertical_fov_degrees = 90.f;
        return view;
    }

    //! Orthonormal basis (tangent, bitangent) completing a unit normal.
    void orthonormalBasis(const vec3 &normal, vec3 &tangent, vec3 &bitangent) {
        const vec3 helper = (std::fabs(normal.x) > 0.9f) ? make_vec3(0, 1, 0) : make_vec3(1, 0, 0);
        tangent = cross(helper, normal);
        tangent.normalize();
        bitangent = cross(normal, tangent);
    }

    //! A batch of rays and the results of tracing it.
    struct RayWave {
        std::string name;
        std::vector<vec3> origins;
        std::vector<vec3> directions;
        std::vector<float> distance;
        std::vector<vec3> normal;
        std::vector<uint> UUID;

        void resizeResults() {
            distance.resize(origins.size());
            normal.resize(origins.size());
            UUID.resize(origins.size());
        }
        [[nodiscard]] size_t hitCount() const {
            return static_cast<size_t>(std::count_if(UUID.begin(), UUID.end(), [](uint id) { return id != MISS_UUID; }));
        }
    };

    //! Pinhole camera with a vertical field of view; image row 0 is the top of the image.
    struct PinholeCamera {
        vec3 forward, right, up;
        float half_width = 0, half_height = 0;
        uint width = 0, height = 0;

        PinholeCamera(const SceneView &view, uint image_width, uint image_height) : width(image_width), height(image_height) {
            forward = view.camera_lookat - view.camera_position;
            forward.normalize();
            right = cross(forward, view.camera_up);
            right.normalize();
            up = cross(right, forward);
            half_height = std::tan(0.5f * deg2rad(view.vertical_fov_degrees));
            half_width = half_height * float(width) / float(height);
        }

        //! Unit direction through a point of the image plane, in continuous pixel coordinates ((0,0) is the top-left corner).
        [[nodiscard]] vec3 direction(float column, float row) const {
            const float x = (2.f * column / float(width) - 1.f) * half_width;
            const float y = (1.f - 2.f * row / float(height)) * half_height;
            vec3 ray_direction = forward + x * right + y * up;
            ray_direction.normalize();
            return ray_direction;
        }
    };

    //! Pinhole camera rays, one per pixel, ordered in 8x8 pixel tiles so that a packet of 64 consecutive rays is one tile.
    RayWave cameraRays(const SceneView &view, uint width, uint height) {
        RayWave wave;
        wave.name = "camera";
        wave.origins.reserve(size_t(width) * height);
        wave.directions.reserve(size_t(width) * height);
        const PinholeCamera camera(view, width, height);

        constexpr uint tile = 8;
        for (uint tile_row = 0; tile_row < height; tile_row += tile) {
            for (uint tile_column = 0; tile_column < width; tile_column += tile) {
                for (uint row = tile_row; row < std::min(tile_row + tile, height); row++) {
                    for (uint column = tile_column; column < std::min(tile_column + tile, width); column++) {
                        wave.origins.push_back(view.camera_position);
                        wave.directions.push_back(camera.direction(float(column) + 0.5f, float(row) + 0.5f));
                    }
                }
            }
        }
        wave.resizeResults();
        return wave;
    }

    //! Offset distance used to lift secondary-ray origins off the surface they leave.
    constexpr float SURFACE_OFFSET = 1e-4f;

    //! Shadow rays toward the sun from every hit of a wave (order of the hits is kept, so tile coherence survives).
    RayWave shadowRays(const RayWave &source, const vec3 &sun_direction, const std::string &name) {
        RayWave wave;
        wave.name = name;
        for (size_t i = 0; i < source.UUID.size(); i++) {
            if (source.UUID[i] == MISS_UUID) {
                continue;
            }
            const vec3 hit_point = source.origins[i] + source.distance[i] * source.directions[i];
            // The returned normal faces the incoming ray; leave from the side the sun is on (thin two-sided surfaces).
            const float side = (source.normal[i] * sun_direction >= 0.f) ? 1.f : -1.f;
            wave.origins.push_back(hit_point + side * SURFACE_OFFSET * source.normal[i]);
            wave.directions.push_back(sun_direction);
        }
        wave.resizeResults();
        return wave;
    }

    //! Cosine-distributed diffuse bounce from every hit of a wave, on the side the ray arrived from.
    RayWave bounceRays(const RayWave &source, std::minstd_rand0 &generator, const std::string &name) {
        RayWave wave;
        wave.name = name;
        helios::uniform_real_distribution<float> unit(0.f, 1.f);
        for (size_t i = 0; i < source.UUID.size(); i++) {
            if (source.UUID[i] == MISS_UUID) {
                continue;
            }
            const vec3 hit_point = source.origins[i] + source.distance[i] * source.directions[i];
            const vec3 &normal = source.normal[i];
            vec3 tangent, bitangent;
            orthonormalBasis(normal, tangent, bitangent);
            const float u1 = unit(generator);
            const float u2 = unit(generator);
            const float radius = std::sqrt(u1);
            const float phi = 2.f * PI_F * u2;
            const vec3 direction = radius * std::cos(phi) * tangent + radius * std::sin(phi) * bitangent + std::sqrt(std::max(0.f, 1.f - u1)) * normal;
            wave.origins.push_back(hit_point + SURFACE_OFFSET * normal);
            wave.directions.push_back(direction);
        }
        wave.resizeResults();
        return wave;
    }

    struct WaveTiming {
        double seconds = 0; //!< Median wall time over the repeats
        double nodes_per_ray = 0; //!< BVH nodes visited per ray, as counted by CollisionDetection
    };

    //! Trace a wave with per-ray traversal (packet_size 0) or packet traversal, several times.
    WaveTiming traceWave(CollisionDetection &collision, RayWave &wave, size_t packet_size, uint repeats) {
        std::vector<double> times;
        CollisionDetection::RayTracingStats stats;
        for (uint r = 0; r < repeats; r++) {
            Timer timer;
            timer.tic();
            if (packet_size == 0) {
                collision.castRaysSoA(wave.origins.data(), wave.directions.data(), wave.origins.size(), -1.f, wave.distance.data(), wave.normal.data(), wave.UUID.data(), &stats);
            } else {
                collision.castRaysSoA_packets(wave.origins.data(), wave.directions.data(), wave.origins.size(), packet_size, -1.f, wave.distance.data(), wave.normal.data(), wave.UUID.data(), &stats);
            }
            times.push_back(timer.toc("mute"));
        }
        std::sort(times.begin(), times.end());
        WaveTiming timing;
        timing.seconds = times[times.size() / 2];
        timing.nodes_per_ray = wave.origins.empty() ? 0.0 : double(stats.bvh_nodes_visited) / double(wave.origins.size());
        return timing;
    }

    //! Fraction of each pixel covered by geometry, from samples x samples stratified rays per pixel, written as a grey PNG.
    void writeCoverage(Context &context, const SceneView &view, const BenchmarkOptions &options) {
        CollisionDetection collision(&context);
        collision.disableMessages();
        collision.disableGPUAcceleration();
        collision.disableAutomaticBVHRebuilds();
        collision.buildBVH(context.getAllUUIDs());

        const PinholeCamera camera(view, options.width, options.height);
        const uint samples = options.coverage_samples;
        std::vector<RGBAcolor> pixels(size_t(options.width) * options.height);
        constexpr uint rows_per_block = 16;
        RayWave block;
        for (uint first_row = 0; first_row < options.height; first_row += rows_per_block) {
            const uint last_row = std::min(first_row + rows_per_block, options.height);
            block.origins.clear();
            block.directions.clear();
            for (uint row = first_row; row < last_row; row++) {
                for (uint column = 0; column < options.width; column++) {
                    for (uint sy = 0; sy < samples; sy++) {
                        for (uint sx = 0; sx < samples; sx++) {
                            block.origins.push_back(view.camera_position);
                            block.directions.push_back(camera.direction(float(column) + (float(sx) + 0.5f) / float(samples), float(row) + (float(sy) + 0.5f) / float(samples)));
                        }
                    }
                }
            }
            block.resizeResults();
            collision.castRaysSoA(block.origins.data(), block.directions.data(), block.origins.size(), -1.f, block.distance.data(), block.normal.data(), block.UUID.data());
            size_t ray = 0;
            for (uint row = first_row; row < last_row; row++) {
                for (uint column = 0; column < options.width; column++) {
                    uint hits = 0;
                    for (uint s = 0; s < samples * samples; s++, ray++) {
                        hits += (block.UUID[ray] != MISS_UUID) ? 1u : 0u;
                    }
                    const float coverage = float(hits) / float(samples * samples);
                    pixels[size_t(row) * options.width + column] = make_RGBAcolor(coverage, coverage, coverage, 1.f);
                }
            }
        }
        writePNG(options.coverage_file, options.width, options.height, pixels);
        std::cout << "Wrote coverage image " << options.coverage_file << " (" << samples << "x" << samples << " rays per pixel)" << std::endl;
    }

    //! Set the path tracer's material data for --matte and --leaf-transmission on every material in use
    void applyMaterialOptions(Context &context, const BenchmarkOptions &options) {
        std::set<std::string> materials, textured_materials;
        for (uint UUID: context.getAllUUIDs()) {
            const std::string label = context.getPrimitiveMaterialLabel(UUID);
            materials.insert(label);
            if (!context.getPrimitiveTextureFile(UUID).empty()) {
                textured_materials.insert(label);
            }
        }
        for (const std::string &label: materials) {
            if (options.matte) {
                context.setMaterialData(label, "render_specular", 0.f);
            }
            if (options.leaf_transmission >= 0.f && textured_materials.count(label) > 0) {
                context.setMaterialData(label, "render_transmission", options.leaf_transmission);
            }
            if (options.leaf_roughness >= 0.f && textured_materials.count(label) > 0) {
                context.setMaterialData(label, "render_roughness", options.leaf_roughness);
            }
            if (options.leaf_specular >= 0.f && textured_materials.count(label) > 0) {
                context.setMaterialData(label, "render_specular", options.leaf_specular);
            }
        }
    }

    //! Render the view with Visualizer::renderPathTraced(), timing a 1-sample render (fixed cost) and the full render
    void renderWithVisualizer(Context &context, const SceneView &view, const BenchmarkOptions &options) {
        applyMaterialOptions(context, options);
        Visualizer visualizer(options.width, options.height, 0, false, true);
        visualizer.disableMessages();
        if (!options.smooth_shading) {
            // The scene exported for Cycles carries no vertex normals and Cycles shades it as facets, so the comparison is of facets
            visualizer.disableSmoothShading();
        }
        visualizer.buildContextGeometry(&context);
        visualizer.setCameraPosition(view.camera_position, view.camera_lookat);
        visualizer.setCameraFieldOfView(view.vertical_fov_degrees);
        visualizer.setLightDirection(view.sun_direction);
        if (options.nishita) {
            Visualizer::PathTraceNishitaSky sky;
            sky.sun_disc = options.nishita_sun_disc;
            sky.sun_intensity = options.nishita_sun_intensity;
            sky.strength = options.nishita_strength;
            sky.fade_ground_in_view = options.ground_fade;
            if (options.ground_color_set) {
                sky.ground_color = options.ground_color;
            }
            visualizer.setPathTraceSkyNishita(sky);
        } else {
            visualizer.setPathTraceSkyUniform(RGB::white, options.sky_strength);
            if (options.sun_irradiance > 0.f) {
                visualizer.setPathTraceSun(RGB::white, options.sun_irradiance, options.sun_diameter);
            }
        }
        Visualizer::PathTraceSettings settings;
        settings.pixel_filter = options.blackman_harris ? Visualizer::PathTracePixelFilter::BLACKMAN_HARRIS : Visualizer::PathTracePixelFilter::BOX;
        settings.view_transform = options.standard_view ? Visualizer::PathTraceViewTransform::STANDARD : Visualizer::PathTraceViewTransform::AGX;
        settings.denoise = options.denoise;
        settings.device = (options.device == "auto") ? Visualizer::PathTraceDevice::AUTO : (options.device == "vulkan" ? Visualizer::PathTraceDevice::VULKAN : Visualizer::PathTraceDevice::CPU);
        settings.hardware_ray_tracing = !options.software_traversal;
        settings.seed = options.render_seed;
        settings.write_aovs = options.write_aovs;
        settings.max_bounces = options.bounces;
        settings.exposure_stops = options.exposure;
        settings.samples_per_pixel = 1;
        Timer timer;
        timer.tic();
        visualizer.renderPathTraced(options.render_file, settings);
        const double one_sample_seconds = timer.toc("mute");
        settings.samples_per_pixel = options.render_samples;
        timer.tic();
        visualizer.renderPathTraced(options.render_file, settings);
        const double render_seconds = timer.toc("mute");
        std::cout << "HELIOS_RENDER_TIMING {\"scene\": \"" << options.scene << "\", \"samples\": " << options.render_samples << ", \"bounces\": " << options.bounces << ", \"render_seconds_1spp\": " << one_sample_seconds
                  << ", \"render_seconds\": " << render_seconds << ", \"seconds_per_sample\": " << (options.render_samples > 1 ? (render_seconds - one_sample_seconds) / double(options.render_samples - 1) : render_seconds)
                  << ", \"threads\": " << omp_get_max_threads() << ", \"device\": \"" << visualizer.getLastPathTraceDevice() << "\"}" << std::endl;
    }

    void writeSceneJSON(const std::string &path, const std::string &scene, const SceneView &view, uint width, uint height, size_t primitive_count, bool sun_disc) {
        std::ofstream file(path);
        if (!file.is_open()) {
            helios_runtime_error("ERROR (pathtracer_vs_cycles): Could not open " + path + " for writing.");
        }
        // Blender's Nishita sky places the sun at (cos(e) sin(r), cos(e) cos(r), sin(e)) for elevation e and rotation r: the rotation is
        // a compass azimuth, clockwise from +y. (The Cycles kernel computes geographical_to_direction(e, r' + pi/2) with r' = 2 pi - r, as
        // the node stores it; using r directly in that formula puts the sun at the mirror azimuth.) Invert that for the given direction.
        const float sun_elevation = std::asin(view.sun_direction.z);
        const float sun_rotation = std::atan2(view.sun_direction.x, view.sun_direction.y);
        file << std::setprecision(9);
        file << "{\n";
        file << "  \"scene\": \"" << scene << "\",\n";
        file << "  \"primitive_count\": " << primitive_count << ",\n";
        file << "  \"obj_file\": \"scene.obj\",\n";
        file << "  \"resolution\": [" << width << ", " << height << "],\n";
        file << "  \"camera\": {\n";
        file << "    \"position\": [" << view.camera_position.x << ", " << view.camera_position.y << ", " << view.camera_position.z << "],\n";
        file << "    \"lookat\": [" << view.camera_lookat.x << ", " << view.camera_lookat.y << ", " << view.camera_lookat.z << "],\n";
        file << "    \"up\": [" << view.camera_up.x << ", " << view.camera_up.y << ", " << view.camera_up.z << "],\n";
        file << "    \"vertical_fov_degrees\": " << view.vertical_fov_degrees << "\n";
        file << "  },\n";
        file << "  \"sun\": {\n";
        file << "    \"direction\": [" << view.sun_direction.x << ", " << view.sun_direction.y << ", " << view.sun_direction.z << "],\n";
        file << "    \"blender_sun_elevation_radians\": " << sun_elevation << ",\n";
        file << "    \"blender_sun_rotation_radians\": " << sun_rotation << ",\n";
        file << "    \"sun_disc\": " << (sun_disc ? "true" : "false") << "\n";
        file << "  }\n";
        file << "}\n";
    }

    void runThroughput(Context &context, const SceneView &view, const BenchmarkOptions &options) {
        const std::vector<uint> all_UUIDs = context.getAllUUIDs();

        CollisionDetection collision(&context);
        collision.disableMessages();
        collision.disableGPUAcceleration();
        collision.disableAutomaticBVHRebuilds();

        Timer timer;
        timer.tic();
        collision.buildBVH(all_UUIDs);
        const double bvh_build_seconds = timer.toc("mute");

        // The first trace also builds the SoA node layout and the primitive cache; time it separately from tracing.
        timer.tic();
        {
            vec3 origin = view.camera_position;
            vec3 direction = view.camera_lookat - view.camera_position;
            float distance;
            vec3 normal;
            uint UUID;
            collision.castRaysSoA(&origin, &direction, 1, -1.f, &distance, &normal, &UUID);
        }
        const double layout_seconds = timer.toc("mute");

        std::cout << "Scene " << options.scene << ": " << all_UUIDs.size() << " primitives, BVH build " << bvh_build_seconds << " s, SoA layout + primitive cache " << layout_seconds << " s, " << omp_get_max_threads() << " threads" << std::endl;

        struct Row {
            std::string wave;
            std::string method;
            size_t rays;
            double hit_fraction;
            double seconds;
            double nodes_per_ray;
        };
        std::vector<Row> rows;
        auto record = [&](RayWave &wave, size_t packet_size) {
            const WaveTiming timing = traceWave(collision, wave, packet_size, options.repeats);
            const double seconds = timing.seconds;
            const std::string method = (packet_size == 0) ? "per-ray" : "packet" + std::to_string(packet_size);
            const double hit_fraction = wave.origins.empty() ? 0.0 : double(wave.hitCount()) / double(wave.origins.size());
            rows.push_back({wave.name, method, wave.origins.size(), hit_fraction, seconds, timing.nodes_per_ray});
            std::cout << "  " << std::left << std::setw(10) << wave.name << std::setw(10) << method << std::right << std::setw(10) << wave.origins.size() << " rays  hit " << std::fixed << std::setprecision(3) << hit_fraction << "  " << std::setw(8)
                      << seconds << " s  " << std::setw(8) << std::setprecision(2) << (double(wave.origins.size()) / seconds * 1e-6) << " Mrays/s  " << std::setprecision(1) << timing.nodes_per_ray << " nodes/ray" << std::defaultfloat << std::endl;
        };

        // One sample per pixel of a path tracer with next-event estimation and options.bounces diffuse bounces (every
        // path continues until it escapes; no Russian roulette). Packet variants are timed for the coherent waves and
        // the first bounce; the per-ray result is traced last so the following wave is built from it.
        RayWave camera = cameraRays(view, options.width, options.height);
        record(camera, 64);
        record(camera, 16);
        record(camera, 0);

        RayWave shadow0 = shadowRays(camera, view.sun_direction, "shadow0");
        record(shadow0, 64);
        record(shadow0, 0);

        std::minstd_rand0 generator(5);
        RayWave previous = std::move(camera);
        for (uint bounce = 1; bounce <= options.bounces; bounce++) {
            RayWave bounce_wave = bounceRays(previous, generator, "bounce" + std::to_string(bounce));
            if (bounce == 1) {
                record(bounce_wave, 16);
            }
            record(bounce_wave, 0);
            RayWave shadow_wave = shadowRays(bounce_wave, view.sun_direction, "shadow" + std::to_string(bounce));
            record(shadow_wave, 0);
            previous = std::move(bounce_wave);
        }

        // Fastest method per wave gives the tracing time of one sample per pixel.
        std::map<std::string, double> fastest_seconds;
        size_t rays_per_sample = 0;
        for (const Row &row: rows) {
            auto it = fastest_seconds.find(row.wave);
            if (it == fastest_seconds.end()) {
                fastest_seconds[row.wave] = row.seconds;
                rays_per_sample += row.rays;
            } else {
                it->second = std::min(it->second, row.seconds);
            }
        }
        double seconds_per_sample = 0;
        for (const auto &entry: fastest_seconds) {
            seconds_per_sample += entry.second;
        }
        std::cout << "  Tracing one sample per pixel at " << options.width << "x" << options.height << ": " << rays_per_sample << " rays, " << seconds_per_sample << " s (" << (double(rays_per_sample) / seconds_per_sample * 1e-6)
                  << " Mrays/s overall); 128 spp would take " << 128.0 * seconds_per_sample << " s of tracing alone" << std::endl;

        const bool write_header = !std::filesystem::exists(options.results_file);
        std::ofstream results(options.results_file, std::ios::app);
        if (!results.is_open()) {
            helios_runtime_error("ERROR (pathtracer_vs_cycles): Could not open results file " + options.results_file + " for writing.");
        }
        if (write_header) {
            results << "scene,primitives,threads,width,height,wave,method,rays,hit_fraction,seconds,mrays_per_second,nodes_per_ray,bvh_build_seconds,layout_seconds\n";
        }
        for (const Row &row: rows) {
            results << options.scene << "," << all_UUIDs.size() << "," << omp_get_max_threads() << "," << options.width << "," << options.height << "," << row.wave << "," << row.method << "," << row.rays << "," << row.hit_fraction << ","
                    << row.seconds << "," << (double(row.rays) / row.seconds * 1e-6) << "," << row.nodes_per_ray << "," << bvh_build_seconds << "," << layout_seconds << "\n";
        }
    }

} // namespace

int main(int argc, char **argv) {
    const BenchmarkOptions options = parseArguments(argc, argv);

    Context context;
    context.seedRandomGenerator(42);

    Timer timer;
    timer.tic();
    buildScene(context, options.scene, options.flat_albedo);
    std::cout << "Built scene " << options.scene << " (" << context.getPrimitiveCount() << " primitives) in " << timer.toc("mute") << " s" << std::endl;

    SceneView view = (options.scene == "sky_view") ? skyView() : frameScene(context, float(options.width) / float(options.height));
    if (options.sun_elevation_degrees >= -90.f) {
        // Same azimuth, new elevation
        const float horizontal = std::sqrt(view.sun_direction.x * view.sun_direction.x + view.sun_direction.y * view.sun_direction.y);
        const float elevation = deg2rad(options.sun_elevation_degrees);
        view.sun_direction = make_vec3(std::cos(elevation) * view.sun_direction.x / horizontal, std::cos(elevation) * view.sun_direction.y / horizontal, std::sin(elevation));
    }
    if (options.add_ground && options.scene != "flat_ground" && options.scene != "sky_view") {
        addGround(context);
    }

    // The path tracer will read per-material render parameters, so report how primitives map onto materials.
    {
        std::map<std::string, size_t> primitives_per_material;
        for (uint UUID: context.getAllUUIDs()) {
            primitives_per_material[context.getPrimitiveMaterialLabel(UUID)]++;
        }
        const size_t unlabelled = primitives_per_material.count("") ? primitives_per_material.at("") : 0;
        std::cout << "Materials: " << primitives_per_material.size() << " distinct labels over " << context.getPrimitiveCount() << " primitives, " << unlabelled << " primitives without a label" << std::endl;
    }

    if (!options.export_directory.empty()) {
        std::filesystem::create_directories(options.export_directory);
        const std::string obj_path = (std::filesystem::path(options.export_directory) / "scene.obj").string();
        context.writeOBJ(obj_path, false, true);
        writeSceneJSON((std::filesystem::path(options.export_directory) / "scene.json").string(), options.scene, view, options.width, options.height, context.getPrimitiveCount(), options.nishita_sun_disc);
        std::cout << "Exported " << options.scene << " to " << options.export_directory << std::endl;
    }

    if (!options.coverage_file.empty()) {
        writeCoverage(context, view, options);
    }

    if (!options.render_file.empty()) {
        renderWithVisualizer(context, view, options);
    }

    if (options.throughput) {
        runThroughput(context, view, options);
    }

    return EXIT_SUCCESS;
}
