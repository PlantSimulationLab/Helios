# Render a scene exported by pathtracer_vs_cycles (--export) with Blender Cycles, for comparison with the Visualizer path
# tracer. Run with Blender's own Python:
#
#   blender -b --factory-startup --python blender_render.py -- <scene_dir> <output_dir> [options]
#
# Options:
#   --device CPU|METAL|OPTIX|CUDA
#                           Cycles device (default CPU). A GPU backend uses every GPU Blender lists for it and no CPU.
#   --samples N             Samples per pixel (default 128). Adaptive sampling is off, so every pixel gets N samples.
#   --denoise               Enable the OpenImageDenoise denoiser (off by default, so timings measure sampling).
#   --resolution-percent P  Render at P percent of the exported resolution (default 100).
#   --label TEXT            Suffix for the output file names (default "<device>_<samples>spp").
#   --skip-overhead-run     Do not render the 1-sample run that measures the fixed cost (scene sync + BVH build).
#   --coverage-check PNG    Instead of a beauty render, render the film alpha (geometry coverage per pixel, box filter
#                           1 px, transparent film) and compare it with a coverage image written by
#                           pathtracer_vs_cycles --coverage. Confirms that camera, export and alpha threshold agree.
#   --world-strength L      Light the scene with a uniform white world of radiance L instead of the Nishita sky.
#   --nishita-strength S    Strength of the Nishita sky (default 1), which scales the sky and its sun together.
#   --sun-irradiance E      Add a sun lamp of strength (irradiance) E W/m^2 in the scene's sun direction (with --world-strength).
#   --sun-diameter D        Angular diameter of that sun lamp in degrees (default 0.545).
#   --bounces N             Bounce limits N (total, diffuse, and glossy and transmission unless all materials are Diffuse BSDFs) instead of the defaults below.
#   --transparent-bounces N Limit on alpha pass-throughs per path instead of the default below.
#   --match-helios-pathtracer  Settings of a like-for-like comparison with the Visualizer path tracer: Diffuse BSDF
#                           materials (for a Helios render with --matte), a 1-pixel box filter, and no sample clamping or
#                           light-sampling threshold.
#   --principled            With --match-helios-pathtracer, keep the Principled BSDF (roughness 0.5, IOR 1.5, specular IOR
#                           level 0.5, single-scattering GGX: the defaults of the Helios path tracer's material data)
#                           instead of the Diffuse BSDF.
#   --exposure EV           View exposure in stops (default -4: the Nishita sky is in physical-scale units, so a sunlit
#                           surface is far above 1 and an unadjusted render is blown out).
#
# Outputs in <output_dir>: <scene>_<label>.png (AgX view transform), <scene>_<label>.exr (scene-linear RGBA) and
# <scene>_<label>_timing.json.
#
# Scene conventions reproduced from Helios:
#   - Coordinates are imported unchanged (Helios is z-up; the OBJ importer is told forward=+y, up=+z).
#   - Texture alpha is a binary mask with the threshold Helios' CollisionDetection uses: a texel is opaque when its 8-bit
#     alpha is >= 250, looked up at the nearest texel. Colour uses linear interpolation.
#   - Solid colours (Kd) are sRGB-encoded in Helios and are converted to linear; textures load as sRGB images.
#   - Materials are Principled BSDF with roughness 0.5, IOR 1.5 and specular IOR level 0.5 (F0 = 0.04), the planned
#     path-tracer defaults. Optional leaf translucency mixes in a Translucent BSDF (Principled "Transmission" is
#     refraction, not thin diffuse transmission).
#   - Sun direction comes from scene.json, already converted to the Nishita elevation/rotation convention (the rotation is a
#     compass azimuth, clockwise from +y), and so does whether the Nishita sky draws its sun disc.

import argparse
import json
import math
import os
import sys
import time

import bpy
from mathutils import Vector

# Bounce limits shared with the Helios path tracer configuration for comparisons. Cycles counts every alpha pass-through
# as a transparent bounce; dense foliage needs far more than the default 8 or overlapping leaves render black.
BOUNCES = {
    "max_bounces": 8,
    "diffuse_bounces": 4,
    "glossy_bounces": 4,
    "transmission_bounces": 8,
    "transparent_max_bounces": 64,
    "volume_bounces": 0,
}

ALPHA_OPAQUE_THRESHOLD = 249.5 / 255.0  # 8-bit alpha >= 250 is opaque, as in helios::readPNGAlpha()
SUN_ANGULAR_DIAMETER_DEGREES = 0.545
GPU_BACKENDS = ("METAL", "OPTIX", "CUDA")  # Cycles compute device types that --device accepts besides CPU


def parse_arguments():
    if "--" not in sys.argv:
        raise SystemExit("ERROR (blender_render.py): pass script arguments after '--'.")
    parser = argparse.ArgumentParser(prog="blender_render.py")
    parser.add_argument("scene_dir")
    parser.add_argument("output_dir")
    parser.add_argument("--device", choices=["CPU"] + list(GPU_BACKENDS), default="CPU")
    parser.add_argument("--samples", type=int, default=128)
    parser.add_argument("--denoise", action="store_true")
    parser.add_argument("--resolution-percent", type=int, default=100)
    parser.add_argument("--label", default="")
    parser.add_argument("--skip-overhead-run", action="store_true")
    parser.add_argument("--exposure", type=float, default=-4.0)
    parser.add_argument("--coverage-check", default="")
    parser.add_argument("--world-strength", type=float, default=None)
    parser.add_argument("--nishita-strength", type=float, default=1.0)
    parser.add_argument("--sun-irradiance", type=float, default=0.0)
    parser.add_argument("--sun-diameter", type=float, default=SUN_ANGULAR_DIAMETER_DEGREES)
    parser.add_argument("--bounces", type=int, default=None)
    parser.add_argument("--transparent-bounces", type=int, default=None)
    parser.add_argument("--match-helios-pathtracer", action="store_true")
    parser.add_argument("--principled", action="store_true")
    parser.add_argument("--alpha-threshold", type=float, default=ALPHA_OPAQUE_THRESHOLD,
                        help="Texture alpha above which a texel is opaque (default: the Helios CollisionDetection mask threshold)")
    parser.add_argument("--leaf-translucency", type=float, default=0.0,
                        help="Translucent BSDF mix factor for textured (leaf) materials, 0 to 1")
    arguments = parser.parse_args(sys.argv[sys.argv.index("--") + 1:])
    if arguments.samples < 1:
        raise SystemExit("ERROR (blender_render.py): --samples must be at least 1.")
    if not 1 <= arguments.resolution_percent <= 100:
        raise SystemExit("ERROR (blender_render.py): --resolution-percent must be in 1..100.")
    if not 0.0 <= arguments.leaf_translucency <= 1.0:
        raise SystemExit("ERROR (blender_render.py): --leaf-translucency must be in 0..1.")
    return arguments


def parse_mtl(mtl_path):
    """Return {material name: {"Kd": (r,g,b), "map_Kd": file or None, "map_d": file or None}}."""
    materials = {}
    current = None
    with open(mtl_path, "r") as mtl_file:
        for raw_line in mtl_file:
            tokens = raw_line.strip().split()
            if not tokens:
                continue
            keyword = tokens[0]
            if keyword == "newmtl":
                current = {"Kd": (0.8, 0.8, 0.8), "map_Kd": None, "map_d": None}
                materials[" ".join(tokens[1:])] = current
            elif current is None:
                continue
            elif keyword == "Kd":
                current["Kd"] = tuple(float(value) for value in tokens[1:4])
            elif keyword in ("map_Kd", "map_d"):
                current[keyword] = " ".join(tokens[1:])
    return materials


def srgb_to_linear(value):
    """IEC 61966-2-1 sRGB decoding of one component in [0, 1]."""
    value = min(max(value, 0.0), 1.0)
    return value / 12.92 if value <= 0.04045 else ((value + 0.055) / 1.055) ** 2.4


def load_image(scene_dir, file_name):
    path = file_name if os.path.isabs(file_name) else os.path.join(scene_dir, file_name)
    if not os.path.exists(path):
        raise SystemExit(f"ERROR (blender_render.py): texture '{path}' referenced by the .mtl file does not exist.")
    image = bpy.data.images.load(path, check_existing=True)
    # Helios uses a texture's RGB as stored (straight alpha). Blender would premultiply it by alpha before filtering, which darkens the
    # colour beside every cut-out edge of a leaf (measured: about half of a 1-2% difference in a bean canopy). The alpha cut-out reads
    # the Alpha output, which this does not change.
    image.alpha_mode = "CHANNEL_PACKED"
    return image


def build_material(material, description, scene_dir, leaf_translucency, alpha_threshold, diffuse_only):
    material.use_nodes = True
    nodes = material.node_tree.nodes
    links = material.node_tree.links
    nodes.clear()

    output = nodes.new("ShaderNodeOutputMaterial")
    if diffuse_only:
        # Lambertian reflection, as the Visualizer path tracer's surfaces (the Principled BSDF adds a specular lobe)
        principled = nodes.new("ShaderNodeBsdfDiffuse")
        principled.inputs["Roughness"].default_value = 0.0
    else:
        principled = nodes.new("ShaderNodeBsdfPrincipled")
        # Single-scattering GGX, as the Helios path tracer's coat (Blender 4.0 defaults to multiple-scattering GGX)
        principled.distribution = "GGX"
        principled.inputs["Roughness"].default_value = 0.5
        principled.inputs["IOR"].default_value = 1.5
        principled.inputs["Specular IOR Level"].default_value = 0.5

    color_socket = None
    if description["map_Kd"]:
        color_image = nodes.new("ShaderNodeTexImage")
        color_image.image = load_image(scene_dir, description["map_Kd"])
        color_image.interpolation = "Linear"
        color_socket = color_image.outputs["Color"]
        links.new(color_socket, principled.inputs["Color" if diffuse_only else "Base Color"])
    else:
        # Helios colours are sRGB-encoded (decision D2); a Blender colour socket holds scene-linear values.
        r, g, b = (srgb_to_linear(component) for component in description["Kd"])
        principled.inputs["Color" if diffuse_only else "Base Color"].default_value = (r, g, b, 1.0)

    surface = principled.outputs["BSDF"]
    if leaf_translucency > 0.0 and description["map_Kd"]:
        translucent = nodes.new("ShaderNodeBsdfTranslucent")
        links.new(color_socket, translucent.inputs["Color"])
        mix = nodes.new("ShaderNodeMixShader")
        mix.inputs["Fac"].default_value = leaf_translucency
        links.new(principled.outputs["BSDF"], mix.inputs[1])
        links.new(translucent.outputs["BSDF"], mix.inputs[2])
        surface = mix.outputs["Shader"]

    if description["map_d"]:
        # Binary alpha at the nearest texel, matching the Helios transparency mask.
        alpha_image = nodes.new("ShaderNodeTexImage")
        alpha_image.image = load_image(scene_dir, description["map_d"])
        alpha_image.interpolation = "Closest"
        threshold = nodes.new("ShaderNodeMath")
        threshold.operation = "GREATER_THAN"
        threshold.inputs[1].default_value = alpha_threshold
        links.new(alpha_image.outputs["Alpha"], threshold.inputs[0])
        transparent = nodes.new("ShaderNodeBsdfTransparent")
        cutout = nodes.new("ShaderNodeMixShader")
        links.new(threshold.outputs["Value"], cutout.inputs["Fac"])
        links.new(transparent.outputs["BSDF"], cutout.inputs[1])
        links.new(surface, cutout.inputs[2])
        surface = cutout.outputs["Shader"]

    links.new(surface, output.inputs["Surface"])


def import_scene(scene_dir, scene_description, leaf_translucency, alpha_threshold, diffuse_only=False):
    obj_path = os.path.join(scene_dir, scene_description["obj_file"])
    mtl_path = os.path.splitext(obj_path)[0] + ".mtl"
    if not os.path.exists(obj_path) or not os.path.exists(mtl_path):
        raise SystemExit(f"ERROR (blender_render.py): expected {obj_path} and {mtl_path}.")
    bpy.ops.wm.obj_import(filepath=obj_path, forward_axis="Y", up_axis="Z")
    descriptions = parse_mtl(mtl_path)
    rebuilt = 0
    for material in bpy.data.materials:
        if material.name in descriptions:
            build_material(material, descriptions[material.name], scene_dir, leaf_translucency, alpha_threshold, diffuse_only)
            rebuilt += 1
    if rebuilt != len(descriptions):
        raise SystemExit(f"ERROR (blender_render.py): rebuilt {rebuilt} of {len(descriptions)} .mtl materials; the OBJ importer renamed some.")


def setup_camera(scene, scene_description):
    camera_description = scene_description["camera"]
    camera_data = bpy.data.cameras.new("HeliosCamera")
    camera_data.sensor_fit = "VERTICAL"
    camera_data.angle_y = math.radians(camera_description["vertical_fov_degrees"])
    camera_data.clip_start = 0.01
    camera_data.clip_end = 1.0e4
    camera = bpy.data.objects.new("HeliosCamera", camera_data)
    scene.collection.objects.link(camera)
    position = Vector(camera_description["position"])
    lookat = Vector(camera_description["lookat"])
    up = Vector(camera_description["up"])
    if abs(up.normalized().z - 1.0) > 1e-6:
        raise SystemExit("ERROR (blender_render.py): only a +z camera up vector is supported.")
    camera.location = position
    camera.rotation_euler = (lookat - position).to_track_quat("-Z", "Y").to_euler()
    scene.camera = camera
    width, height = scene_description["resolution"]
    scene.render.resolution_x = width
    scene.render.resolution_y = height


def setup_uniform_lighting(scene, scene_description, world_strength, sun_irradiance, sun_diameter_degrees):
    """A uniform white world of radiance world_strength and, if sun_irradiance > 0, a sun lamp of that strength in the scene's sun direction."""
    world = bpy.data.worlds.new("HeliosUniform")
    world.use_nodes = True
    background = world.node_tree.nodes["Background"]
    background.inputs["Color"].default_value = (1.0, 1.0, 1.0, 1.0)
    background.inputs["Strength"].default_value = world_strength
    scene.world = world
    if sun_irradiance > 0.0:
        sun_data = bpy.data.lights.new("HeliosSun", type="SUN")
        sun_data.energy = sun_irradiance  # a sun lamp's strength is the irradiance it gives a surface facing it, in W/m^2
        sun_data.angle = math.radians(sun_diameter_degrees)
        sun_data.color = (1.0, 1.0, 1.0)
        sun = bpy.data.objects.new("HeliosSun", sun_data)
        scene.collection.objects.link(sun)
        # A sun lamp shines along its local -z axis, so point -z away from the sun
        toward_sun = Vector(scene_description["sun"]["direction"]).normalized()
        sun.rotation_euler = (-toward_sun).to_track_quat("-Z", "Y").to_euler()


def setup_world(scene, scene_description, strength):
    world = bpy.data.worlds.new("HeliosNishita")
    world.use_nodes = True
    nodes = world.node_tree.nodes
    links = world.node_tree.links
    nodes.clear()
    sky = nodes.new("ShaderNodeTexSky")
    sky.sky_type = "NISHITA"
    sky.sun_disc = scene_description["sun"].get("sun_disc", True)
    sky.sun_size = math.radians(SUN_ANGULAR_DIAMETER_DEGREES)
    sky.sun_intensity = 1.0
    sky.sun_elevation = scene_description["sun"]["blender_sun_elevation_radians"]
    sky.sun_rotation = scene_description["sun"]["blender_sun_rotation_radians"]
    sky.altitude = 0.0
    sky.air_density = 1.0
    sky.dust_density = 1.0
    sky.ozone_density = 1.0
    background = nodes.new("ShaderNodeBackground")
    background.inputs["Strength"].default_value = strength
    output = nodes.new("ShaderNodeOutputWorld")
    links.new(sky.outputs["Color"], background.inputs["Color"])
    links.new(background.outputs["Background"], output.inputs["Surface"])
    scene.world = world


def setup_cycles(scene, arguments):
    scene.render.engine = "CYCLES"
    cycles = scene.cycles
    if arguments.device in GPU_BACKENDS:
        preferences = bpy.context.preferences.addons["cycles"].preferences
        preferences.compute_device_type = arguments.device
        preferences.get_devices()
        gpu_count = 0
        for device in preferences.devices:
            device.use = device.type == arguments.device
            gpu_count += int(device.use)
        if gpu_count == 0:
            raise SystemExit(f"ERROR (blender_render.py): --device {arguments.device} requested but Blender found no {arguments.device} device.")
        cycles.device = "GPU"
    else:
        cycles.device = "CPU"
    scene.render.threads_mode = "AUTO"
    cycles.samples = arguments.samples
    cycles.use_adaptive_sampling = False
    cycles.use_denoising = arguments.denoise
    cycles.pixel_filter_type = "BLACKMAN_HARRIS"
    cycles.filter_width = 1.5
    for name, value in BOUNCES.items():
        setattr(cycles, name, value)
    if arguments.bounces is not None:
        # The Helios path tracer counts every scattering event against one limit. With only Diffuse BSDFs the glossy and
        # transmission limits are irrelevant; with the Principled BSDF's coat or leaf translucency they get the same limit,
        # or Cycles would drop the light after a coat reflection or a transmission.
        uses_other_lobes = (not arguments.match_helios_pathtracer) or arguments.principled or arguments.leaf_translucency > 0.0
        cycles.max_bounces = arguments.bounces
        cycles.diffuse_bounces = arguments.bounces
        cycles.glossy_bounces = arguments.bounces if uses_other_lobes else 0
        cycles.transmission_bounces = arguments.bounces if uses_other_lobes else 0
    if arguments.transparent_bounces is not None:
        cycles.transparent_max_bounces = arguments.transparent_bounces
    if arguments.match_helios_pathtracer:
        cycles.pixel_filter_type = "BOX"
        cycles.filter_width = 1.0
        cycles.sample_clamp_direct = 0.0
        cycles.sample_clamp_indirect = 0.0
        cycles.light_sampling_threshold = 0.0
    cycles.caustics_reflective = False
    cycles.caustics_refractive = False
    cycles.blur_glossy = 0.0
    cycles.seed = 0
    scene.render.resolution_percentage = arguments.resolution_percent
    scene.view_settings.view_transform = "AgX"
    scene.view_settings.look = "None"
    scene.view_settings.exposure = arguments.exposure
    scene.view_settings.gamma = 1.0
    scene.display_settings.display_device = "sRGB"
    scene.render.film_transparent = False


def timed_render(scene, samples):
    scene.cycles.samples = samples
    start = time.perf_counter()
    bpy.ops.render.render(write_still=False)
    return time.perf_counter() - start


def save_outputs(scene, output_dir, base_name):
    render_result = bpy.data.images["Render Result"]
    png_path = os.path.join(output_dir, base_name + ".png")
    scene.render.image_settings.file_format = "PNG"
    scene.render.image_settings.color_mode = "RGB"
    scene.render.image_settings.color_depth = "8"
    render_result.save_render(filepath=png_path, scene=scene)
    exr_path = os.path.join(output_dir, base_name + ".exr")
    scene.render.image_settings.file_format = "OPEN_EXR"
    scene.render.image_settings.color_mode = "RGBA"
    scene.render.image_settings.color_depth = "32"
    scene.render.image_settings.exr_codec = "ZIP"
    render_result.save_render(filepath=exr_path, scene=scene)
    return png_path, exr_path


def coverage_check(scene, arguments, scene_description):
    """Compare Cycles' film alpha with the Helios coverage image; print and save the statistics."""
    import numpy

    scene.render.film_transparent = True
    scene.cycles.pixel_filter_type = "BOX"
    scene.cycles.filter_width = 1.0
    timed_render(scene, arguments.samples)
    base_name = f"{scene_description['scene']}_coverage"
    _, exr_path = save_outputs(scene, arguments.output_dir, base_name)

    cycles_image = bpy.data.images.load(exr_path)
    helios_image = bpy.data.images.load(os.path.abspath(arguments.coverage_check))
    helios_image.colorspace_settings.name = "Non-Color"
    if tuple(cycles_image.size) != tuple(helios_image.size):
        raise SystemExit(f"ERROR (blender_render.py): Cycles image is {tuple(cycles_image.size)} but the Helios coverage image is "
                         f"{tuple(helios_image.size)}; render both at the same resolution.")
    width, height = cycles_image.size
    cycles_alpha = numpy.array(cycles_image.pixels[:], dtype=numpy.float64).reshape(height, width, 4)[:, :, 3]
    helios_coverage = numpy.array(helios_image.pixels[:], dtype=numpy.float64).reshape(height, width, 4)[:, :, 0]
    difference = cycles_alpha - helios_coverage

    def centroid(weights):
        rows, columns = numpy.indices(weights.shape)
        total = weights.sum()
        return (float((columns * weights).sum() / total), float((rows * weights).sum() / total))

    statistics = {
        "scene": scene_description["scene"],
        "resolution": [width, height],
        "cycles_samples": arguments.samples,
        "mean_coverage_cycles": float(cycles_alpha.mean()),
        "mean_coverage_helios": float(helios_coverage.mean()),
        "mean_absolute_difference": float(numpy.abs(difference).mean()),
        "fraction_pixels_differing_by_more_than_0.5": float((numpy.abs(difference) > 0.5).mean()),
        "coverage_centroid_cycles_xy": centroid(cycles_alpha),
        "coverage_centroid_helios_xy": centroid(helios_coverage),
    }
    with open(os.path.join(arguments.output_dir, base_name + "_check.json"), "w") as check_file:
        json.dump(statistics, check_file, indent=2)
    print("COVERAGE_CHECK " + json.dumps(statistics))


def main():
    arguments = parse_arguments()
    with open(os.path.join(arguments.scene_dir, "scene.json"), "r") as json_file:
        scene_description = json.load(json_file)
    os.makedirs(arguments.output_dir, exist_ok=True)

    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene = bpy.context.scene
    import_scene(arguments.scene_dir, scene_description, arguments.leaf_translucency, arguments.alpha_threshold, arguments.match_helios_pathtracer and not arguments.principled)
    setup_camera(scene, scene_description)
    if arguments.world_strength is not None:
        setup_uniform_lighting(scene, scene_description, arguments.world_strength, arguments.sun_irradiance, arguments.sun_diameter)
    else:
        setup_world(scene, scene_description, arguments.nishita_strength)
    setup_cycles(scene, arguments)

    if arguments.coverage_check:
        coverage_check(scene, arguments, scene_description)
        return

    timing = {
        "scene": scene_description["scene"],
        "primitive_count": scene_description["primitive_count"],
        "blender_version": bpy.app.version_string,
        "device": arguments.device,
        "samples": arguments.samples,
        "denoise": arguments.denoise,
        "resolution": [scene.render.resolution_x * arguments.resolution_percent // 100,
                       scene.render.resolution_y * arguments.resolution_percent // 100],
        "bounces": BOUNCES,
        "leaf_translucency": arguments.leaf_translucency,
        "exposure": arguments.exposure,
    }

    if arguments.device in GPU_BACKENDS:
        # The first GPU render compiles or loads kernels (minutes for Metal, cached afterwards); keep that out of the measurements.
        saved_percent = scene.render.resolution_percentage
        scene.render.resolution_percentage = 5
        timing["gpu_warmup_seconds"] = timed_render(scene, 1)
        scene.render.resolution_percentage = saved_percent

    if not arguments.skip_overhead_run:
        # Fixed cost per render (scene sync, BVH build, image setup) without persistent data, from a 1-sample render.
        timing["overhead_render_seconds_1spp"] = timed_render(scene, 1)

    timing["render_seconds"] = timed_render(scene, arguments.samples)
    if "overhead_render_seconds_1spp" in timing and arguments.samples > 1:
        timing["seconds_per_sample"] = (timing["render_seconds"] - timing["overhead_render_seconds_1spp"]) / (arguments.samples - 1)

    label = arguments.label or f"{arguments.device}_{arguments.samples}spp"
    base_name = f"{scene_description['scene']}_{label}"
    png_path, exr_path = save_outputs(scene, arguments.output_dir, base_name)
    timing["png"] = os.path.basename(png_path)
    timing["exr"] = os.path.basename(exr_path)
    with open(os.path.join(arguments.output_dir, base_name + "_timing.json"), "w") as timing_file:
        json.dump(timing, timing_file, indent=2)
    print("BLENDER_RENDER_TIMING " + json.dumps(timing))


main()
