# Path tracer vs. Blender Cycles

Reference scenes and harness for the planned path-traced render mode of the Visualizer plug-in. The harness does two
things with identical scenes, camera and sun:

1. **Ray throughput** (`main.cpp --throughput`): traces with `CollisionDetection` the waves of rays that a path
   tracer with next-event estimation issues for one sample per pixel. The waves are camera rays, a sun shadow ray from
   each hit, `--bounces` (default 4, the Cycles diffuse limit used here) cosine-distributed diffuse bounces and their
   shadow rays, with no Russian roulette. GPU acceleration is disabled, so this is
   the CPU tracing cost alone, with no shading.
2. **Cycles reference** (`main.cpp --export` + `blender_render.py`): writes the scene as OBJ/MTL with its textures
   plus `scene.json` (camera, resolution, sun), and renders it with Blender Cycles on the CPU or the Metal GPU.

## Scenes

| Scene | Content | What it stresses |
|---|---|---|
| `bean_canopy` | 8 x 8 PlantArchitecture bean plants, 45 days, 0.3 m spacing (~680k primitives) | Many small alpha-masked leaves |
| `almond_tree` | One PlantArchitecture almond, 913 days (~89k primitives) | Open tree crown, mostly sky and ground rays |
| `leaf_field` | Randomly oriented alpha-masked leaf patches, LAI 3, 6 x 6 x 1 m (~70k primitives) | Dense canopy, many alpha rejections |
| `leaf_field_nomask` | Same patches without a texture (throughput only) | Separates the alpha-test cost from traversal |

Each scene gets a ground tile three times the plants' horizontal extent and an oblique camera (25 degrees elevation,
35 degree vertical field of view) framing the plants. The sun is at 50 degrees elevation.

## Running

```bash
cd benchmarks/pathtracer_vs_cycles
./run_comparison.sh                                   # all scenes, 128 spp, CPU and METAL
./run_comparison.sh --scenes leaf_field --samples 16 --devices CPU --resolution-percent 25   # quick check
```

The build and results go to `utilities/.scratch/pathtracer_vs_cycles/` (git-ignored) unless `--work-dir` is given.
`--resolution-percent` applies to the Cycles renders only; the throughput benchmark always traces 1920 x 1080.
Run on an otherwise idle machine: the script warns when the load average exceeds the core count, and timings taken
under load are inflated and noisy.

Individual steps:

```bash
./pathtracer_vs_cycles bean_canopy --throughput --results ray_throughput.csv     # from the build directory
./pathtracer_vs_cycles bean_canopy --export export_bean_canopy
blender -b --factory-startup --python blender_render.py -- export_bean_canopy out --device METAL --samples 128
```

## Checking that both renderers see the same pixels

`--coverage <png>` writes, for each pixel, the fraction of 8 x 8 stratified camera rays that hit geometry.
`blender_render.py --coverage-check <png>` renders Cycles' film alpha with a 1-pixel box filter and a transparent film,
then reports the mean coverage of both images, their mean absolute difference and their coverage-weighted centroids.
`--no-ground` drops the ground tile, so that leaf silhouettes and alpha cut-outs are checked against an empty
background rather than hidden in front of the ground:

```bash
./pathtracer_vs_cycles leaf_field --no-ground --export export_lf --coverage coverage_lf.png --width 480 --height 270
blender -b --factory-startup --python blender_render.py -- export_lf out --samples 64 --coverage-check coverage_lf.png
```

`scene.json` records the resolution given at export, so an export made at 480 x 270 for a coverage check also makes
later Cycles renders from that directory 480 x 270. Re-export at full resolution (or use a separate directory) before
timing.

Measured on 2026-11-30 (480 x 270, Cycles 64 spp):

| Scene | Mean coverage Helios / Cycles | Mean abs. difference | Centroid offset |
|---|---|---|---|
| `almond_tree` (with ground) | 0.54113 / 0.54112 | 0.0009 | < 0.003 px |
| `bean_canopy`, no ground | 0.25407 / 0.25407 | 0.0010 | < 0.004 px |
| `leaf_field`, no ground | 0.33672 / 0.33678 | 0.0032 | < 0.009 px |

The mean coverage is the sensitive metric. Rendering Cycles with `--alpha-threshold 0.5` (the threshold the OpenGL
Visualizer discards below) instead of the Helios mask threshold raises the `leaf_field` coverage by 0.38%, more than
20 times the 0.017% difference with matched thresholds. The per-pixel difference is dominated by edge sampling noise.

## Comparing path-traced renders with Cycles

`--render <file.exr>` renders the view with `Visualizer::renderPathTraced()` under a uniform white sky (`--sky-strength`)
and, with `--sun-irradiance`, a sun in the scene's sun direction. `blender_render.py --world-strength ... --sun-irradiance
... --match-helios-pathtracer` renders the same lighting in Cycles with Diffuse BSDF materials, a 1-pixel box filter and
no clamping, and `compare_exr.py` reports region means:

```bash
./pathtracer_vs_cycles leaf_field_nomask --export export_lf --render helios.exr --width 960 --height 540 --samples 64 --bounces 4 --sky-strength 30 --sun-irradiance 800
blender -b --factory-startup --python blender_render.py -- export_lf out --world-strength 30 --sun-irradiance 800 --bounces 4 --match-helios-pathtracer --samples 64 --label match
blender -b --factory-startup --python compare_exr.py -- helios.exr out/leaf_field_nomask_match.exr --grid 4
```

The `flat_ground` scene (a 4 x 4 m patch of albedo 0.5, nothing else) has the exact radiance
0.5 (E cos(theta) / pi + L_sky) and calibrates the lighting conventions of both renderers.

Measured on 2026-12-01 (sky 30, sun 800 W/m^2 at 50 degrees elevation, 4 bounces, 64 spp, 960 x 540 unless noted):

| Scene | Whole image | Worst 4 x 4 cell |
|---|---|---|
| `flat_ground` (480 x 270, sky 1) | ground median 98.036 in both; analytic 98.04 | < 0.06% |
| `leaf_field_nomask` (untextured dense canopy) | 0.002% | 0.08% |
| `bean_canopy` (textured leaves) | +0.07..0.10% | +1.0% blue, from the texture filtering order above |

## Matching the two renderers

`blender_render.py` reproduces the Helios conventions that affect the image:

- Coordinates are imported unchanged (z-up).
- The camera uses a vertical sensor fit with the same vertical field of view.
- Texture alpha is binary at the threshold the Helios `CollisionDetection` transparency mask uses (8-bit alpha of 250
  or more is opaque), looked up at the nearest texel.
- Solid colours (`Kd`) are sRGB-encoded in Helios and are converted to linear; textures load as sRGB images.
- Materials are Principled BSDF with roughness 0.5, IOR 1.5 and specular IOR level 0.5 (F0 = 0.04). Optional leaf
  translucency (`--leaf-translucency`) mixes in a Translucent BSDF, because Principled "Transmission" is refraction,
  not thin diffuse transmission.
- Sky: Nishita, sun disc 0.545 degrees, sun intensity 1, air, dust and ozone density 1, altitude 0. The sun
  elevation and rotation in `scene.json` are converted from the Helios direction using the Cycles convention
  (sun at (-cos e sin r, cos e cos r, sin e)).
- Film: Blackman-Harris filter 1.5 px, AgX view transform, exposure -4 EV by default (the Nishita sky is in
  physical-scale units).
- Bounces: total 8, diffuse 4, glossy 4, transmission 8 and transparent 64. Cycles counts every alpha pass-through
  as a transparent bounce, so the default of 8 turns overlapping leaves black. Caustics are off and adaptive
  sampling is off.
- Texture colour is read as stored (straight alpha): textures are loaded channel-packed, because Blender would otherwise
  premultiply by alpha and darken the colour beside every leaf cut-out.
- One difference remains by design: Cycles filters 8-bit sRGB textures before decoding them, while the Helios path tracer
  decodes texels to linear light and then filters, which is the physically correct order. Helios therefore reads up to
  about 1% brighter in the darkest channel of a detailed texture (measured in the blue channel of a bean canopy).
- Timing: a 1-sample render measures the fixed cost (scene sync and BVH build, with no persistent data). The
  seconds per sample are `(T_N - T_1) / (N - 1)`. A Metal run first renders a tiny warm-up frame so that kernel
  compilation is not timed.
