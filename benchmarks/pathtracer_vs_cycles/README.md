# Path tracer vs. Blender Cycles

Reference scenes and harness for the planned path-traced render mode of the Visualizer plug-in. The harness does two
things with identical scenes, camera and sun:

1. **Ray throughput** (`main.cpp --throughput`): traces with `CollisionDetection` the waves of rays that a path
   tracer with next-event estimation issues for one sample per pixel. The waves are camera rays, a sun shadow ray from
   each hit, `--bounces` (default 4, the Cycles diffuse limit used here) cosine-distributed diffuse bounces and their
   shadow rays, with no Russian roulette. GPU acceleration is disabled, so this is
   the CPU tracing cost alone, with no shading.
2. **Cycles reference** (`main.cpp --export` + `blender_render.py`): writes the scene as OBJ/MTL with its textures
   plus `scene.json` (camera, resolution, sun), and renders it with Blender Cycles on the CPU or a GPU (`blender_render.py --device METAL|OPTIX|CUDA`).

## Scenes

| Scene | Content | What it stresses |
|---|---|---|
| `bean_canopy` | 8 x 8 PlantArchitecture bean plants, 45 days, 0.3 m spacing (~680k primitives) | Many small alpha-masked leaves |
| `almond_tree` | One PlantArchitecture almond, 913 days (~89k primitives) | Open tree crown, mostly sky and ground rays |
| `leaf_field` | Randomly oriented alpha-masked leaf patches, LAI 3, 6 x 6 x 1 m (~70k primitives) | Dense canopy, many alpha rejections |
| `leaf_field_nomask` | Same patches without a texture (throughput only) | Separates the alpha-test cost from traversal |
| `flat_ground` | One 4 x 4 m patch of albedo 0.5, no extra ground (renders only) | Lighting conventions, against an exact value |
| `sky_view` | Nothing in view; camera 1.5 m up, pitched 15 degrees toward a sun at 20 degrees (renders only) | The sky itself |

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
and, with `--sun-irradiance`, a sun in the scene's sun direction. With `--matte` every Helios material is Lambertian
(`render_specular` 0); `blender_render.py --world-strength ... --sun-irradiance ... --match-helios-pathtracer` renders the
same lighting in Cycles with Diffuse BSDF materials, a 1-pixel box filter and no clamping, and `compare_exr.py` reports
region means:

```bash
./pathtracer_vs_cycles leaf_field_nomask --export export_lf --render helios.exr --width 960 --height 540 --samples 64 --bounces 4 --sky-strength 30 --sun-irradiance 800 --matte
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

Rechecked on 2026-12-01 after the materials were added: `leaf_field_nomask` with `--matte` still agrees to 0.0000 over the
whole image and within 0.07% in every cell.

### Materials

Without `--matte`, Helios renders use the path tracer's material defaults (a coat of roughness 0.5 and specular 0.5, the
Principled BSDF's defaults); `blender_render.py --match-helios-pathtracer --principled` keeps the like-for-like settings
with the Principled BSDF (single-scattering GGX). `--leaf-transmission T` sets `render_transmission` on the textured (leaf)
materials, the counterpart of `blender_render.py --leaf-translucency T` (plant leaves carry 0.4 by default, which
`--leaf-transmission 0` removes), `--leaf-roughness R` sets their `render_roughness` (0.4 by default for plant leaves; 0.5
matches the Principled BSDF of `blender_render.py`), `--leaf-specular S` sets their `render_specular`,
and `--flat-albedo A` sets the albedo of the `flat_ground` patch (0 isolates the coat). Without `--match-helios-pathtracer`,
or with `--principled` or `--leaf-translucency`, `blender_render.py --bounces N` gives the glossy and transmission bounces the
same limit N, as the Helios path tracer counts every scattering event against one limit.

Measured on 2026-12-01 (sky 30 and/or sun 800 W/m^2 at 50 degrees, 4 bounces; Helios relative to Cycles):

| Comparison | Result |
|---|---|
| `flat_ground`, albedo 0 (coat only), sky only and sun only | 0.0000 in both: the coats reflect the same light |
| `flat_ground`, albedo 0.5, sky only | +1.25% |
| `flat_ground`, albedo 0.5, sun only | +3.1% |
| `leaf_field_nomask`, sky and sun | +2.0% / +2.2% / +1.2% (R / G / B), cells up to +4.2% |
| `leaf_field` (textured), `--leaf-transmission 0.4` against `--leaf-translucency 0.4` | +4.3% / +4.5% / +4.4%, central cells +10..18% (blue up to +38%) |
| the same with `--leaf-specular 0.3` | +2.6% / +2.7% / +1.6%, cells up to +8.3% |

The coat agrees exactly, so the differences are in the diffuse layer. Under the uniform sky, Cycles weights the diffuse
layer by 0.920 at the view of the patch where its coat reflects 0.067 (Helios: 1 - 0.067 = 0.933), so a white Cycles surface
returns about 1.3% less than it receives. Under the sun, Helios also makes the weighting reciprocal,
(1 - E(mu_o)) (1 - E(mu_i)) / (1 - E_avg) against Cycles' (1 - E(mu_o)), which adds the remaining factor of about 1.017
for a sun at 50 degrees ((1 - E(0.766)) / (1 - E_avg) = 1.0173 from the table, against 1.0168 measured). Blender's
translucency mixes the Principled BSDF with a Translucent BSDF by the factor T, which weakens the leaves' coat to (1 - T) of
its strength; with the Helios coat weakened the same way (`--leaf-specular` 0.5 (1 - T)) the blue excess of the leaf
canopy goes away. The +5..8% left in its densest cells has not been attributed further.

An earlier run of these comparisons had the Cycles glossy and transmission bounces at 0 (the Diffuse-BSDF setting), which
dropped light after a coat reflection or a transmission and doubled the canopy differences; the numbers above are from the
corrected settings.

`compare_exr.py` numbers cells [row, column] from the top left, and `--region X0 Y0 X1 Y1` restricts the comparison to a
pixel rectangle (rows from the top), for example the part of an image covered by the `flat_ground` patch.

### Physical sky

`--nishita` lights the Helios render with `Visualizer::setPathTraceSkyNishita()` (default settings), the counterpart of
`blender_render.py` without `--world-strength`. `--no-sun-disc` leaves the sun disc out of both skies (it is written to
`scene.json`), `--sun-elevation D` moves the sun to D degrees at the same azimuth, `--sun-intensity I` scales the Helios sun disc (0.8 brings its light close to Blender's), and `--ground-color R G B` (sRGB) and
`--no-ground-fade` set the Helios sky's ground and show it to the camera instead of the fade below the horizon:

```bash
./pathtracer_vs_cycles sky_view --export export_sky --render helios_sky.exr --nishita --width 960 --height 540 --samples 64 --bounces 4
blender -b --factory-startup --python blender_render.py -- export_sky out --bounces 4 --match-helios-pathtracer --samples 64 --label nishita
blender -b --factory-startup --python compare_exr.py -- helios_sky.exr out/sky_view_nishita.exr --grid 4 --region 0 0 960 320
```

The two skies are not expected to agree to Monte Carlo noise:

- Spectral data. Helios uses the Wehrli (1985) solar spectrum, Rayleigh coefficients computed for sea-level air (Bucholtz
  1995) and IUP Bremen ozone cross-sections; Blender's tables have no stated source.
- View-ray integration. Blender integrates each view ray in 32 segments and attenuates the light scattered in a segment by
  the optical depth of the whole segment, not of the half in front of its midpoint. On the long, dense paths just above
  the horizon a segment is tens of kilometres of near-ground air, so Blender's horizon comes out too dark, most in blue.
  The Helios integration (64 midpoint steps) moves by less than 1% at 512 steps.
- The sun. Blender darkens the limb of the sun disc without keeping its irradiance (a factor 0.8 overall) and leaves
  ozone out of the sun's path.
- Below the horizon Blender fades the horizon color to black, while Helios blends it into the color of its ground (which
  Blender lacks) before fading it the same way, so only pixels above the
  horizon or on the patch compare.

Measured on 2026-12-01 (960 x 540, 4 bounces; Helios relative to Cycles, R / G / B; the `flat_ground` rows with matte surfaces, which `--matte` and `--match-helios-pathtracer` reproduce). The `sky_view` bands are of the
elevation of each pixel's ray, leaving out pixels within 20 degrees of the sun; the aureole is 2-10 degrees from the sun.

| Comparison | Sun at 50 degrees | Sun at 20 degrees | Sun at 8 degrees |
|---|---|---|---|
| Sky 30-60 degrees above the horizon | | +5% / +4% / +10% | +4% / +4% / +10% |
| Sky 15-30 degrees | | +6% / +6% / +13% | +6% / +6% / +13% |
| Sky 5-15 degrees | | +9% / +11% / +24% | +9% / +12% / +24% |
| Sky 1-5 degrees | | +20% / +30% / +60% | +21% / +31% / +62% |
| Aureole | | +16% / +18% / +26% | +24% / +32% / +50% |
| `flat_ground`, dome light only (`--no-sun-disc`) | +7% / +7% / +12% | | +7% / +7% / +13% |
| `flat_ground`, sun light only (full minus dome) | +26% / +30% / +40% | | +8% / +20% / +56% |

The sky differences depend on the elevation of the view, not of the sun. To attribute them, Helios was rebuilt
temporarily with Blender's Rayleigh and solar tables (the upper sky then agreed to +1..5% but the 1-5 degree band was still
+15% / +21% / +40%), and then also with Blender's 32-segment integration that attenuates by the whole segment: every band
then agreed to within +1..3.5% at both sun elevations. The sun-only red ratio at 50 degrees, 1.26, is the factor 1/0.8 of
Blender's limb darkening; at 8 degrees ozone absorption along the sun's long path (which Blender omits) takes about 14%
from the Helios red and green, and the remaining blue excess comes from the spectral tables.
`Visualizer::PathTraceNishitaSky::sun_intensity` = 0.8 brings the sunlight close to Blender's.

## Render time against Cycles (CPU)

Measured 2026-12-03 on an Apple M1 Max (8 performance + 2 efficiency cores), Blender 4.0.2, 960 x 540, Nishita
sky (`--nishita --sun-intensity 0.8`), Principled materials matched to Helios (`--match-helios-pathtracer --principled
--leaf-translucency 0.4`), no adaptive sampling or denoising in Cycles, no denoising in Helios. Seconds per sample exclude
set-up: for Cycles `(T_32 - T_1) / 31`; for Helios `(T_48 - T_16) / 32` from the second (cached) render of each harness run.
The three renderers were run alternately, twice; the two rounds agree to within 5% (the machine's load average was 20-50,
about 10 of it the renders themselves).

| Scene, bounces | Helios, stage 6 | Helios, stage 7 | Cycles CPU | Helios (stage 7) / Cycles |
|---|---|---|---|---|
| bean_canopy, 1 | 0.43 s | 0.28 s | 0.130 s | 2.1-2.2 |
| bean_canopy, 4 | 0.53 s | 0.33 s | 0.136 s | 2.4 |
| almond_tree, 1 | 0.20 s | 0.12 s | 0.062 s | 2.0 |
| almond_tree, 4 | 0.21 s | 0.13 s | 0.062 s | 2.1-2.2 |

Stage 7 (one box test per BVH node with a cached inverse direction, compact 32-byte nodes and an early-exit shadow query in
`CollisionDetection`; balanced threading in the path tracer) made Helios 1.6 times faster. Cycles' cost barely grows from 1 to 4
bounces (2-4%), and Helios' grows 8-14%, so the remaining gap lies at the first vertices of the paths: per-ray traversal
speed (Embree's wide SIMD BVH against a binary one), probably the second shadow ray Helios casts at every vertex (sun and sky
are both sampled, where Cycles picks one light), and, for about a quarter of Helios' time, shading and synchronisation.
`CollisionDetection::castRaysSoA` alone (`--throughput`) gained 1.4-1.7 times on bean_canopy and 1.6-2.4 times on almond_tree.
Set-up (Context sync, textures, BVH) costs Cycles 0.1-0.25 s per render; Helios pays a few seconds for the first render of a
large scene and about 0.3 s for later renders of the same scene, whose BVH and sky it keeps.

The stage-6 numbers come from a `git archive` export of that commit with its own build of this harness, run in turn with the
current build and Blender, using the options above.

## Render time on NVIDIA GPUs

Measured 2026-12-04 on two nodes of a shared cluster (Linux, driver 580.167, Blender 4.0.2), with the settings of the table above (960 x 540,
Nishita sky, `--sun-intensity 0.8`, 4 bounces; Cycles with `--match-helios-pathtracer --principled --leaf-translucency 0.4`). Helios renders
with `--device vulkan`, and `--software-traversal` to keep a GPU that has ray-tracing hardware tracing in software; the timing line names
the device that rendered. Seconds per sample exclude set-up: for Helios the difference of two sample counts, from the second (cached) render
of each run, `(T_576 - T_144) / 432` on the RTX 6000 Ada and `(T_144 - T_48) / 96` on the V100 (a sample takes about a millisecond on the
RTX 6000 Ada, so a short pair there is dominated by the run-to-run noise of the fixed cost); for Cycles `(T_N - T_1) / (N - 1)` with N = 256
on the RTX 6000 Ada and 32 on the V100. Two rounds, alternating; values are milliseconds per sample.

| | Tesla V100 (no ray-tracing hardware) | | RTX 6000 Ada | |
|---|---|---|---|---|
| | bean_canopy | almond_tree | bean_canopy | almond_tree |
| Helios GPU, hardware ray queries | not offered | not offered | 1.15 | 0.75 |
| Helios GPU, software traversal | 23 | 15 | 4.3-4.4 | 3.5 |
| Cycles OptiX | 17 | 8.5-9.5 | 2.9-3.0 | 1.6-1.7 |
| Cycles CUDA | 16-17 | 7-9 | 5.1-5.2 | 2.3 |
| Helios CPU / Cycles CPU | 1430-1470 / 720 (6 threads) | 700 / 395 | 520 / 215 (8 threads) | 245 / 118 |

With ray queries a sample is about 4 times faster than with software traversal on the RTX 6000 Ada, and takes 0.39 (bean_canopy) and 0.45
(almond_tree) of the time of Cycles OptiX on the same GPU, the two timed alternately in one job; on the V100, where Cycles OptiX also traverses in software (and is no faster than Cycles CUDA), Helios takes 1.4
to 1.7 times as long as Cycles. `sky_view`, with nothing to trace, takes 0.25 ms per sample on the RTX 6000 Ada and 0.5 ms on the V100,
which estimates what a sample costs apart from tracing. The second render of a run also has a fixed cost, about 0.5 s for bean_canopy and
0.15 s for almond_tree on the RTX 6000 Ada (the time of a render less its samples; what it consists of was not measured), which is most
of the time of a render of fewer than a few hundred samples there.

The device adds up the samples of each pixel in slices of 32 and the host reads the sums once per slice. Before that (commit 4f7a0ed2e)
the host read every sample back, 80 bytes per pixel, which cost 3.5 ms per sample on the RTX 6000 Ada: a sample then took 4.9
(bean_canopy) and 4.4 ms (almond_tree) with ray queries and 7.7-8.6 and 7.1 ms in software, and 28-33 and 23-24 ms on the V100. The CPU
rows and the V100's Cycles rows were measured with those earlier builds, when other jobs were using more of the nodes (6 threads of a Xeon
Silver 4114 and 8 threads of an EPYC 9354P).

## The AgX view transform

The Visualizer's AgX view transform is our own approximation of Blender's, fitted to Blender's output rather than taken
from Blender's lookup table, whose licence is unclear. `agx_fit/measure_agx.py` passes 42,401 linear Rec. 709 colors (a grey
ramp over 24 stops and colored samples over the formation range) through Blender's color management with view AgX, look
None and display sRGB, and records the 16-bit display values; it also measures the Standard view, which reproduces the
clipped sRGB encoding to within 1.7e-5 and so confirms the method. `agx_fit/fit_agx.py` (numpy) tabulates the tone curve
from the grey ramp, where both matrices of the model are the identity, fits the input and output 3 x 3 matrices (rows
summing to 1, so grey stays grey) by Levenberg-Marquardt on the displayed values, and writes the constants pasted into
`plugins/visualizer/src/PathTracerFilm.cpp`:

```bash
blender -b --factory-startup --python agx_fit/measure_agx.py -- agx_data
python3 agx_fit/fit_agx.py agx_data
```

Fitted to Blender 4.0.2 on 2026-12-01: grey within 0.0006, colors with an RMS of 0.005 and a 99th percentile of 0.024
(display values on a 0 to 1 scale), worst 0.088 for the most saturated. For comparison, three.js' AgX tone mapping (MIT)
measured the same way gives 0.020 RMS on grey and 0.030 on colors.

Helios renders use the 1-pixel box filter of `--match-helios-pathtracer` unless `--blackman-harris` asks for the
Visualizer's (and Cycles') default filter, and PNG renders use the AgX view unless `--standard-view` is given; EXR renders,
which the comparisons use, hold the radiance itself. The Visualizer's denoiser, on by default in `renderPathTraced()`, is
off in the harness unless `--denoise` is given, so that comparisons with Cycles see the raw estimate.

## Matching the two renderers

`blender_render.py` reproduces the Helios conventions that affect the image:

- Coordinates are imported unchanged (z-up).
- Surfaces are shaded as facets in both: the exported scene carries no vertex normals, so Cycles shades each triangle flat, and
  the Helios renders turn smooth shading off (`Visualizer::disableSmoothShading()`). `--smooth-shading` leaves it on, as the
  Visualizer has it by default, for Helios renders that are not compared with Cycles.
- The camera uses a vertical sensor fit with the same vertical field of view.
- Texture alpha is binary at the threshold the Helios `CollisionDetection` transparency mask uses (8-bit alpha of 250
  or more is opaque), looked up at the nearest texel.
- Solid colours (`Kd`) are sRGB-encoded in Helios and are converted to linear; textures load as sRGB images.
- Materials are Principled BSDF with roughness 0.5, IOR 1.5 and specular IOR level 0.5 (F0 = 0.04), with the
  single-scattering GGX distribution set explicitly (Blender 4.0 defaults to multiple scattering). Optional leaf
  translucency (`--leaf-translucency`) mixes in a Translucent BSDF, because Principled "Transmission" is refraction,
  not thin diffuse transmission.
- Sky: Nishita, sun disc 0.545 degrees, sun intensity 1, air, dust and ozone density 1, altitude 0. The sun
  elevation and rotation in `scene.json` are converted from the Helios direction with Blender's convention: the
  rotation is a compass azimuth, the sun at (cos e sin r, cos e cos r, sin e). (The Cycles kernel computes
  `geographical_to_direction(e, r' + pi/2)` with r' = 2 pi - r as the node stores it; exports made before 2026-12-01 used
  r in place of r' and put the sun at the mirror azimuth, which changed none of the uniform-sky comparisons above.)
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
