## What this project is

A user project built on Helios, a C++ library for 3D plant and environmental simulation. You write
the simulation in `main.cpp` (and other files in `SOURCE_FILES`); the library lives in the Helios
install named above. Do not edit Helios library sources to make a project work. If the API seems
to be missing something or to misbehave, stop and tell the user.

## Setting up a simulation case

1. **Pin down the question first.** Confirm with the user what is simulated, at what scale (leaf,
   plant, canopy), over what period, and which outputs they need. The outputs decide the plugins.
2. **Work from the docs and headers, not memory.** Helios changes between versions and your training
   data is likely out of date. Read the `.dox` file of every plugin you use (units, primitive data
   labels, required call order) and follow its worked example's call sequence. Check every class,
   method, and argument against the headers. Tutorials and samples are compilable starting points.
3. **Enable plugins in two places:** add the name to `PLUGINS` in `CMakeLists.txt`
   (semicolon-separated) and `#include` its header.
4. **Build only through the project's standard `CMakeLists.txt`.** Never compile with `g++`/`clang++`
   directly or write your own CMake file; edit only the variables in its `USER INPUTS` block.
   ```
   cd build
   cmake -DCMAKE_BUILD_TYPE=Release ..   # the default, Debug, runs several times slower
   cmake --build .                       # add --config Release with Visual Studio generators
   ./<executable name>
   ```
5. **Read all build and run output.** Read stdout and stderr in full, every time. Helios prints a
   `WARNING` when an input is suspicious or a result may be wrong, and still runs to completion.
   Do not report success until every warning is resolved or reported to the user.
6. **Start small, then scale.** Run a reduced case first (few plants, coarse resolution, few time
   steps) and sanity-check the outputs physically before the full run.
7. **Look at every image before handing it over.** Open each image the simulation writes (Visualizer
   `printWindow()`, radiation camera images) and inspect it: scene in frame, not black, blank, or
   saturated, plausible sky, lighting, and colors. Fix problems before reporting.

## Choosing how to render images

Helios makes images in three ways. Pick by what the image is for, and ask the user if that is unclear.

- **Visualizer OpenGL view** (`Visualizer::printWindow()`, `plotInteractive()`): fast, for previews
  and interactive viewing. Start here while a scene is still being built and needs many test renders.
- **Visualizer path tracer** (`Visualizer::renderPathTraced()`): high-quality, realistic still
  images when only an RGB image is needed. Primitive colors act as RGB reflectances, not spectra, so
  its pixel values are not radiometric measurements.
- **Radiation camera** (`RadiationModel::addRadiationCamera()`): multispectral or thermal images,
  or images coupled to the simulated physics, such as leaf optics, leaf nitrogen, temperatures from
  the energy balance, or the radiation model's absorbed fluxes. It needs a GPU backend and the most
  set-up (see the radiation camera pitfalls below).

## Conventions

- **Coordinates:** right-handed, z up, +y North, +x East; azimuth clockwise from North.
- **Angles:** core geometry uses **radians** (`SphericalCoord`, `make_SphericalCoord()`,
  `Context::rotatePrimitive()`, `Context::rotateObject()`), and `SphericalCoord` uses *elevation*,
  not zenith. Plugin setters often take **degrees**. Check each parameter name and docstring.
- **Units:** SI unless the docs say otherwise. Check, do not assume.
- **Plugins communicate through named primitive data.** A misspelled label or wrong data type fails
  at run time. Each plugin doc tabulates its input and output labels.

## Pitfalls

- **Errors are fatal on purpose.** Read the `helios_runtime_error` message and fix the cause. Never
  catch it to continue, and never substitute made-up default values.
- **Longitude and UTC offset are positive WEST** (`SolarPosition`, `Context::setLocation()`), the
  opposite of maps, GPS, and ISO 6709: Davis, CA (121.76 W, UTC-8) is +121.76 and +8.
- **The radiation plugin needs a GPU backend** (CUDA/OptiX or Vulkan); constructing a
  `RadiationModel` throws without one.
- **Periodic scenes need `RadiationModel::enforcePeriodicBoundary()`** (rows, a plot cut from a
  larger field). Without it, edge plants get extra side light and see a dark void below the horizon.
- **The periodic period is the bounding box of *all* geometry, not the ground.**
  `enforcePeriodicBoundary()` places the wrap faces on `Context::getDomainBoundingBox()`. A leaf that
  overhangs the ground widens the period, which leaves ground-free gaps between copies (rays fall
  through and see nothing) and makes the plant spacing wrong. After building the scene, crop to the
  ground's extent with `Context::cropDomain()` / `cropDomainX()` / `cropDomainY()`, or make the ground
  cover every primitive.
- **Set optical properties on named materials in large scenes.** `reflectivity_spectrum`,
  `transmissivity_spectrum`, `reflectivity_<band>`, `transmissivity_<band>`, `emissivity_<band>` and the
  surface-layer data can be set once with `Context::setMaterialData()` on a material assigned to the
  primitives, instead of on every primitive. The material's value wins over primitive data with the same
  label. Automatic materials (labels starting `__auto_`, and the default) refuse such data at run time:
  create and assign a named material first.
- **Primitives left out of `EnergyBalanceModel::run()` still emit longwave.** The radiation model
  emits from every primitive at its `temperature` primitive data, and at 300 K where none is set.
  Stems or panicles excluded from the energy balance therefore radiate at a fixed 300 K all season.
  Write `temperature` onto them yourself (e.g. the air temperature) before each longwave run.
- **Use `RadiationModel::enableEmissionReferenceField()` for longwave in enclosed or near-isothermal
  scenes** (greenhouse interiors, growth chambers), above all where surfaces differ in emissivity. It
  traces only departures from a uniform blackbody field, so sampling noise scales with the temperature
  differences instead of the full flux; mean fluxes are unchanged. Leave it off (the default) for open
  canopies under a clear, cold sky, where it can add about 5-10% noise on leaves. The band needs
  emission enabled, a scattering depth of at least 1 and at least 1 diffuse ray, and must not contain
  translucent covers or be a SIF emission band; `runBand()` raises an error otherwise.
- **Radiation camera images need `SolarPosition` for realistic light:** the sun direction plus
  `calculateDirectSolarSpectrum()` and `calculateDiffuseSolarSpectrum()`, and for the most realistic
  sky `enablePragueSkyModel()` / `updatePragueSkyModel()`. Without a diffuse flux the sky renders
  black; a hand-made source has an unrealistic spectrum.
- **Photorealistic RGB renders need `RadiationModel::enableCameraFluxSmoothing()`**, or faceted
  curved surfaces render as flat panels. Leave it off when pixel values are used quantitatively:
  smoothed pixels no longer match the `radiation_flux_*` primitive data.
- **A default `CameraProperties` is a shallow-focus lens:** f/1.0 (`lens_diameter = 0.05`,
  `lens_focal_length = 0.05`) focused at 1 m, so anything at another distance renders blurred. Set
  `lens_diameter = 0` for a pinhole camera, or set `focal_plane_distance` to the subject distance.
- **Without camera flux smoothing, cast shadows step at facet edges.** Each facet is shaded at its
  lit fraction. With `enableCameraFluxSmoothing()`, every pixel sample traces a shadow ray toward
  each source, so a shadow edge falls within the facet and the sun's penumbra is resolved by the
  camera's antialiasing samples (noisy with few). Geometry that smoothing skips still steps:
  standalone patches/triangles, `Box`, `Disk`, and a `Polymesh` without a face table.
- **Camera images need geometry fine enough to resolve shadows.** Flux smoothing lets leaves get by
  with coarser facets, but the grid must still roughly resolve the shadows falling on it. The usual
  culprit is the ground: one large patch or a coarse tile shows little or no shadow. Build the
  ground with `Context::addAdaptiveTileObject()`, which refines sub-patches toward a target point
  (`AdaptiveTileRefinement::target`, `subpatch_size_min` / `subpatch_size_max`), not a uniform tile.
- **Give the default ground texture its relief map.** When a ground uses the default dirt texture,
  `plugins/visualizer/textures/dirt.jpg`, also call
  `Context::setPrimitiveNormalMap(ground_UUIDs, "plugins/visualizer/textures/dirt_normal.png")`
  on its primitives, or it shades as a flat photo. `dirt_height.png` beside it is the same relief as
  a bump map (`setPrimitiveBumpMap(..., 8.f)`). Use one or the other, not both: a primitive holds a
  single map, so a second call replaces the first. Use the per-primitive setters, because
  `setMaterialNormalMap()` refuses the automatic `__` materials that textured tiles get. The same
  three files are in `plugins/canopygenerator/textures/`, but a plug-in's assets are only in the
  build when that plug-in is in `PLUGINS`, so prefer the Visualizer copies.
- **Run the executable from `build/`** (or one directory below it), or set the `HELIOS_BUILD`
  environment variable to the build directory. Plugin assets are resolved relative to the working
  directory, so running from elsewhere fails with "Could not resolve asset file".
- **An unseeded `Context` is different every run.** Its random generator is seeded from the wall
  clock, and plugins that draw random values (e.g. plant architecture) use it, so an unseeded scene
  changes from one run to the next. Call `Context::seedRandomGenerator()` right after constructing the
  `Context` when results must be reproducible. Even seeded, results can differ across platforms and
  compilers.
- **Assign a material before setting a primitive's color.** The color is stored on the material, so
  setting it first and then assigning a new material leaves the primitive black.
- **A polymesh's transformation-matrix translation is not its origin.** `Context::rotateObject()`
  and `scaleObject()` pivot about the object origin, which is the bounding-box center at creation
  (as for every object type). The translation in `getObjectTransformationMatrix()` for a polymesh
  is the first primitive's first vertex at creation, an arbitrary frame anchor. Use
  `getObjectCenter()` for the center; never read the origin out of the matrix.
- **Helios azimuth is measured from +y toward +x**, and `LiDARcloud::addScan()` clamps a negative
  minimum azimuth to 0; a scan aimed along +x has azimuths around pi/2.
- **Visualizer rectangle and disk light sources emit upward (+z) until rotated**
  (`Visualizer::addRectangleLightSource()`, `addDiskLightSource()`), from one face only, as the
  radiation model's do. Pass a rotation of `(pi, 0, 0)` to point one down at the scene; left
  unrotated above a canopy, it lights nothing below it.
- **Visualizer light source intensity is surface brightness, not total output**
  (`Visualizer::setLightSourceIntensity()`). A source lights a surface by the fraction of the
  surface's view it fills, so a small or distant source at the default intensity of 1 looks dark: a
  sphere of radius R at distance d needs an intensity of (d/R)^2 to match the directional light.
- **No display:** construct the `Visualizer` with `headless = true`.
- **`Visualizer::printWindow()` writes JPEG unless told otherwise:** a file name ending in `.png`
  raises an error unless you also pass `"png"` as the image format, e.g.
  `printWindow("view.png", "png")`.
