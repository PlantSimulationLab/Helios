# Changelog

# [1.3.102] 2026-12-29

## Core
- Added `Context::getObjectDataRevision()`, a counter that advances whenever object data with a given label changes, as `getPrimitiveDataRevision()` does for primitive data.
- Added `Context::getPolymeshObjectConnectedPrimitives()`, which gives the primitives of each connected piece of a mesh, such as the leaves of a plant loaded from an OBJ or PLY file, with or without a face table. The new helper `helios::ContinuousSurfaceLookup` (header `ContinuousSurface.h`, included by `Context.h`) finds the leaf or other surface that a primitive is part of.
- Fixed `Context::getPolymeshObjectVolume()` returning a wrong volume for small objects away from the origin, such as the fruit of a plant in a field: a 2 cm sphere 100 m away reported many times its volume.
- Adding primitives with a texture that has an alpha channel is much faster when each has (u,v) coordinates of its own, as in a mesh loaded from an OBJ or XML file: the whole image was copied for every such primitive, which took about 4 minutes for 100,000 triangles with a 2048 x 2048 image.
- Fixed triangles and patches that cover less than one texel of a texture with an alpha channel being given a solid fraction, and so an area, of zero: a finely divided surface with a coarse texture lost most of its area.
- Added `helios::coversClassMap()`, which tells whether a primitive covers any class of a class map, much faster than `helios::classMapAreaFractions()`.

## Radiation
- **Behavior change:** A primitive with no reflectivity or transmissivity of its own in any band without emission now takes the spectra named by its object's data `default_reflectivity_spectrum` and `default_transmissivity_spectrum`, which plants of the PlantArchitecture library carry. Such plants used to be black. Anything set on a primitive or its material turns the defaults off for it, they are not used in bands with emission or that they do not cover, and `RadiationModel::disableDefaultSurfaceSpectra()` restores the previous behavior.
- Added the spectral library `plant_organ_default_spectral_library.xml`, with default spectra for leaves, petals, green stalks, green pods and grape berries, each documented with its source and how far it rests on measurements.
- Fixed the library spectra `cowpea_leaf_*_0000`, `cowpea_leaf_*_0001` and `bean_leaf_*_0000`, whose reflectivity and transmissivity were exchanged.
- Fixed `rice_leaf_reflectivity_0000` and `rice_leaf_transmissivity_0000`, which were copies of the soybean spectra; they are now the LOPEX93 rice leaf.
- **Behavior change:** The library spectra `strawberry_reflectivity_0000` and `apple_fruit_reflectivity_0000`, measured to 998 nm, are continued to 2500 nm with an estimate, so that these fruit are no longer black in the near infrared beyond 998 nm.
- Removed the first of two definitions of `almond_leaf_reflectivity_0000`, which had a reflectivity above 1 and was replaced by the second when the file was loaded.
- `RadiationModel::applySpectralClassMaps()` gives leaves of library plants that are on their default spectra the spectra of their tissues, such as veins and blade, without LeafOptics. The spectra are in the new library `plant_leaf_class_spectral_library.xml`.
- Fixed `RadiationModel::setSourcePosition()` changing the flux of a sun sphere source when it was given a direction that was not a unit vector: (1,1,1) gave a third of the flux. Only the direction is now used, as when the source is created. A zero vector raises an error for collimated and sun sphere sources.
- Fixed `RadiationModel::calculateGtheta()` counting only the first primitive of each compound object other than tiles, which gave a G-function of 1 or 0 for a sphere and errors of up to 60% for plants. It raises an error if the geometry has not been updated, instead of returning a value that is not a number.
- **Behavior change:** Fixed the Prague sky model shaping the diffuse radiation of bands it does not describe: bands with emission enabled, and bands whose spectrum lies outside 360-1480 nm. Their sky was darker toward the horizon or brighter around the sun, so that surfaces that are not horizontal received the wrong diffuse flux; it is now isotropic unless `RadiationModel::setDiffuseRadiationExtinctionCoeff()` is set.
- **Behavior change:** Fixed absorbed and scattered radiation being summed over rays in single precision with the OptiX backends, so that a primitive's flux could jump when the radiation reaching it changed very slightly (absorbed longwave by 0.1 to 0.4 W/m^2 for a change of 0.0001 K in the temperature of a surface filling a leaf's view), and could be off by a few percent at very high ray counts (2% at 1,000,000 rays per primitive in one test). The sums are now in double precision, which needs a GPU of compute capability 6.0 (Pascal) or higher: an older NVIDIA GPU now uses the Vulkan backend if it was built, and otherwise creating a `RadiationModel` raises an error.

## Leaf Optics
- **Behavior change:** The species library entries `common_bean` and `cowpea` were fitted to spectra whose reflectance and transmittance were exchanged, so these leaves reflected what they should transmit, with too little dry mass. They are refitted to 150 bean and 74 cowpea leaves.
- **Behavior change:** The species library entry `corn` is refitted to the reflectance and transmittance of 20 leaves instead of the reflectance of one, which had given it half the chlorophyll measured on those leaves (23 instead of 47 µg/cm²; now 55).
- Added the species `sorghum`, `almond`, `pistachio`, `apple`, `bell_pepper`, `sugar_beet`, `western_redbud` and `bindweed` to the species library.
- **Behavior change:** `LeafOptics::run()` now gives the leaves of nearly all library models a spectral texture, where before it did so only for apple, cucumber, sorghum, maize and wheat, because their textures now have class maps. This takes more memory and time in the radiation model for a large canopy. To keep one spectrum per leaf, call `Context::clearPrimitiveData()` for "spectral_class_map" on the leaves first.
- Added `LeafOptics::runFromLeafSpecies()`, which gives each leaf of a PlantArchitecture library plant the spectra of its own species.
- Fixed `LeafOptics::updateNitrogenBasedSpectra()` keeping the spectra of leaves unchanged once their nitrogen had left the range it had at the first `LeafOptics::run()`; leaves that all started with the same nitrogen never changed. It also failed with an unhelpful error if a leaf had been deleted.

## Plant Architecture
- The organs of plants built from the library carry the labels of default spectra as object data (`default_reflectivity_spectrum`, `default_transmissivity_spectrum`, and `leaf_optics_species` on leaves), which the radiation model uses for organs given no optical properties. `PlantArchitecture::getPlantModelDefaultOrganSpectra()` returns them for a model and organ, and the new documentation page "Default Organ Spectra" says where each comes from.
- Added class maps, which divide a texture into tissues with their own spectra, for the leaf textures of all library models but rice, for the bark of almond, grape, olive, pistachio, redbud and walnut, and for the strawberry fruit. `LeafOptics` and `RadiationModel::applySpectralClassMaps()` use them.
- If the leaf or bark texture of a library model is replaced, or its leaves are given a `leaf_texture_series`, a class map of the model that no longer fits is dropped with a warning. Before, this raised an error for the apple, sorghum, maize and wheat models. A class map set by the user still raises an error if it does not fit.
- The apple leaf class map is refitted: its veins had 3 times the chlorophyll and up to 14 times the visible reflectance of the leaf.
- Fixed changes to the leaf parameters of a shoot type being ignored without a warning if a plant had already been built with that shoot type: the new plant had the leaves of the first one until the model was loaded again. The same happened to a shoot type copied from another and edited.
- Fixed changes to `InflorescenceParameters::unique_prototypes` and `fruit_class_map_file` after a plant had been built. A larger number of unique prototypes raised an error that said only "vector" (or its equivalent), and a changed class map was ignored.
- Fixed `PlantArchitecture::readPlantStructureXML()` naming every plant "custom". `writePlantStructureXML()` now records the library model of every plant built from one, not only of those given build parameters, and the plant read back is named for it.
- Fixed plants read with `PlantArchitecture::readPlantStructureXML()` growing stems several times too thick once time was advanced (up to 90 times the stem volume after 10 days). The leaf area each node supports is now saved by `writePlantStructureXML()`; for older files it is summed over the leaves in the file.
- Fixed plants read with `PlantArchitecture::readPlantStructureXML()` growing extra shoots, such as a second spur on nodes that already had one in almond, apple and pistachio. The shoot and shoot type of each vegetative bud are now saved by `writePlantStructureXML()`.
- Fixed `PlantArchitecture::duplicatePlantInstance()` giving the copy organs of the wrong size. The first leaves of an annual came out at full size, so a 15-day soybean was copied with almost 5 times its leaf area, and sizes drawn at random were drawn anew. Leaves, petioles and internodes now have the sizes they have on the source.
- Growing plants with `PlantArchitecture::enableSoftCollisionAvoidance()` is faster, the more so the larger the canopy: every new node searched all of the geometry for anything close by.
- Fixed `PlantArchitecture::enableSoftCollisionAvoidance()` overlooking large primitives, such as a wall or trellis made of one patch, unless the plant was near their center.
- Fixed the joints of leaflets, flowers and fruit in `PlantArchitecture::writePlantStructureUSD()` and `PlantArchitecture::getPlantArticulation()`: they pivoted about the tip of the petiole or peduncle instead of where the organ is attached, up to 13 cm away in a tomato plant. Each organ now hangs from the petiole or peduncle segment nearest its base.
- Leaves can bend in a physics simulation: `USDExportParameters::leaf_segments` divides leaf blades into rigid segments joined by hinges, with stiffness from `USDExportParameters::leaf_bending_stiffness`, in both `PlantArchitecture::writePlantStructureUSD()` and `PlantArchitecture::getPlantArticulation()`. Off by default.
- Added `USDExportParameters::segmented_leaf_objIDs`, which limits the division to chosen leaves, and `PlantArchitecture::getPlantLeafObjectIDsNearFruit()`, which finds the leaves close to fruit.
- Added `USDExportParameters::petiole_elastic_modulus`, a Young's modulus for petioles separate from that of wood.
- Added `USDExportParameters::gravity_preload`, which makes the joints carry the plant's weight in the pose it was grown in, so that it does not sag when gravity is applied.
- Added `USDExportParameters::damping_ratio`, which damps each joint for the weight it carries, so that leaves on soft petioles do not sway for seconds after they are let go.
- **Behavior change:** Fixed the mass of leaves in `PlantArchitecture::writePlantStructureUSD()` and `PlantArchitecture::getPlantArticulation()`: every leaf at a node was given an equal share of the area its leaves would have when full grown, so young leaves and small leaflets were far too heavy. Each leaf now has the mass of its own current area.
- Fixed leaves and fruit missing from `PlantArchitecture::writePlantStructureUSD()` and `PlantArchitecture::getPlantArticulation()` when they grow on a compressed crown, as in strawberry, where about half of the leaves were left out.
- Fixed masses in the file written by `PlantArchitecture::writePlantStructureUSD()` being rounded to the nearest milligram.
- **Behavior change:** Fixed the position, joint moments and inertia of leaves, flowers and fruit in `PlantArchitecture::writePlantStructureUSD()` and `PlantArchitecture::getPlantArticulation()`: the average of the mesh's vertices was used as the center of mass, typically 2 cm from the true one in a tomato leaflet and 2.6 cm in a strawberry with its stalk.
- `PlantArchitecture::writePlantStructureUSD()` now writes the center of mass of every link. PhysX used the center of the collision shape instead, so preloaded leaves sagged.
- **Behavior change:** The default of `USDExportParameters::armature_stability_ratio` is now 1 instead of 8, at which PhysX does not hold plants up.
- Added `USDExportParameters::physx_solver_type`, `contact_stiffness`, `contact_damping` and `max_joint_velocity`, which set the PhysX solver, the softness of contact with everything but fruit, and a cap on joint speed.
- **Behavior change:** Files written by `PlantArchitecture::writePlantStructureUSD()` now ask for the PGS solver with 8 position iterations, slightly soft contact and a joint speed cap, instead of TGS with 32 iterations and rigid contact, with which about 1 in 10 plants was thrown apart when pushed. A stage that references the plant has to set the solver in its own physics scene, and the iteration count on its robot.
- Fixed the display mesh of peduncles in files written by `PlantArchitecture::writePlantStructureUSD()`, which was drawn away from the peduncle.

## Physics Engine
- Fixed plants with compound leaves being thrown apart when collisions within the plant are enabled (`PhysicsEngineParameters::articulation_collisions`): `PlantPhysics` now leaves out contacts between an organ and the stem segments that reach its attachment point, and between leaves attached at the same point.
- Added a hinge joint (`PHYSICS_JOINT_HINGE`, `PhysicsLink::hinge_axis`), and `PhysicsLink::spring_preload`, which holds a link in its rest pose against its weight.
- Added `PhysicsEngine::bindPolymeshVerticesToLinks()`, which makes a Context mesh bend with the links its vertices follow. `addPlantToPhysicsEngine()` uses it for leaves divided into segments.

## Energy Balance
- **Behavior change:** The default length scale of the boundary layer of a primitive in a mesh object is now that of the connected piece of the mesh the primitive is in, instead of the whole object. Since v1.3.83 a plant loaded from an OBJ or PLY file is a single object, so its leaves were given the size of the whole plant, and were several degrees too hot unless `object_length` was set.

## Boundary-Layer Conductance
- **Behavior change:** The default length scale, and the leaf shape of the "Graefe" model, are those of the connected piece of a mesh object that a primitive is in, instead of the whole object, as in the energy balance model.
- `BLConductanceModel::run()` is much faster for objects of many primitives: it computed the area of the object again for each of its primitives, which took 19 s for a tile object of 25,600 sub-patches and minutes for a large mesh.

## Simple Canopy
- **Behavior change:** The leaf length and leaf ellipse of leaves in a mesh object are those of the connected piece of the mesh, as in the boundary-layer conductance model.

## Plant Hydraulics
- Fixed time-stepped runs (`PlantHydraulicsModel::run()` with a timespan) giving unstable leaf water potentials for ordinary leaf conductances: with the default conductance and hourly calls, the leaf alternated between 0 and about -4 MPa, and with a vulnerability curve it could stay at -100 MPa. The leaf water balance is now solved implicitly, like that of the stem and roots.

## LiDAR
- **Behavior change:** Fixed `LiDARcloud::leafReconstructionAlphaMask()` creating 1.2 to 2.8 times the measured leaf area, more so with more scans. The leaves of each grid cell now have the leaf area measured in it. A second call replaces the first reconstruction instead of adding to it, and leaves filled in on a rotated grid stay with their grid cell.
- Fixed the `leaf_length_constant` argument of `LiDARcloud::leafReconstructionAlphaMask()` being ignored.
- Fixed `LiDARcloud::addReconstructedTriangleGroupsToContext()` including triangle groups outside the area thresholds and leaving out groups within them.
- Fixed `LiDARcloud::exportPointCloud()`, `exportPointCloudPTX()` and `exportScans()` writing values with only six significant digits, which merged the timestamps of different pulses and rounded large coordinates. Values are now written so that the same value is read back.
- **Behavior change:** `LiDARcloud::exportPointCloud()` writes the columns `zenith` and `azimuth` in degrees, as they are defined and read, instead of radians, and writes `zenith_rad` and `azimuth_rad`, which were written as -9999.
- **Behavior change:** Fixed `LiDARcloud::calculateLeafArea()` giving about half the leaf area in grid cells that have a scanner inside them. The path length of a beam included the part of the cell behind the scanner.

## Collision Detection
- Added `CollisionDetection::isGeometryWithinDistance()`, which tells whether any primitive comes within a distance of a point.

## Visualizer
- Lines and points are drawn much faster, with one draw call for each different size instead of one for each line and point, and point culling no longer uploads all points to the GPU again for every frame.
- Fixed points hidden by point culling staying hidden after it was turned off with `Visualizer::setPointCullingEnabled()`, and in `Visualizer::plotInteractive()` and `Visualizer::plotOnce()` when the camera moved away from the view they were culled for.

## Canopy Generator
- **Behavior change:** Fixed VSP grapevines (`VSPGrapevineParameters`) having a third to a half too much leaf area with the default parameters, and varying widely from vine to vine. The leaf spacing of each shoot varied between zero and twice `leaf_spacing_fraction`, whatever the value of `leaf_spacing_fraction_spread`.

# [1.3.101] 2026-12-10

🚨+ NEW PLUG-INs + 🚨
- Added the physics engine plug-in (`physicsengine`), which simulates rigid-body dynamics with MuJoCo 3.16.0. `PhysicsEngine` simulates articulations and kinematic boxes, makes Context geometry follow them, runs many instances of one compiled model in parallel, and gives direct access to the MuJoCo model and state.
- Added the robotics plug-in (`robotics`). `Robot` loads a robot from a URDF or MJCF file into a `PhysicsEngine` simulation, with servo-driven joints, inverse kinematics of its tool, the contact force on its tool, and a home pose, for each parallel simulation instance. Instances can be simulated and solved from separate threads.

## Core
- Added `helios::readEXR()`, which reads the channels of a single-part scanline EXR image, as `writeEXR()` writes them.
- Primitives take much less memory: a triangle with no primitive data now takes about 225 bytes in the Context instead of about 850, and each primitive data value about 24-70 bytes instead of about 200-680 (measured on 2 million triangles). The named data of primitives, objects and materials are held in one compact store per owner instead of thirteen maps, with each label stored once for the whole program; values of up to 16 bytes and strings of up to 15 characters are held in place, and arrays and longer strings are shared between copies until one of them changes. A triangle stores its three vertices and (u,v) coordinates instead of a transformation matrix and a vector. The API is unchanged.
- A triangle now returns exactly the vertices it was given (`Context::getPrimitiveVertices()`, `getTriangleVertex()`), where it returned them recomputed from a matrix, which could differ in the last bit. `Context::writeXML()` writes a triangle's vertices in a new `<vertices>` element, beside its `<transform>`, and `Context::loadXML()` restores them exactly from it; files without the element load as before. Its transformation matrix (`Context::getPrimitiveTransformationMatrix()`) is derived from the vertices, and setting the matrix that was read back leaves them unchanged. Results computed from triangle vertices may change in the last bits.
- Added `helios::MaterialFirstDataReader` and `helios::getMaterialFirstData()` (header `MaterialFirstData.h`, included by `Context.h`), which read a property that may be set once on a material, for every primitive using it, or on individual primitives, the material's value taking precedence, as for the two-sided flag. A material holding the property with the wrong type, or with no value, is reported when a primitive using it is read, so a material no primitive uses does not stop a run. Added `Context::getAllMaterialIDs()`, `Context::getPrimitiveMaterialIDs()`, `Context::isMaterialAutomatic()`, `Context::getPrimitiveDataLabelCount()`, `Context::copyMaterialData()` and `Context::doMaterialsHaveSameData()`.
- **Behavior change:** The copy of an automatic material that is made when one of its primitives changes appearance while the material carries data is now labelled `__auto_copy_...` instead of `__copy_...`, and is automatic (`Context::isMaterialAutomatic()`): it is left out of `Context::listMaterials()`, and the two-sided flag of a primitive using it is read from its primitive data, as for any automatic material. Copies of named materials keep the `__copy_` prefix and the material's data.
- The face lookup and vertex adjacency of a `Polymesh` take less memory: the lookup from a primitive to its face is a binary search instead of a hash map, and the adjacency is stored in compressed rows.
- Fixed `Context::getPrimitiveTwosidedFlag()` building strings for every call; it now reads the material by its ID.
- Fixed `Context::writeOBJ()` and `helios::validateOutputPath()` failing on an output path with more than one missing directory: they threw a raw `std::filesystem` error (which ends the program when `writeOBJ()` is called inside an OpenMP parallel region) instead of creating the directories, which they now do. `writeOBJ()` now raises an error when an output directory cannot be created or an output file cannot be opened, where it printed a message and wrote nothing, or wrote nothing without a message; `validateOutputPath()` returns false when the directory cannot be created.

## Radiation
- Optical properties can be set once on a named material instead of on every primitive: `reflectivity_spectrum`, `transmissivity_spectrum`, `reflectivity_<band>`, `transmissivity_<band>`, `emissivity_<band>`, `glass_n_<band>`, `glass_KL_<band>` and `fluspect_spectrum`, as well as the surface-layer data, are read from the primitive's material (`Context::setMaterialData()`) and otherwise from its primitive data. A material value takes precedence over primitive data with the same label, and a warning gives the number of primitives where it did. For large scenes this saves the memory of a string per primitive (about 4 GB for 7.5 million primitives). Data on an automatic material (`__auto_...`, or the default material) is refused with an error, as it would reach every primitive of the same color.
- Primitives with the same resolved optical properties share one set of reflectivities and transmissivities ("optical row"), on the host and on the GPU with every backend (OptiX 8, OptiX 6 and Vulkan), instead of each holding (sources + 1) × bands values, and as many again per camera. The sets are keyed by the property values, wherever they are set, so the same spectrum set as primitive data on every primitive also gives one set. A scene with a few distinct sets of properties therefore needs memory for a few sets plus 4 bytes per primitive, and the properties are computed once per set rather than once per primitive. The classes of spectral-texture palettes are sets of the same tables, the surface-layer model is held per set, and the translucent-cover arrays are held per set and band, without a dimension per source. Results are unchanged.
- The emissivity a primitive emits with is resolved with its other optical properties when they are updated, instead of being read for every primitive at every run; an emissivity outside [0, 1] is now clamped for the emission as it already was for the scattering.
- Fixed toggling camera flux smoothing (`RadiationModel::enableCameraFluxSmoothing()`, `disableCameraFluxSmoothing()`) after the geometry was built from a list of primitives and the Context's geometry had since changed: the upload read the changed transformation matrices from the Context, moving primitives in the acceleration structure while their areas stayed as built. The topology is now uploaded at once only while the Context matches the build; otherwise a geometry built from the whole Context is rebuilt by `runBand()`, and one built from a list raises an error asking for `updateGeometry()`.
- A warning gives the number of leaves whose own `fluspect_spectrum` primitive data was not used because their material has one.
- The radiation model holds less memory per primitive on the host: unused maps from UUID to buffer position (about 50 bytes per primitive) were removed; the transformation matrices (64 bytes per primitive) are released once the GPU has them; per-type vertex lists (about 55 bytes per triangle) are made only for the OptiX 6 backend, which reads them; the translucent-cover arrays (9 bytes per primitive, band and source) are allocated only when some primitive is glass; and the spectral-texture class fractions are shared between primitives with the same class map and (u,v) coordinates instead of held per primitive. Each step of `runBand()` now downloads only the result buffers it reads, and moves rather than copies them. The Vulkan backend no longer keeps its binary BVH (48 bytes per node) and about 40 bytes per primitive of builder scratch arrays after building, and the OptiX 8 and Vulkan backends upload a placeholder instead of 32 bytes of (u,v) coordinates per primitive when no primitive has any.

## Energy Balance
- The emissivity (`emissivity_<band>`) may be set on a primitive's named material as well as on the primitive, with the material's value taking precedence, as in the radiation model.

## Leaf Optics
- Added `LeafOptics::runOnMaterial()`, which computes leaf spectra and sets their labels once on a named material ("reflectivity_spectrum", "transmissivity_spectrum" and "fluspect_spectrum" material data) instead of on every leaf primitive. `LeafOptics::run()` warns when the primitives' material already carries a spectrum, which the radiation model would use instead, and `LeafOptics::getPropertiesFromSpectrum()` finds a spectrum set on the material.

## Collision Detection
- Fixed ray casting (`CollisionDetection::castRay()`, `castRays()`, `castRaysSoA()` and the other ray queries, on the CPU and the GPU) treating a voxel rotated about z as its axis-aligned bounding box. Rays through the empty corners of that box hit the voxel, and hits on its slanted faces were reported at the wrong distance with an axis-aligned normal. Unrotated voxels are not affected.
- CPU ray casts (`CollisionDetection::castRay()`, `castRays()` and `castRaysSoA()`) are faster, by about 1.4 to 2 times for large batches of rays on scenes of 90,000 to 700,000 primitives: each BVH node's box is now tested once per ray, and its data is read in one memory access. The hits reported are unchanged.
- Added `CollisionDetection::castOcclusionRaysSoA()`, which reports whether each ray of a batch meets any primitive within a distance, stopping at the first one found on the CPU; it is faster than `castRaysSoA()` for shadow and line-of-sight tests.

## Visualizer
- Replaced the default ground texture `dirt.jpg` (shipped by the Visualizer, Canopy Generator, ProjectBuilder and SoilTransport plug-ins) with a version whose large light and dark blotches are evened out, so a ground that repeats it no longer shows a visible grid; its fine detail and mean color are unchanged. Added a matching normal map, `dirt_normal.png`, and bump (height) map, `dirt_height.png` (strength 8), beside it in `plugins/visualizer/textures/` and `plugins/canopygenerator/textures/`, for `Context::setPrimitiveNormalMap()` and `Context::setPrimitiveBumpMap()`.
- Added sphere, rectangle and disk light sources to the Visualizer (`Visualizer::addSphereLightSource()`, `Visualizer::addRectangleLightSource()`, `Visualizer::addDiskLightSource()`), which follow the conventions of the radiation model's sources of the same shapes and light the scene without being drawn themselves. Each has a settable position, size, orientation, color (`Visualizer::setLightSourceColor()`) and intensity (`Visualizer::setLightSourceIntensity()`), and is referred to by an identifier that stays valid when other sources are deleted; a source can be turned off and on without deleting it (`Visualizer::disableLightSource()`). With `Visualizer::LIGHTING_PHONG_SHADOWED` the sources cast shadows with a soft edge that widens with the size of the source and with the distance of the object casting the shadow from the surface it falls on (`Visualizer::disableLightSourceShadows()`, `Visualizer::setLightSourceShadowResolution()`).
- Added `Visualizer::setLightColor()` to set the color of the directional light, which was fixed at a warm white (1.0, 0.9, 0.8). That remains the default, so existing renders are unchanged. Also added `Visualizer::getLightColor()` and `Visualizer::getLightDirection()`.
- The Visualizer draws lit scenes of many overlapping surfaces, such as canopies, faster: with `Visualizer::LIGHTING_PHONG` and `Visualizer::LIGHTING_PHONG_SHADOWED` it now draws the depth of the opaque surfaces first and lights only the fragments that are visible. The image is unchanged apart from partly transparent texels at the soft edges of texture masks, which may blend with the background where they blended with a farther surface. `Visualizer::disableDepthPrepass()` restores drawing in a single pass.
- Fixed `Visualizer::setLightDirection()` having no effect, and causing the next image read-back to fail with an OpenGL error, when it was called after `Visualizer::getDepthMap()` or another read-back that leaves a different shader program in use.
- Fixed lines and points added with `Visualizer::addLine()` and `Visualizer::addPoint()` being drawn black with `Visualizer::LIGHTING_PHONG` and `Visualizer::LIGHTING_PHONG_SHADOWED` on some graphics drivers, macOS among them, since v1.3.83. They are lit by the ambient light alone, as they have no surface for the directional light to fall on.
- **Behavior change:** `Visualizer::getWindowPixelsRGB()` and `Visualizer::getDepthMap()` now return rows top-down, row 0 at the top of the image, as `Visualizer::getPixelUUIDs()`, `Visualizer::getDepthImage()`, images saved by `Visualizer::printWindow()` and radiation camera images already did. They returned them bottom-up, the order OpenGL reads them in, so the same index was a different pixel in these two readbacks than in the others; code that flipped the rows itself (`height - 1 - row`) to compensate must stop doing so. The `SyntheticAnnotation` plug-in, which did, is updated and its outputs are unchanged.
- Fixed normal and bump maps fading to a flat surface over distant or obliquely viewed surfaces, however strong the map. The maps were drawn with trilinear filtering, which on a slanted surface such as ground averages the map across the view as well as along it, and their tilts cancel when averaged; they are now filtered anisotropically at the largest anisotropy the graphics driver supports.
- Added path-traced rendering of the current view, `Visualizer::renderPathTraced()`, which writes a PNG, JPEG or linear EXR image of the same camera, Context primitives, colors and textures as the OpenGL view, lit by a uniform sky (`setPathTraceSkyUniform()`) and optionally a sun disc in the light direction (`setPathTraceSun()`, `disablePathTraceSun()`), with light reflected and transmitted between surfaces. It runs on the CPU, is deterministic for a given seed, and skips geometry added directly to the Visualizer with a warning.
- Added a physical sky for path-traced rendering, `Visualizer::setPathTraceSkyNishita()`: single scattering by air molecules and aerosols with ozone absorption (after Nishita et al., 1993), computed for the sun in the light direction, with its own sun disc and a ground of adjustable color below the horizon that lights surfaces from below. Its settings (`Visualizer::PathTraceNishitaSky`) have the meanings of those of Blender's Nishita sky texture and its radiance the same scale; the documentation lists how the two differ.
- Path-traced surfaces have materials: a glossy dielectric coat (GGX) over a diffuse layer that can also transmit light through the sheet, set per material with the Context material data `render_roughness`, `render_specular`, `render_transmission` and `render_transmission_color`, and shaded with the materials' normal and bump maps. The defaults (roughness 0.5, specular 0.5, no transmission) are those of Blender's Principled BSDF; `render_specular` 0 gives a matte surface.
- Path-traced renders shade curved objects smoothly, as the OpenGL view does: the triangles of sphere, tube and cone objects and of meshes with vertex normals are shaded with the normal interpolated from their vertices, and `Visualizer::disableSmoothShading()` and `enableSmoothShading()` apply to `renderPathTraced()` as well. A coarsely tessellated object is lit up to where its smooth surface turns away from the light, rather than in whole triangles.
- Path-traced PNG and JPEG images pass through a view transform, `Visualizer::PathTraceSettings::view_transform`: by default AgX, an approximation of Blender's default AgX view fitted to it (highlights roll off instead of clipping), or Standard (clip and sRGB-encode, best for colormaps). They also show the Visualizer's overlays (colorbar, text, watermark), drawn by OpenGL and composited in (`draw_overlays`). Pixels are filtered with a Blackman-Harris filter of half-width 1.5 by default (`pixel_filter`, `filter_width`), a lens aperture gives depth of field (`aperture_diameter`, `focus_distance`), and EXR images can carry albedo, normal, depth and primitive channels (`write_aovs`).
- Path-traced images are denoised by default (`Visualizer::PathTraceSettings::denoise`) with the Visualizer's own edge-avoiding wavelet filter, guided by each pixel's surface color, shading normal, depth and sample variance. It smooths sky light and light reflected between surfaces, leaving direct sunlight and the sky as rendered: most of the noise of smooth surfaces goes, and only about 5-25% of that of a dense canopy, with mean brightness kept to within about 1%. The samples of each pixel are drawn from scrambled Sobol sequences.
- Successive `Visualizer::renderPathTraced()` calls reuse the scene's acceleration structure, textures and physical sky, rebuilding them only when the scene's geometry, the light direction or the sky settings change, so rendering several views or sample counts of one scene pays the set-up time once.
- `Visualizer::renderPathTraced()` renders on a GPU through Vulkan compute, about 4 to 5.5 times faster than on the CPU on an Apple M1 Max. `Visualizer::PathTraceSettings::device` chooses the device: `AUTO` (the default) uses a usable GPU and otherwise the CPU, `VULKAN` asks for the GPU (an error gives the reason if none is usable), and `CPU` the CPU; `Visualizer::getLastPathTraceDevice()` reports the device the last render used. A GPU with ray-tracing hardware (Vulkan ray queries, as on NVIDIA RTX cards) traces its rays with it, which makes a sample about 4 times faster on an RTX 6000 Ada; `Visualizer::PathTraceSettings::hardware_ray_tracing` = false keeps the tracing in software, and `getLastPathTraceDevice()` then reports "vulkan" instead of "vulkan (hardware ray tracing)". The Vulkan loader is opened at run time, so the Visualizer still builds and renders on the CPU without it (on macOS: `brew install vulkan-loader molten-vk`).
- Added the sample project `samples/visualizer_pathtrace`, which renders a bean canopy with OpenGL and by path tracing under the physical sky, changes the leaves' material, and writes an EXR image with albedo, normal, depth and primitive channels.
- The Visualizer plug-in now depends on the collision detection plug-in, which traces the rays of path-traced rendering. A project that uses the Visualizer builds collision detection automatically when it does not list it, and with the CUDA toolkit installed that build includes collision detection's CUDA code.
- Added `Visualizer::makeContextCurrent()`, which makes a Visualizer's OpenGL context current before a call that touches the GPU but does not do so itself, such as adding a texture.
- Added `Visualizer::prepareContextGeometry()`, which does the part of `plotUpdate()` that brings Context geometry into the visualizer and needs no OpenGL, so that several visualizers can do it in parallel on other threads.
- Fixed a primitive being drawn with another material's Phong parameters when it was added after the first frame, or assigned a different material that was already in use, while the set of materials in use did not otherwise change.

## Plant Architecture
- The one-sided copies of named materials made for the closed surfaces of fruit (`<material>_closed`) now carry the material's data, such as reflectivity and transmissivity spectra, so the fruit's optical properties are unchanged. The copy of an automatic material carries none, as data on an automatic material is refused by the models that read it.
- Added `LeafPrototype::sweep_curvature`, the angle in radians through which a blade sweeps sideways within its own plane from base to tip (positive to its left seen from its upper side), keeping the blade's length and area; `PlantArchitecture::setPetioleLeafSweep()` sweeps the leaves of an existing plant in place. The default of 0 leaves every blade unchanged.
- Peduncle joints (`PLANT_JOINT_PEDUNCLE`) can now be made longer or shorter (`PlantJointPose::length_scale`) and bent along their length (`PlantJointPose::bend_degrees`, `PlantJointPose::bend_lateral_degrees`), as petiole joints can, with each flower or fruit carried rigidly with the point of the peduncle it is attached to. `PlantArchitecture::setPlantJointLength()` accepts peduncle joints, and the new `PlantArchitecture::setPeduncleTipPosition()` bends and stretches a peduncle so that its tip reaches a given point.
- Added the joint type `PLANT_JOINT_PEDICEL`, named by the new `PlantJointID::flower_index`, which turns a single flower or fruit about where it is attached to its peduncle (pitch, yaw and roll), as part of an ordinary resettable pose. `PlantArchitecture::getPlantJoints()` lists one after each peduncle joint for every flower or fruit on it.
- **Behavior change:** A posed peduncle, flower or fruit is now kept when its bud changes state, from closed flower to open or from flower to fruit; previously it was rebuilt where the model builds it, so a peduncle posed with `PlantArchitecture::setPlantJointPose()` and grown on with `PlantArchitecture::advanceTime()` sprang back at the next phenological stage. A flower posed at its pedicel also keeps its peduncle's shape and its bud's number of flowers; unposed flowers on a kept peduncle are placed afresh along it, and buds that were never posed are built exactly as before.
- **Behavior change:** The flower and fruit links of `PlantArchitecture::getPlantArticulation()` and `PlantArchitecture::writePlantStructureUSD()` now name their own `PLANT_JOINT_PEDICEL` joint in `PlantArticulationLink::joint`, instead of the peduncle joint.
- Added `PlantArchitecture::setPeduncleNodePositions()`, `PlantArchitecture::setPeduncleFlowerGeometry()` and `PlantArchitecture::setPeduncleFlowerCount()`, which prescribe the centerline of a floral bud's peduncle, the attachment point, orientation and size of each of its flowers or fruit, and their number from measurements, as `setPetioleNodePositions()`, `setPetioleLeafGeometry()` and `setPetioleLeafCount()` do for petioles and leaves. Prescribed geometry is held as the plant grows and through changes of the bud's state, is left alone by fruit collision avoidance and solid-obstacle fruit adjustment, and is saved and restored by `writePlantStructureXML()` and `readPlantStructureXML()`; `duplicatePlantInstance()` refuses a plant with a prescribed bud.
- Fixed tapered shoots widening where they resume growth (GitHub PR #113): a shoot built with more than one node and a positive `radius_taper` by `PlantArchitecture::addBaseStemShoot()`, `appendShoot()`, `addChildShoot()` or `addEpicormicShoot()` grew its next phytomers at the shoot type's full `radius_initial`, thicker than the tip it was built with. Such phytomers are now no thicker than that tip. In the library, this narrows the new growth of the apple and walnut scaffolds (from 4 mm to 2.5 mm and 3.5 mm) and of the shoots that break from that growth; other models are unchanged.
- Added `PlantArchitecture::pruneSelfIntersectingShoots()` (GitHub PR #114), which removes branches that pass through other branches of the same plant: each internode that passes through another is removed with `pruneBranch()` by cuts chosen to take away as little wood as possible. The overlap a plant is built with, where internodes meet and where shoots emerge from the stems that bear them, is not counted, and main stems are never cut. Only internodes are tested, not leaves, flowers or fruit.
- Leaf materials now carry the Visualizer path tracer's leaf defaults as material data, `render_transmission` 0.4 and `render_roughness` 0.4, so path-traced leaves pass light through when lit from behind. A value already set on a leaf material is kept, so a user's setting holds for leaves grown afterward.
- The "apple" and "apple_fruitingwall" library models now have 3.9 cm pedicels rather than 2.5 cm, and fruit about 7.1 cm across rather than 8 cm, as measured at harvest.
- Fruiting branches of the "apple_fruitingwall" model are now about 1.7 cm across at six years rather than 0.8 cm, as measured on tall-spindle trees; they were too thin to carry their crop.
- The nitrogen model can now make each leaf's nitrogen follow the light it absorbs (`NitrogenParameters::light_dependent_leaf_N`, off by default). A leaf's target is a saturating function of a running mean of its absorbed PAR per day (`leaf_N_light_half_saturation`, `leaf_light_history_time_constant`), and its uptake rate is scaled by the same function of its recent light. Shaded leaves therefore take up nitrogen more slowly and level off lower, which builds the decline of nitrogen down a canopy, and a leaf that becomes shaded returns the nitrogen above its target to the plant (`leaf_N_shade_export_rate`). A leaf that finishes expanding while its light is recorded cannot later build beyond the target it had when it stopped expanding. Under shortage, remobilization draws on the most shaded leaves first rather than the oldest, and the stress factor measures each leaf against its own target. Leaf light is collected with the new `PlantArchitecture::accumulateLeafPAR()` from "radiation_flux_PAR" primitive data, as the carbohydrate model collects photosynthesis, so the radiation plug-in is not required. The leaves carry the new object data "leaf_nitrogen_target_gN_m2" and "leaf_mean_daily_PAR_mol_m2_d".
- Fixed `PlantArchitecture::initializeNitrogenPools()` and `initializePlantNitrogenPools()` not updating the `leaf_nitrogen_gN_m2` object data of the leaves until the next `advanceTime()`: plug-ins reading it in between (such as `LeafOptics`) saw no value, or the value from before the initialization (0 if the plant had already grown with the nitrogen model enabled).
- **Behavior change:** In the nitrogen model, leaves still expanding are no longer limited by `NitrogenParameters::max_N_accumulation_rate`, which now applies to mature leaves only. An expanding leaf asks for all the nitrogen it needs to reach its target on its current area, from the available pool and then by remobilization from mature leaves. Previously, new leaves were diluted by their own growth and stayed far below the target for a week or more after they finished expanding, however plentiful the supply (for example, about 0.1 g N/m^2 against a 1.5 g N/m^2 target in a bean canopy given 20 g N), and setting the rate to 0 no longer stops uptake by expanding leaves.
- Corrected the photosynthesis example of the nitrogen model documentation, which had no effect because it scaled the deprecated `FarquharModelCoefficients::Vcmax` and `Jmax` fields that are ignored when the coefficients come from the setters or the species library.

## Photosynthesis
- Added leaf nitrogen scaling of photosynthetic capacities (`PhotosynthesisModel::enableLeafNitrogenScaling()`, `LeafNitrogenPhotosynthesisScaling`): the Farquhar or C4 Vcmax, Jmax, Rd and TPU (and C4 Vpmax and Vpr) at 25 C of each leaf are scaled by its nitrogen per area above a structural amount, relative to that of the leaves the base coefficients describe. Leaf nitrogen is read from `leaf_nitrogen_gN_m2` primitive data or the parent object's object data, which the PlantArchitecture nitrogen model writes. The new optional output primitive data `Vcmax25`, `Jmax25` and (C4 model) `Vpmax25` give the capacities at 25 C each primitive was evaluated with.
- Fixed the Farquhar model lowering net photosynthesis by up to about 0.25 umol/m^2/s (about 0.37 with TPU limitation) where two of its limiting rates are nearly equal and below about 10 umol/m^2/s, as in dim light or in leaves of low capacity; a leaf with no capacity got a negative net photosynthesis even with no respiration. The smoothing between the limiting rates now narrows in proportion to the rates.

## Utilities
- `utilities/run_tests.sh --visbuildonly`, which every CI workflow uses, now runs the visualizer tests in the new `no_opengl` doctest test suite instead of skipping the visualizer test executable entirely, so tests that create no OpenGL context run in CI. While they run it sets `HELIOS_FORBID_OPENGL=1`, which makes the `Visualizer` constructor raise an error, so a test placed in that suite that does construct a `Visualizer` fails with a clear message.

## Physics Engine
- `PhysicsEngine` can load MJCF and URDF models with `addModelFile()`, drive their joints with `addPositionServo()`, and attach Context geometry to their bodies with `bindObjectToBody()`.
- Links with the joint type `PHYSICS_JOINT_DETACHABLE` can be released mid-simulation with `PhysicsEngine::detachLink()` for cutting a branch or picking a fruit, separately in each simulation instance. `splitTubesAtLink()` keeps the Context geometry from stretching across the break.
- `PhysicsEngine::updateContextGeometry()` moves the transformation matrix of each bound object with its primitives, so that a moved `Cone`, `Sphere` or `Tube` keeps the nodes and shared-vertex topology of where it is (e.g., for camera flux smoothing in the radiation model) rather than of its rest pose.
- Added `PhysicsEngine::getDetachableLinkLoad()`, which gives the force holding a detachable link, for modeling connections that fail under load.
- Added `PhysicsEngine::setContextUpdateTolerance()`, which leaves motion too small to see out of `updateContextGeometry()`.
- Added `PlantPhysicsParameters::rigid_leaves`, which welds petioles and leaves to what they grow from, so that a plant in leaf can be simulated faster when leaves matter only to what a camera sees.
- Added `PlantPhysicsParameters::flexible_links`, which keeps chosen internodes flexible while `rigid_internodes` makes the rest rigid.
- Added `addPlantToPhysicsEngine()`, available when `plantarchitecture` is also in the project's plug-ins, which simulates plants built by the plant architecture plug-in so they deflect under gravity and contact.
- Added `PhysicsEngineParameters::merge_welded_links`, on by default, which simulates each welded link as part of the body of the nearest link above it that can move, or of the static world, with its mass and inertia added to it. The motion is the same, and plants with rigid wood simulate about 10x faster: a mature tall-spindle apple wall went from 4.4 to 0.42 ms per step. `PhysicsEngine::hasOwnBody()` tells whether a link kept a body of its own, `getLinkBodyID()` gives the body that carries it, and `getGeomLink()` the link of a collision shape. `ContactSensor` now tells partners apart by collision shape rather than by body.
- Added `PhysicsEngineParameters::memory_arena_megabytes` to set the size of each instance's MuJoCo memory arena. The automatic size (512 MB with articulation collisions) is committed in full for every instance, which exhausted the commit limit on Windows for a training run with 24 instances of a mature apple wall although each used 0.3 MB.
- Added `PhysicsEngine::setDetachForce()`, which releases a detachable link by itself when the load holding it passes a force, checked after every physics step.
- Added `PhysicsEngine::setResetPose()`, which makes the pose of a settled instance the one every instance is reset to.
- Added `PhysicsEngine::getDisplayBodyPoses()` and `showDisplayBodyPoses()`, which record the poses of the bodies that move Context geometry and show them again, for drawing movies after a run.
- Added `findPlantLinksInBox()`, `findBearingInternode()` and `findSupportingInternodes()`, which choose organs of a plant and the wood that carries them, and `NearestPlantOrgan`.
- Added `PlantPhysicsParameters::stiffness_scaled_links` and `stiffness_scales`, which scale chosen plant joints' stiffness, damping and armature, so that a flexible internode can stand for the welded internodes it carries.
- Added `PhysicsEngineParameters::ground_friction` and `ground_rolling_friction`; without them the ground is frictionless when articulation collisions are enabled, so a fallen link slides or rolls on indefinitely.
- Added `PhysicsEngine::getLinkPointPosition()` and a `NearestPlantOrgan::find()` that takes a simulation, which follow a plant's links where they are now rather than in their rest pose.
- Added `PhysicsEngineParameters::soft_contact_radius` (with its stiffness, damping and force cap) and `PhysicsEngine::getSoftContactForce()`: wood thinner than the radius makes soft, force-capped contact with robots instead of rigid contact.
- Added `PhysicsLink::rupture_moment` and `PlantPhysicsParameters::modulus_of_rupture`: a ball joint whose elastic moment passes its rupture moment breaks and hangs limp, separately in each simulation instance, until the instance is reset.

## Robotics
- Added `samples/robotics_apple_harvest`, a reinforcement learning environment for picking apples, with a Python interface for Stable-Baselines3 and a camera on the robot's wrist, and examples of training from state and from images. Each tree settles under gravity for 20 s when it is built, so that it starts every episode at rest.
- Added the C++ side of a robot task framework: `RobotComponent` and `RobotAction`, the interfaces of parts that act at every physics step and of commands given each control step; `ControlLoop`, which runs the physics steps of a control step with its components and ends it early when a link is released by load, a cup's seal breaks or a protective stop trips; and `ParallelRobotSimulations`, which holds scene variants and their copies and steps them together on a pool of threads.
- `VacuumCup`, `ProtectiveStop` and `ToolVelocityAction` are components, `ContactSensor` and `ProtectiveStop` measure contact on a robot and stop it when the force passes a limit, and `VacuumCupGripAction`, `JointPositionAction` and `JointVelocityAction` command a cup and a robot's joints.
- Added `RobotCamera`, available when `visualizer` is also in the project's plug-ins, which renders an instance from a fixed camera or one mounted on a body, with color, depth, and the primitive and object seen in each pixel.
- Added `FruitHarvestTask`, available when `plantarchitecture` is also in the project's plug-ins: the apple harvest of `samples/robotics_apple_harvest` as a task in the plug-in, configured through `FruitHarvestTaskParameters` (plant model and age, wood and fruit properties, reachable heights, candidate fruit, vacuum cup, forces to detach, protective stop, control rate, episode length and start). It holds several trees and parallel copies of each, and resets, steps, observes and rewards all copies in one call through arrays with one row per copy, with named outcomes and an episode record. With `visualizer` it adds a wrist camera (images, and what fraction shows the target fruit, other fruit, leaves and wood) and movie cameras that draw recorded poses; with `radiation` and `leafoptics`, radiation movie cameras in sunlight with the row and neighboring rows repeated through periodic boundaries. The sample is now a C interface to it.
- Added `BaseVelocityAction`, which drives a mobile base on planar joints from forward, sideways and turn-rate commands in the base's own frame.
- Added `ParallelGripper` and `ParallelGripperAction`: a two-finger gripper that grasps a fruit centred between its fingers, closes its servo-driven fingers on it, and holds it with springs until the load passes its slip limits.

# [1.3.100] 2026-12-03

🚨+ NEW PLUG-IN + 🚨
- Added the `simplecanopy` plug-in, which computes per-plant absorbed direct and diffuse radiation and sunlit/shaded leaf fractions from a rectangular-prism or ellipsoidal envelope fit to each plant (`SimpleCanopyModel::fitCrownEnvelopes()`), using path-length distributions instead of ray tracing individual leaves. Crowns can be treated in isolation or with shading between crowns (`SamplingMode::CANOPY_WIDE`), with optional periodic lateral boundaries (`LateralBC::PERIODIC`). Envelopes are sized from trimmed leaf-position percentiles, or optionally by matching the leaf-position variance of a uniformly filled envelope (`SimpleCanopyModel::setEnvelopeSizing()`), and plants whose foliage intermingles, such as the plants of a row, can share one envelope (`SimpleCanopyModel::fitGroupEnvelopes()`). Leaf scattering is represented with spectral invariants, using a recollision probability computed for each crown from the envelopes, and soil reflection with one bounce (`SimpleCanopyModel::setBand()`, canopy-wide mode only), and the sky is isotropic. Sunlit and shaded proxy leaf primitives (`SimpleCanopyModel::createProxyLeaves()`, `SimpleCanopyModel::runLongwave()`) let the boundary-layer conductance, stomatal conductance, energy balance and photosynthesis plug-ins compute each plant's photosynthesis, transpiration and leaf temperature (`SimpleCanopyModel::getPlantLeafExchange()`). Plants can stand on uneven terrain given as a mesh (`SimpleCanopyModel::setTerrain()`), which shades crowns, hides the sky below their local horizon and reflects radiation from its own surface.

## Core
- **Behavior change:** `Context::loadOBJ()` reads the "Ks", "Ns" and "illum" lines of a model's .mtl file as a specular surface layer, setting the material data "specular_n" and "specular_roughness" that the `Visualizer` and the radiation plug-in's specular surface layer use, by Blender's conventions (Ks 0.5 gives a refractive index of 1.5, Ns 250 a GGX roughness of 0.25, and Ks 0 or illum 0 or 1 no highlight). Models exported from Blender, which writes these lines for every material, therefore now reflect specularly in radiation simulations, and `RadiationModel::runBand()` raises an error where such a material reflects less than its layer, as with an emissivity above about 0.96 to 0.98 depending on the roughness; remove the lines or the material data to load a model as before. A malformed Ks, Ns or illum line now raises an error.
- `Context::writeOBJ()` writes "Ks" and "Ns" lines from a material's "specular_n" and "specular_roughness" data, so that it reads back with the same specular layer, and writes neither for a material without them, instead of "Ks 0.0 0.0 0.0" for every material.
- The Helios repository now has an `AGENTS.md` at its root that directs AI coding agents working anywhere in the repository to the Helios API conventions and pitfalls in `utilities/agents/helios_agent_guide.md`. Projects created under `utilities/.scratch/` now also get the generated `AGENTS.md` and `CLAUDE.md` files, as projects under `projects/` already did.

## Boundary-Layer Conductance
- Added `BLConductanceModel::getLeafEllipse()`, which gives the equivalent leaf ellipse the "Graefe" model takes for a leaf, so that a primitive standing in for many leaves can be given their dimensions through primitive data "leaf_length" and "leaf_width".

## Energy Balance
- The canopy airspace model (`EnergyBalanceModel::enableCanopyAirspaceModel()`) now reads optional primitive data "represented_leaf_area", so that a primitive standing in for many leaves exchanges heat and water vapor with the canopy air as the leaf area it represents rather than as its own surface area. Added `EnergyBalanceModel::setCanopyAirspaceGroundHeight()` to give the ground height when there are no ground primitives and the lowest canopy primitive is above the ground.
- Fixed the canopy airspace model measuring within-canopy wind speed and layer heights from the lowest canopy primitive while the canopy height is measured from the ground. For a canopy whose lowest leaves are above the ground, such as a tree canopy, every leaf received the wind speed of a point lower in the canopy by the height of the lowest leaf above the ground, under-predicting boundary-layer conductance. Heights are now measured from the mean height of the ground primitives when they are given.

## LiDAR
- Fixed `LiDARcloud::gapfillMisses()` and `LiDARcloud::calculateLeafArea()` rejecting real multi-return scans that carry exact per-pulse timestamps as if their timestamps had been rounded. The returns of each pulse had to point the same way from the scan origin to within a quarter of the raster step, but the returns of a real pulse lie on a line that passes a few millimeters from that point, so on a fine raster half or more of the multi-return pulses of a RIEGL scan failed and both methods raised an error blaming 32-bit timestamps. Directions now count as different only when they are farther apart than both a quarter of the raster step and the angle 5 mm subtends at the pulse's nearest return.
- Fixed `LiDARcloud::gapfillMisses()` synthesizing a miss that was never fired at one end of many columns of a fine raster scanned at close range. Each column's rows are anchored from the beam angle of its returns, which a real beam's few-millimeter emission offset shifts by up to about a raster step for near returns, so a column could be placed one row off: its end return fell outside the raster and the cell at its other end was filled with a miss, up to one miss per column. A column whose returns all fit inside the raster one row away is now placed there.
- Fixed `LiDARcloud::gapfillMisses()` losing precision in the pulse clock it fits to a static scan's timestamps when they are seconds since an epoch, so that the timestamps of its gap-filled misses could be off by a small, platform-dependent amount. A scan whose returns all share one timestamp now gets a pulse period of exactly zero, and the chunked leaf-area inversion refuses it with the same error on every platform.
- `LiDARcloud::calculateLeafArea()` no longer replaces a voxel's leaf area density above 5 with the linear approximation (1-P)/(dr G), which read dense voxels at a fraction of their Beer's-law value (a solution of 8 came back as 2.6). The per-voxel equation is now solved by Newton's method from the mean-path value, which always converges because the equation is decreasing and convex; the secant solver it replaces could stall in dense voxels and fall back to the same linear value. A voxel whose transmission is below 1/(2N+2) for its N beams, including one that stopped every beam, is solved at that floor (Pimont et al. 2018). Dense voxels now read higher: on synthetic canopies at 0.25 m, the voxels this affected held 18-40% of the leaf area and moved from 0.5-0.8 to 0.7-1.1 of the truth.
- `LiDARcloud::calculateLeafArea()` subtracts the finite-sample (convexity) bias of the Beer's-law inversion, following Pimont et al. (2018): half the second derivative of the solution with respect to the intercepted fraction, times that fraction's sampling variance. For equal path lengths this is their Eq. 25, and it applies to unequal path lengths without their second-order approximation (Eq. 27). In simulated random media at optical depths up to 2, the uncorrected solution read 2-7% high in voxels crossed by 30-100 beams; corrected, it was within 1% at 100 beams and within 2.5% at 30. With a few hundred beams or more the correction is below 1%. It over-corrects below about ten beams, and in a very dense voxel crossed by few beams, where most estimates fall at the floor, it lowers an estimate that already reads low. A voxel that stopped every beam takes their I = 1 value, log(2N+2)/(dr G).
- Added a chunked leaf-area inversion, `LiDARcloud::beginLeafArea()`, `addLeafAreaChunk()`, `endLeafAreaScan()`, `finishLeafArea()` and `cancelLeafArea()`, which takes each scan's returns a chunk at a time without storing them in the point cloud and writes the same per-voxel results as `calculateLeafArea()`. Its memory is that of the voxel grid plus one chunk, so a scan too large to store can be inverted. It supports everything the whole-cloud inversion does: G(theta) from the triangulation, as one value or per voxel; blocks of the grid; multi-return pulses, recorded and gap-filled misses, returns inferred from `target_count`, and moving-platform scans.
- Added `LiDARcloud::gapfillMissesStreamed()`, which gap-fills a scan whose returns are read through a callback (`LiDARcloud::ScanReturnSource`) instead of being stored in the point cloud, and gives the scan the same misses `gapfillMisses()` would. The scan is read in blocks, several times over, in memory that does not grow with the number of returns.
- Added `LiDARcloud::getVirtualMisses()` and `setVirtualMisses()`, which read a scan's gap-filled misses as a compact record (`LiDARcloud::VirtualMissData`: the raster cells that returned nothing, the fitted angular model and the pulse clock) and attach it to a scan again without the scan's returns, so a gap-fill result can be saved and restored. `getVirtualMissRange()` computes the positions, times, raster cells and origins of any range of a scan's misses, and `getVirtualMissCount()` now also takes a scan.
- Fixed `LiDARcloud::calculateLeafArea()` reading too little leaf area in a voxel entered by more than 2^24 (16.8 million) beams of one scan on one thread, which a single-threaded run (a build without OpenMP, for example) reaches first. The beam count was kept in single precision and stopped there while the transmitted beams went on being counted, so the transmitted fraction came out too high: a voxel with 2 million returns and 16 million transmitted beams read 60% low. The per-voxel sums are now double precision. Other results change by rounding only, about as much as they already differed between runs on different numbers of threads: up to a few parts in a thousand in a voxel that intercepts almost nothing, where the intercepted fraction is a small difference of two large sums, and far less elsewhere.
- `LiDARcloud::calculateLeafArea()` now raises an error when several of a scan's gap-filled misses share a timestamp. Each miss is a pulse of its own, but returns and misses are grouped into beams by shared timestamp, so such misses were counted as one transmitted beam and the leaf area came out too high. This happens when the pulse clock the misses were stamped with does not give every raster cell its own time, as with a miss record attached by `setVirtualMisses()` whose column period is shorter than a column of pulses.
- Added `LiDARcloud::triangulateHitPointsStreamed()`, which triangulates scans whose returns are read through callbacks (`LiDARcloud::ScanReturnSource`, one per scan) instead of being stored in the point cloud. It gives each voxel the same leaf-angle sums as `triangulateHitPoints()` on a cloud that stores every return, so `beginLeafArea()` can take G(theta) from a triangulation of scans that are never stored. It needs about 190 bytes per triangulated return (the returns inside the grid), where storing those returns and triangulating them with a sink needs about 250, and it does not keep the mesh unless a sink is set.
- `LiDARcloud::triangulateHitPoints()` and `triangulateHitPointsStreamed()` now raise an error before triangulating when a scan's Delaunay tessellation would need more memory than a limit, instead of exhausting the machine's memory part-way through; the error names the scan and the amounts, and the previous triangulation is left in place. The limit defaults to four fifths of the machine's physical memory and is set with `setMaxTriangulationMemory()` (0 removes it); `estimateTriangulationMemory()` gives the estimate for a number of returns. Running out of memory inside the tessellation is also now an error, where it was treated as a scan that could not be triangulated and the scan was left out of the mesh.
- Fixed `LiDARcloud::triangulateHitPoints()` building a wrong mesh when returns of a scan lay in exactly the same direction from the scanner, as the returns of one pulse can when the overload with a scalar-field filter triangulates every return of multi-return data. Removing the repeated directions moved every later triangle vertex onto another hit point, so almost every triangle was then dropped as too long (142 kept in a synthetic two-return scan where 366,135 are kept now) and G(theta) came from the few that were left. Of the returns in one direction the first stored is now the one kept, and removing them no longer takes time quadratic in their number.
- Fixed a cancelled `LiDARcloud::triangulateHitPoints()` (see `setCancelFlag()`) leaving the point cloud marked as triangulated when an earlier run had finished. A following `calculateLeafArea()` or `beginLeafArea()` that takes G(theta) from the triangulation then ran with no mesh instead of raising the error that asks for a triangulation.
- Fixed `LiDARcloud::triangulateHitPoints()` leaving a whole scan out of the triangulation, with no error, when one of the scan's returns inside the grid lay at the scan origin or had a position that was not a number (a grid that holds the scanner can contain such returns). The return has no direction from the scanner, the scan's Delaunay tessellation failed on it, and a failed tessellation was only reported on the screen. Such a return now raises an error that names it, as does any other failure of a scan's tessellation.
- The overload of `LiDARcloud::triangulateHitPoints()` with a scalar-field filter now raises an error when its comparator is not "<", ">" or "=". Any other comparator, ">=" for example, was accepted and filtered nothing, so every return was triangulated.
- Fixed `LiDARcloud::triangulateHitPoints()` failing to remove repeated directions among returns within about a degree of straight up from the scanner in multi-return data. Single-precision zenith angles there can differ by less than the 1e-9 the removal treated as equal, which made its ordering inconsistent, so returns in the same direction could be left in and the scan's tessellation then failed.
- Fixed `LiDARcloud::triangulateHitPoints()` misjudging whether a scan's returns straddle azimuth 0 when more than 16.7 million of the scan's triangulated returns lay in the first or the last quarter turn. The count of those returns stopped at 2^24, so the scan could be triangulated with the 0 / 2 pi cut running through its returns, losing the triangles that cross it.
- `LiDARcloud::deleteHitPoints()` now releases the memory of the hit points and their scalar data when it leaves the point cloud empty. The memory, about 60 bytes per return, previously stayed allocated until the cloud was destroyed.
- Added `LiDARcloud::enableLeafAreaChannels()`, which makes a leaf-area inversion (whole grid, block or chunked) also invert, in the same pass over the beams, every beam's first return, every return of a labeled subset of pulses, and that subset's first returns, each at G(theta) = 1, read with `getLeafAreaChannelExtinction()`, `getLeafAreaChannelBeamCount()` and `getLeafAreaChannelMeanPathLength()`. With the subset being pulses whose ray meets a surface beyond the grid, these give the footprint-dilation factor that corrects equal weighting's multi-return bias where nothing lies behind the canopy, for much less than the cost of four separate inversions.

## Plant Architecture
- Fixed `InflorescenceParameters::inflorescence_maturity_period` having no effect on axillary floral buds, so that on species whose flowers are all axillary, such as the "bean" model, setting it changed nothing and fruit kept growing on the plant-level fruit maturity period. It now applies to axillary and terminal buds alike, each bud taking the value of its own phytomer when it sets fruit, and it is saved by `writePlantStructureXML()`. The "maize" ear, an axillary bud, keeps its 58-day grain fill rather than taking the tassel's 6-day period.
- Fixed the "apple", "pistachio" and "walnut" models' trunks bending over when built tall, as the olive trunk did before 1.3.99. Nothing held the trunk's random curvature in check, so with `trunk_height` set to 3 m the trunk leaned up to 45 degrees from base to top and its top could come out at under two thirds of the requested height (a 2 m apple trunk as low as about 1.6 m). The trunks now have a gravitropic curvature that keeps their lean within about 12 degrees, and trunks of the default height are also slightly straighter.
- Fixed flowers and fruit running past the base of their peduncle when a shoot type with one petiole per internode had many flowers per peduncle, which the library "pistachio" model does (16 fruit with `flower_offset` 0.08). The limit on `InflorescenceParameters::flower_offset` assumed flowers set in pairs, but with one petiole per internode they are strung in single file and reach twice as far from the tip. A Debug build aborted with an assertion in `PlantArchitecture::interpolateTube()` once the pistachio fruited, and a Release build stacked the overflowing flowers and fruit at the peduncle base, both when growing and when reading a plant from XML. The offset is now limited so the outermost flower lands no further back than the peduncle base, which spaces pistachio fruit slightly closer together.
- Added `ShootParameters::terminal_inflorescence_follows_phenology`, which lets the terminal inflorescence of a grass (the panicle, spike or tassel formed when a shoot reaches `max_nodes`) wait for the phenological thresholds instead of appearing in the same time step as the last phytomer, so that there can be a delay between the last leaf and heading. With it set, the bud is created active and its first reproductive stage (for "sorghum", fruit set) comes after the threshold set by `setPlantPhenologicalThresholds()`, spread across tillers by the flowering duration of `setPlantPhenologicalSpread()`. It is off by default, and no library model sets it.

## Radiation
- Fixed the Vulkan backend returning wrong results, or crashing, on GPUs without float atomic add (`shaderBufferFloat32AtomicAdd`), such as Intel integrated graphics on Windows (issue #112). The ray-tracing shaders accumulated energy with float atomics regardless of whether the device supported them, so such a device reported a small fraction of the correct fluxes (or zero) with no error, or the driver crashed. These devices now use shader variants that add with compare-and-swap and give the same results.
- The Vulkan backend now raises an error naming the device when it supports fewer than the 5 bound descriptor sets the radiation shaders need (`maxBoundDescriptorSets`), instead of crashing in the first launch. SwiftShader, which supports 4, is such a device.
- Fixed the Vulkan backend failing to create a device on macOS with any Vulkan driver other than MoltenVK (e.g. SwiftShader), because it always requested the MoltenVK-only `VK_KHR_portability_subset` extension.

## Visualizer
- **Behavior change:** the specular highlight is a GGX microfacet lobe with Fresnel reflectance, set by the new `Visualizer::PhongMaterial` fields `specular_roughness` (GGX roughness, default 0.25) and `specular_n` (refractive index, default 1.5; 1 removes the highlight), which replace the Blinn-Phong `specular` and `shininess`. A smoother surface now gives a smaller, brighter highlight, every surface reflects more at grazing angles, and the unlit back of a surface seen from behind has none; the default appearance changes slightly. Code using the removed fields no longer compiles, and a brace-initialized `PhongMaterial{ambient, diffuse, specular, shininess}` now takes the shininess as a refractive index and raises an error (a shininess k corresponds to a roughness of about sqrt(2/(k+2))).
- Per-material highlights are set with the material data "specular_roughness" and "specular_n", the same data as the radiation plug-in's specular surface layer, so a render previews what a radiation camera shows. The material data "phong_specular" and "phong_shininess" are no longer supported and raise an error when the geometry is built; "phong_ambient" and "phong_diffuse" are unchanged.

# [1.3.99] 2026-11-25

## Core
- Fixed `Context::setObjectData()` with a vector of values for one object not counting the label, so the label was missing from `Context::listAllObjectDataLabels()` although the object held the data.
- Fixed `Context::setPrimitiveData()` with a vector of values for one primitive storing the values in their own type when the label already held data of another numeric type, although the warning said they would be cast. Reading the data back in the registered type raised an error.

## Plant Architecture
- Fixed `LeafPrototype::longitudinal_curvature` stretching a curled leaf blade along its length instead of bending it, so the blade came out too long and its texture was drawn stretched toward the tip. The parameter is now the angle in radians the blade turns through from base to tip, and the same value curls a blade about `longitudinal_curvature_exponent` + 1 times less than before; multiply values set in your own code or saved in a plant XML file by that factor. The library models' values were multiplied by it, which keeps the look of gently curled leaves, while the most strongly curled (tomato, grapevine, pistachio) now hook further over at the tip.
- A leaf prototype whose shape values (`longitudinal_curvature`, `longitudinal_curvature_exponent`, `lateral_curvature`, `midrib_fold_fraction`, `petiole_roll`, `wave_period`, `wave_amplitude`) are not finite numbers now raises an error, instead of building a blade of NaN vertices or silently treating a NaN exponent as 1.
- Added `PlantArchitecture::setPlantPhenologicalSpread()`, which spreads budbreak, flowering and fruit maturity of a plant over windows of days instead of having every shoot and bud reach them on the same day. The almond models now open their flowers over 8 days, the apple models over 15 days and the grapevine models set fruit over 8 days, so their bloom and fruit set (and the carbohydrate cost of flowers and fruit) no longer fall on one day, and their mean bloom date is a few days later than before.
- Fixed `ShootParameters::vegetative_bud_break_time` being counted from the age of the bud's node rather than from when the bud became active, so a bud on wood older than the break time broke on the first step after dormancy break instead of the break time later. A distribution given to the parameter is also now drawn for each bud, where it was drawn once for each shoot and shared by all of its buds.
- After a dormancy, a shoot's tip now also waits its `ShootParameters::vegetative_bud_break_time` before growing its first new node, so the parameter sets the delay from the end of dormancy to leaf-out. The walnut and eastern redbud models (break times of 3 and 2 days) now leaf out that much later after each dormancy, and the olive model, calibrated while its 30-day value had no effect, now uses 0.
- Fixed the olive model's trunk bending over as it was built taller. The trunk's random curvature was not held in check by any gravitropism, so with `trunk_height` set to 1.5 m about one trunk in three bowed more than 15 degrees somewhere along it and the worst leaned 30 degrees from base to top, with its top up to 0.7 m off to the side. The trunk now has a gravitropic curvature that keeps its lean within about 12 degrees, and olive trees built with the default 0.6 m trunk are also slightly straighter.
- Fixed `PlantArchitecture::duplicatePlantInstance()` not copying where the source plant was in its season. The copy came back with every floral bud's clock restarted and no flowers or fruit, with leaves regrown on shoots that had shed them or not yet leafed out, and with the trunk girth it was planted with. It now copies the dormancy and growth state, own parameters and girth of every shoot, the age, dormancy and leaves of every phytomer, and the state and clocks of every bud, rebuilding flowers and fruit at the size the source's had reached.
- Corrected the phenology table in the Plant Architecture documentation, which gave the "almond" and "almond_independence" models a dormancy break of 165 days and senescence at 200 days instead of 90 and 275, listed a flower-opening stage for "pistachio", which has none, and gave "walnut" a maximum age of 1095 days instead of 1460. Added the eight library models it was missing.
- Fixed the carbohydrate model slowing a carbon-limited shoot's phyllochron as if every shoot type had a minimum phyllochron of 3 days, instead of using the shoot type's `phyllochron_min`. A shoot type with a shorter phyllochron was slowed too much (three times too much at 1 day), and one with a longer phyllochron was not slowed until its carbon fell much lower. This changes the growth of plants grown with the carbohydrate model enabled.
- Fixed peduncles drawing black for any shoot type that did not set `PhytomerParameters::peduncle.color`, including the almond, apple and walnut models. The default peduncle color is now forest green, the same as the default petiole color.
- Fixed `PlantArchitecture::setGeometryUpdateScheduling()` ignoring its `force_update_on_collision` argument, so the Context geometry was always updated when collision avoidance acted.
- Added `PlantArchitecture::setLeafDroop()` and `doesLeafDroop()`, which turn the self-weight droop of one leaf on or off. A leaf placed with `setPetioleLeafGeometry()` or rebuilt by `setPetioleLeafCount()` can now droop exactly as a grown leaf of the same size and orientation does, rather than keeping its rest shape. The setting is saved by `writePlantStructureXML()`.
- Added `PlantArchitecture::setLeafMidrib()`, `getLeafMidrib()`, `clearLeafMidrib()` and `hasLeafMidrib()`, which lay a generic leaf blade along a prescribed midrib polyline, with its twist given as a roll or as a surface normal at each point, and read a blade's midrib back. This lets a blade that rises, arches and hangs, or twists, be fitted to a measured midrib while keeping its outline, cross-section, object and primitives. The midrib's length sets the blade's length, and the midrib is saved by `writePlantStructureXML()`.
- Fixed a drooping leaf whose petiole meets it inside its outline (a negative `LeafPrototype::leaf_offset`, as for a cordate blade with basal lobes behind the joint) being clamped at the rear edge of its lobes. It swung down about that edge, so the point where its petiole meets it dropped below the petiole tip and left the petiole ending in the air, by 7% of the blade's length at a flexibility of 5, and the lobes stayed rigid. Such a leaf is now held at the joint: the blade ahead of it and the lobes behind it each droop under their own weight. `deformLeafLattice()` takes where the petiole meets the blade as a new last argument, since a leaf object's frame has its origin at its first kept vertex rather than at the joint. A leaf attached at its rear edge droops exactly as before, and no library model has a flexible leaf attached inside its outline, so no library model changes.
- `PlantJointPose` has two new fields, `bend_degrees` and `bend_lateral_degrees`, which bend a petiole joint (`PLANT_JOINT_PETIOLE`) smoothly along its length, in its pitch plane and sideways, as part of an ordinary resettable pose: the angle between the petiole's base and tip directions changes by the bend, with no kink. A petiole needs at least two segments to be bent. Added `PlantArchitecture::setPetioleTipPosition()`, which bends and lengthens a petiole so that its tip reaches a given point, keeping the joint's pitch, yaw and roll.

## LiDAR
- `LiDARcloud::getHitBoundingBox()` and `getGridBoundingBox()` now raise an error when the point cloud has no hit points or no grid cells. With messages disabled they returned the inverted box (1e6, -1e6) of an empty search, and with messages enabled they printed a warning and left the outputs unchanged. As a result, `LiDARcloud::syntheticScan()` with `scan_grid_only` set and no grid now raises an error instead of scanning against that inverted box.
- `LiDARcloud::triangulateHitPoints()` and the methods that add hits, the grid or triangles to a Visualizer now skip an empty point cloud whether or not messages are enabled; the early return used to be taken only when messages were enabled.
- `LiDARcloud::syntheticScan()` now prints a warning when a scan in `RETURN_MODE_MULTI` has `maxReturns` set to anything other than 1. That mode reports every detected return and ignores the cap, so `setScanMaxReturns()` on a multi-return scan used to do nothing without saying so. To model an instrument that records up to N echoes per pulse, use `RETURN_MODE_SINGLE` with `setScanMaxReturns(N)` and `SINGLE_RETURN_FIRST`.

## Aerial LiDAR
- Errors in `AerialLiDARcloud` (for example a malformed XML file passed to `loadXML()`, an out-of-range hit or grid cell index, or a bad scan in `syntheticScan()`) now raise an exception instead of printing to standard error and ending the program.
- Fixed `AerialLiDARcloud::getHitBoundingBox()` returning an inverted box of ±1e6 for a point cloud with no hits when messages were disabled; it now raises an error whatever the message setting. `addHitsToVisualizer()` and `addGridToVisualizer()` now return without adding anything when there are no scans whatever the message setting, instead of only when messages were enabled.
- Fixed `AerialLiDARcloud::loadXML()` accepting a scan cone angle greater than 90 degrees. The angle was compared with 90 after its conversion to radians, so no angle under about 5,000 degrees was rejected.

## Radiation
- Radiation cameras on the Vulkan and OptiX 8 backends are now rendered in tiles of at most 2^26 rays (pixels times antialiasing samples), the same limit as their direct and diffuse launches, instead of 2^30. A large camera with many samples could otherwise run long enough in one dispatch to trip the display driver's watchdog and lose the device. The image noise of such a camera changes, since each tile draws its own random seed.
- On the Vulkan backend, a failed submission of a buffer upload, download or clear to the GPU now raises an error naming the failure, instead of being reported as a time-out five seconds later, and the time a transfer may take before it is treated as hung is raised from five seconds to ten minutes, so that a large buffer on a slow or software Vulkan device no longer fails.
- The OptiX 8 backend of the radiation model no longer keeps copies on the GPU of the primitive vertices, UUIDs, object IDs and solid fractions that its ray-tracing programs never read, saving about 48 bytes of GPU memory per triangle (about 0.5 GB per 10 million triangles) and 60 per patch.
- A failed OptiX call in the OptiX 6 backend of the radiation model now raises an error naming the OptiX error, instead of printing it and ending the program.
- Fixed diffuse and scattering launches in periodic domains (`RadiationModel::enforcePeriodicBoundary()`) taking longer than necessary on all ray-tracing backends. Rounding occasionally launched a diffuse ray exactly in the plane of its primitive, and such a ray from flat ground never hit anything or left the domain, so it was traced through every periodic wrap up to the limit before being discarded while the rest of the launch waited for it. Diffuse rays now always leave their primitive at an angle of at least about 0.06 degrees; fluxes are unchanged.
- Fixed rays reaching a corner of a periodic domain (`RadiationModel::enforcePeriodicBoundary("xy")`) being lost on the OptiX 6 and Vulkan backends. A ray that reached a y boundary within 10 micrometres of an x boundary was wrapped in x instead of y, and was then wrapped back and forth until it reached the wrap limit and was treated as blocked, so surfaces whose rays pass near the domain corners received too little direct, diffuse and scattered radiation, and camera rays crossing the boundary at a corner saw nothing. A small patch at the centre of a square periodic domain lit along its diagonal received half the direct radiation it should. Rays are now wrapped across the face they reached, as on the OptiX 8 backend.

## Collision Detection
- Fixed GPU ray casts (`CollisionDetection::castRays()` and `castRaysSoA()` on batches of 1M rays or more against 500 or more primitives, as in large LiDAR synthetic scans) missing hits for rays parallel to an axis that run along or just inside a face of a bounding box or voxel. A ray a distance d inside a face could not hit anything farther than d × 10^8 along it, and a ray lying on a face was culled, so GPU and CPU builds returned different hits for the same rays. The GPU now treats such rays as the CPU does since 1.3.97.
- CPU ray casts in `CollisionDetection` now raise an error if a BVH traversal fills its node stack, as the GPU path does, instead of silently skipping the rest of the subtree and missing its primitives. This cannot happen for a BVH built by `CollisionDetection`.

## Energy Balance
- Fixed the GPU solver of `EnergyBalanceModel::run()` printing one "Energy balance did not converge" line per primitive, even with messages disabled. Like the CPU solver, it now prints one line giving the number of primitives that did not converge, and only when messages are enabled.
- A failed CUDA call in the GPU solver of `EnergyBalanceModel::run()` now raises an error instead of printing to standard error and ending the program.

## Canopy Generator
- Fixed `CanopyGenerator::loadXML()` reading only the first `<canopygenerator>` block of a file, so the canopies in any later block were silently not built.

## Photosynthesis
- Fixed the empirical photosynthesis model giving a net photosynthesis of NaN for a leaf below 273 K, where its dark respiration rate R sqrt(T - 273) exp(-E_R/T) is not defined; the respiration rate is now taken as zero at or below 273 K. Fixed the same model giving 0 instead of the (negative) dark respiration rate for a leaf in the dark with closed stomata. The model is now solved exactly instead of iteratively, which changes its results slightly (within the old iteration's tolerance) and means it can no longer fail to converge.
- `PhotosynthesisModel::run()` now raises an error when coefficients assigned to a primitive's material cannot be read, e.g., a value stored with the wrong type or a Farquhar coefficient set without its temperature-response values. Such coefficients were silently replaced by the default coefficients.

## Stomatal Conductance
- `StomatalConductanceModel::run()` now raises an error when coefficients assigned to a primitive's material cannot be read, e.g., a value stored with the wrong type. Such coefficients were silently replaced by the default coefficients.

## Solar Position
- Fixed `SolarPosition::calibrateTurbidityFromTimeseries()` overwriting the atmospheric conditions set with `setAtmosphericConditions()`. After a calibration the Context held a pressure of 101325 Pa, a temperature of 300 K, a relative humidity of 0.5 and the last turbidity tried by the solver, and every later flux calculation used them.

## Parameter Optimization
- Fixed Bayesian optimization not writing `ParameterOptimization::write_result_to_file`. The file is now written as for the other algorithms.

## Utilities
- Fixed `utilities/create_project.sh` writing the wrong `#include` into `main.cpp` for the `soiltransport` and `parameteroptimization` plug-ins and an empty `#include ""` for `collisiondetection`, so a new project using any of them did not compile.
- `utilities/create_project.sh` now stops with an error, before creating anything, when given a plug-in name it does not recognize. It used to print a message, leave the plug-in out of the project and report success.
- `utilities/run_tests.sh` now builds and tests the CUDA-only `aeriallidar` and `voxelintersection` plug-ins in a full run when `nvcc` is found or `--requiregpu` is given. They were never built by it before, so a change that broke their compilation went unnoticed.

## Visualizer
- Fixed geometry added in window-normalized coordinates being drawn too dark with the linear-light pipeline enabled (the default): its colors and textures were decoded from sRGB to linear light but never re-encoded, so an sRGB value of 128 was displayed as 55 (GitHub PR #111). This affected the default gradient background, background images, `Visualizer::displayImage()`, the colorbar, bounding-box overlays, the navigation gizmo and any user geometry added with `Visualizer::COORDINATES_WINDOW_NORMALIZED`. **These now appear brighter, in the colors of their source images.** 3D geometry is unchanged.
- Fixed headless `Visualizer::printWindow()` writing past the end of its pixel buffer when the window width was not a multiple of 4, for JPEG output and for PNG output with an opaque background (GitHub PR #111). The captured image came out with skewed color bands, and the process could crash from heap corruption.

# [1.3.98] 2026-11-15

## Core
- Files shipped with Helios and texture images are now found from any working directory when the `HELIOS_BUILD` environment variable is set to the build directory. Before, several plug-ins and image readers opened them relative to the working directory only, so an application not run from the build directory (such as the Python bindings) failed to find them.
- `helios::readPNG()`, `readJPEG()`, `readPNGAlpha()`, `readPNGSingleChannel()`, `PNGHasAlpha()`, `getImageResolutionJPEG()`, `importVectorFromFile()` and `Context::scanXMLForTag()` now locate their file with `helios::resolveFilePath()` (absolute, then the working directory, then `HELIOS_BUILD`). Context textures given by a path relative to the build directory, including those of the WeberPennTree, CanopyGenerator and SoilTransport plug-ins, used to fail to load in the Visualizer and in LiDAR synthetic scans when the program ran elsewhere.
- `helios::resolveProjectFile()` now also looks in the `HELIOS_BUILD` directory after the working directory and the project directory, before raising an error. It is used by `Context::loadTabularTimeseriesData()` and by the LiDAR, aerial LiDAR and parameter optimization plug-ins.
- `Context::generateTexturesFromColormap()` now finds its input texture relative to the `HELIOS_BUILD` directory as well as the working directory. It still writes the generated textures to `lib/images/` under the working directory, which must exist.
- Fixed `Context::calculatePrimitiveDataMean()`, `calculatePrimitiveDataSum()`, `calculatePrimitiveDataAreaWeightedMean()`, `calculatePrimitiveDataAreaWeightedSum()`, `setObjectDataFromPrimitiveDataMean()`, `sumPrimitiveSurfaceArea()` (and so `calculateAreaIndex()`) and `getObjectArea()` losing precision over large numbers of primitives. The running totals were held in single precision, which stops absorbing values once the total is about 17 million times larger than them, so sums, means and areas over millions of primitives could be visibly wrong.
- Fixed `Context::writeXML()` writing float and double values with only 6 significant digits, so that primitive, object, material and global data, transforms and vertices did not read back to the values that were written (e.g., a time stamp of 1767225600 stored as double came back thousands of seconds off). Floats are now written with 9 significant digits and doubles with 17.
- Fixed `Context::loadXML()` removing the spaces from material labels and from the paths of material textures, normal maps and bump maps. A primitive whose material label contained a space was loaded without its material (black and untextured), and a texture path containing a space failed to load.
- Fixed the `Context::setPrimitiveData()` overloads that take a vector of UUIDs storing a value in its own type when the label already held data of another numeric type, although the warning said it would be cast. The primitives were left with a type that disagreed with the type registered for the label, so reading the data back in the registered type raised an error. The UUID and data vectors are now also checked to be the same size in every build type, where a mismatch used to read past the end of the data vector in a release build.
- Fixed string data in files written by `Context::writeXML()` not surviving a round trip. A string containing a space was read back as several values, an empty string made the file fail to load, and a string containing `<` or `&` produced a file that could not be parsed. Each string value is now written in double quotes. Unquoted text is still read as values separated by whitespace, so files written by earlier versions load as before.
- Fixed `Context::writeXML()` writing material labels, the paths of textures, normal maps and bump maps, and the labels of primitive, object, global and time series data without escaping XML markup, so that a label or path containing `&`, `<` or a double quote produced a file that `Context::loadXML()` could not parse.
- Fixed `Context::getAllUUIDs()` returning the primitives of an object hidden with `hideObject()`, or omitting those of an object shown again with `showObject()`, until some other change to the geometry.
- Fixed `Context::loadTabularTimeseriesData()` reading an HHMM time earlier than 0100 as an hour (e.g., 0015 as 15:00, which also dropped the row at 1500 as a duplicate), ending the load silently at a blank line, and accepting a day of year or year that is not a number. Loading a long file is also no longer quadratic in its number of rows, which took over half a minute for 80,000 rows.
- `Context::writeXML()` now raises an error when the file cannot be opened or written, where it used to return as if it had succeeded.
- Fixed `Context::seedRandomGenerator()` not discarding a normal value that `Context::randn()` had made before the seed. The normal distribution makes its values in pairs, so the first `randn()` after seeding could return the second value of a pair drawn before it, and a seeded run depended on whether `randn()` had been called an odd number of times before seeding.
- **Behavior change:** Random numbers are now drawn with distributions written out in Helios (`helios::uniform_real_distribution`, `helios::normal_distribution`, `helios::uniform_int_distribution`, `helios::shuffle` and others, in `portable_random.h`) in place of the C++ standard library's, whose results differ between macOS, Linux and Windows. A seeded Context, plant, canopy, scan or optimization now gives the same random sequence on every platform. The sequence for a given seed differs from that of earlier versions, so seeded results change once with this version.
- `Context::writeXML()` for the whole Context now writes every material added with `addMaterial()`, including one that no primitive uses yet, which used to be lost when the file was read back. Writing a chosen set of primitives still writes only the materials they use.
- Added `Context::getPrimitiveDataRevision()`, a counter kept for each primitive data label that advances whenever data with that label is set, changed or removed on any primitive. A plug-in can use it to tell whether primitive data it read has changed, which `Context::getGeometryRevision()` cannot tell it, since that advances with every primitive data written, including the plug-in's own output.
- Added `Context::getSpectralTextureRevision()`, a counter that advances whenever a primitive is given a spectral texture (including as a copy made by `copyPrimitive()`) or a different spectral palette, or has its spectral texture removed.
- `Context::getMaterialRevision()` now also advances when a primitive is given a material with a different two-sided flag or normal map, or moved to or from a material with material data (`assignMaterialToPrimitive()`, `assignMaterialToObject()`), so that a plug-in caching what it reads from materials sees the change. A move to a material that differs only in color or texture still only marks the primitive dirty.
- Fixed `Context::getGlobalDataVersion()` not changing when global data was changed with `incrementGlobalData()`, and giving a label cleared or renamed and then set again a version it had before. A plug-in that compares versions to tell whether global data changed, such as the radiation model for the spectra it reads, could miss the change. Versions are now unique within a Context.
- `Context::setPrimitiveData()` for a list of primitives is faster, which every plug-in that writes its results as primitive data gains from: rewriting a float on each of 1.2 million primitives took 100 to 150 ms and now takes 35 to 60 ms. It looked each primitive up twice, and counted those gaining the data in a loop that was not parallel.
- Fixed `Context::setPrimitiveData()` for a list of primitives that names a primitive that does not exist. It now raises an error naming that UUID before any data is set. It raised an uninformative `_Map_base::at` exception, and left the label in `Context::listAllPrimitiveDataLabels()` although no primitive had the data.
- The Context methods for one type of primitive or object (e.g., `getPatchSize()`, `getTriangleVertex()`, `setTriangleVertices()`, `getVoxelCenter()`, `getTileObjectCenter()`, `getSphereObjectRadius()`, `getBoxObjectSize()`, `appendTubeSegment()`, `setTubeRadii()`, `setTubeNodes()`) now raise an error naming the method and ID when given a UUID or object ID that does not exist or is of another type. These checks were made only in Debug builds, so a Release build crashed instead, and the tube-editing methods and `setTriangleVertices()` crashed in every build when given an object or primitive of the wrong type.
- Fixed `Context::duplicateObjectData()` and `Context::renameObjectData()` not registering the new label's type with the Context, so that `Context::getObjectDataType(label)` reported the label did not exist although the object held the data, and the label could then be given a value of another type on a different object.
- `Context::setObjectData()` for a vector of object IDs now checks in every build type that the IDs and data vectors are the same size, and names both sizes and the label in the error. A Release build used to read past the end of a data vector shorter than the list of IDs.
- Fixed a PNG texture whose file extension is in upper case (`.PNG`) being read as a JPEG and failing to load with a "not JPEG format" error.
- Fixed `helios::annotation::initializeCOCOJson()` with `append` set, and so the annotation writers that append to a COCO JSON file, treating an existing file that could not be parsed as empty and then overwriting it, which discarded every annotation it held. Such a file, or one whose top level is not a JSON object, now raises an error and is left unchanged. An empty file is still treated as absent.
- Fixed `Context::setObjectData()` storing a value in its own type when the label already held data of another numeric type, although the warning said it would be cast. The objects were left with a type that disagreed with the type registered for the label, so reading the data back in the registered type raised an error. All overloads now cast the value to the registered type, as `Context::setPrimitiveData()` does.

## Solar Position
- Fixed the ozone climatology, the extraterrestrial solar spectrum, the atmosphere and thermal atmosphere look-up tables, and the Prague sky model data set being found only when the program ran from the build directory, so that `getOzoneColumn()`, the spectral solar irradiance methods, `calculateSensorAtmosphereSpectra()`, `calculateSensorThermalAtmosphere()` and `enablePragueSkyModel()` raised a file-not-found error elsewhere even with `HELIOS_BUILD` set. The error for a missing Prague data set also named the wrong directory.
- Fixed the sun azimuth being mirrored about the north-south line (east and west swapped) whenever the local solar time computed from the clock time fell outside 0-24 hours, which happens when times are given in UTC far from the prime meridian or in time zones near the date line (e.g., a UTC offset of 0 at Davis, CA gave an eastern sun in the late afternoon). The elevation was not affected. Affects `SolarPosition::getSunAzimuth()`, `getSunDirectionVector()`, `getSunDirectionSpherical()` and everything derived from them.

## Radiation
- Fixed the Vulkan backend finding its SPIR-V shaders only when the program ran from the build directory, so that constructing a `RadiationModel` on the Vulkan backend (the default on macOS) failed elsewhere even with `HELIOS_BUILD` set.
- Spectral class maps given by primitive data "spectral_class_map" and color correction matrix files are now found relative to the `HELIOS_BUILD` directory as well as the working directory, as `Context::addSpectralClassMap()` already did.
- Fixed SIF emission not following changes made between `runBand()` calls to the source position (`setSourcePosition()`), the strength of the source spectrum (`setSourceSpectrumIntegral()`), the geometry, the global data of a source or sky spectrum set by label (`setSourceSpectrum()`, `setDiffuseSpectrum()`), or, with excitation scattering, the radiative properties of the surfaces around the leaves (e.g., their "reflectivity_spectrum" primitive data or the spectra it names). The excitation computed by the first run was reused, so in a time loop the fluorescence kept the sunlit pattern and magnitude of the first time step.
- Fixed `RadiationModel::runBand()` tracing the two-sided flags and "invisibility_flag" that primitives had when the geometry was built after they were changed through "twosided_flag" or "invisibility_flag" primitive data, a material's two-sided flag, or a change of material, while the emission of each primitive followed the new flag. Such a change is now an error until `updateGeometry()` is called again, as a change of normal map already was.
- `RadiationModel::runBand()` now reads the radiative properties of the primitives from the Context only when something they are computed from has changed since the last run (their primitive data, a material, a spectral texture, the global data of a spectrum in use, the geometry, or the model's bands, sources and cameras), instead of on every call. Reading them took most of the time of a run with few rays per primitive: with 1.2 million primitives, a run with 100 direct rays per primitive took 2.7 s and now takes 0.46 s. Source and diffuse fluxes that change between runs do not repeat the reading, unless the sources and the sky have different spectra in the band. Warnings about radiative properties, such as a reflectivity clamped to 1, are now reported when the properties are read rather than on every run.
- The OptiX 8.1 backend now launches direct and diffuse rays with the primitives along the first dimension of each launch. OptiX starts the previous layout, with the primitives along the third dimension, far more slowly when there are few rays per primitive, as in the later scattering iterations. With 1.2 million primitives, a run of one band with 5 scattering iterations took 11.8 s and now takes 9.1 s, and a run with one ray per primitive took 0.43 s and now takes about 0.2 s. Fluxes are unchanged.
- Fixed `RadiationModel::runBand()` failing with an OptiX launch error on the OptiX 8.1 backend when the rays of one launch exceeded the 2^30 that OptiX can hold, which the number of primitives per launch alone did not prevent: for example, 16,900 primitives at 65,536 diffuse rays per primitive, or 65,535 or more primitives at more than 16,384 rays per primitive. Launches are now also split by their number of rays.
- `RadiationModel::updateGeometry()` keeps the class fractions of spectral textures (the share of each class of a class map under a primitive) from one build to the next, as they depend only on the class map and the primitive's (u,v) coordinates. Computing them dominated rebuilding a scene with many primitives with spectral textures, such as the bark and fruit of plants: a rebuild of 1.18 million primitives after a robot arm moved took 150 s, and now takes 7 s.

## LiDAR
- Fixed `LiDARcloud::loadXML()`, the scan data and trajectory files it names, and `LiDARcloud::loadTreeQSM()` finding files only relative to the working directory, so that the XML files shipped with the plug-in (e.g., `plugins/lidar/xml/sphere.xml`) failed to load outside the build directory even with `HELIOS_BUILD` set.
- Fixed `LiDARcloud::syntheticScan()` with `record_misses=true` and `scan_grid_only=false` not recording the misses of pulses that crossed the voxel grid without crossing the bounding box of the scene geometry. Voxels extending past the geometry were missing those transmitted beams, which biased their leaf area high in `calculateLeafArea()`, and a grid much larger than the geometry could be left with no misses at all.
- Fixed `LiDARcloud::calculateSyntheticGtheta()` returning G multiplied by the number of primitives and scans in each voxel, and writing "synthetic_Gtheta" primitive data to the wrong primitives (or raising an out-of-range error).
- Fixed `LiDARcloud::maxPulseFilter()` and `minPulseFilter()` treating returns from different scans that share a time stamp as one pulse, which removed about half of a two-scan synthetic cloud, and leaving the last pulse unfiltered.
- Fixed hit points not being assigned to voxels of a grid added (or hits added, shifted or rotated) after the hits had first been binned, e.g. by an earlier `triangulateHitPoints()`. The triangulation and the leaf area of those voxels came back empty.

## Aerial LiDAR
- `AerialLiDARcloud::loadXML()` now also looks for a scan's data file relative to the `HELIOS_BUILD` directory, and raises an error instead of exiting the program when it is missing. A data file name longer than about 90 characters no longer overflows a fixed-size buffer.

## Weber-Penn Tree
- `WeberPennTree::loadXML()` now finds its file relative to the `HELIOS_BUILD` directory as well as the working directory.

## Canopy Generator
- `CanopyGenerator::loadXML()` now finds its file relative to the `HELIOS_BUILD` directory as well as the working directory.
- Fixed `CanopyGenerator::buildCanopy()` for homogeneous, spherical-crown and conical-crown canopies discarding the per-plant bookkeeping of canopies built earlier with the same generator, so that `getPlantCount()`, `getLeafUUIDs()` and the other per-plant queries were wrong for them. Tomato, strawberry and bean plants also no longer shift the trunk of plants built after them to the wrong plant ID in `getTrunkUUIDs()`.

## Leaf Optics
- Spectral class maps given by primitive data "spectral_class_map" are now found relative to the `HELIOS_BUILD` directory as well as the working directory.

## Project Builder
- Fixed the GUI font and the XML library, weather data and ground and canopy model files named in the inputs XML being found only when the program ran from the build directory; library files that were not found were skipped with a warning.
- Fixed a canopy block's `canopy_model_obj_file` always being reported as missing unless a `ground_model_obj_file` that existed was also given, because the existence check tested the ground model file instead.
- Fixed the Calculation tab using the first variable for every term of an expression and the wrong aggregation for each term, so that an expression of two variables returned a function of the first only.
- Fixed saving the project writing the wrong origin, plant count, spacing, library name and age for canopies, and the wrong settings for objects, after a canopy or object had been added, deleted or renamed, or when their labels were not in alphabetical order in the file.
- Fixed `ProjectBuilder` setting `CameraProperties::FOV_aspect_ratio` for every camera it created, which printed the radiation model's warning that the property is deprecated and ignored. The aspect ratio is now left to be derived from the camera resolution.
## Synthetic Annotation
- `SyntheticAnnotation::addSkyDome()` now accepts a texture file found relative to the `HELIOS_BUILD` directory, as the Visualizer that draws it does.

## Stomatal Conductance
- Added the stomatal conductance model of Buckley et al. (2026, Global Change Biology 32: e70999), selected with `StomatalConductanceModel::setModelCoefficients()` given a `Buckley2026coefficients` structure, for all primitives, a list of UUIDs or a material. A species library (`setBuckley2026CoefficientsFromLibrary()`, `getBuckley2026CoefficientsFromLibrary()`) has entries for almond, elderberry, cowpea, eastern redbud, grape, olive and pistachio, each fitted together with the Farquhar photosynthesis library entry of the same species. The model needs primitive data "net_photosynthesis", "electron_transport_rate" and "dark_respiration" (an error if missing), "soil_water_potential" (-0.1 MPa with a warning if missing), and optionally "plant_hydraulic_conductance" (otherwise the coefficient `K_plant_at_25C` scaled to leaf temperature). Selecting it sets global data "buckley2026_stomatal_model_enabled" to 1, which makes the photosynthesis and plant hydraulics plug-ins write these inputs.

## Plant Architecture
- **Behavior change:** The library "bougainvillea" model no longer branches without limit. Its secondary shoots now bear new "tertiary" shoots and those bear new "quaternary" shoots, which do not branch, so the plant levels off at a few hundred to about a thousand leaves by about 290 days. Before, every secondary shoot bore more secondary shoots and the plant kept doubling, from about 70 leaves at half a year to about 2000 at a year. Plants younger than about half a year are little changed.
- **Behavior change:** The library "cherrytomato" model is now a single trained stem with only an occasional side shoot: the chance of a side shoot at each node is 5% (was 20%), and side shoots are a new "lateral" shoot type that does not branch again. Before, a plant had seven to ten side shoots by its maximum age, each able to branch further, and looked like a small tree. At 150 days a plant now carries about 0.75 to 1.5 m^2 of leaf (was up to about 2.3 m^2).
- **Behavior change:** The trunk of the library "olive" model now thickens with the crown it carries (trunk `girth_area_factor` raised from 0.66 to 1.6), to about 5 cm across at four years and 7.5 cm at five. It used to stay at its planting diameter of 3 cm for four years and reach only 4.9 cm at five.
- Fixed the library "cucumber" model having no maximum age, so that it took the default of 999 days instead of the 165 days documented; a plant built or grown past about 250 days had shed every leaf.
- Added `utilities/render_plant_library.sh`, which renders every plant model in the library to an image for visual checking after a change, each at the last age at which it is in full leaf and bearing fruit or flowers, and prints its size and organ counts.
- Added re-posing of grown plants at the joints of their own structure. `PlantArchitecture::getPlantJoints()` lists a plant's joints (the plant base, each shoot attachment, each internode, petiole and peduncle base) as `PlantJointID`, `getPlantJointFrame()` gives a joint's pivot and axes, and `setPlantJointPose()` / `setPlantJointPoses()` turn a joint by a `PlantJointPose` (pitch, yaw and roll in degrees, and for an internode or petiole a length as a multiple of its grown length), carrying everything growing from it rigidly without rebuilding any organ. Poses are offsets from the plant as it grew, so the same poses give the same plant in any order and `resetPlantPose()` restores the grown plant exactly; `getPlantJointPose()` and `isPlantPosed()` read the pose back.
- Added `PlantArchitecture::setPlantJointLength()`, which sets the length of an internode or petiole of a grown plant in meters.
- Added `PlantArchitecture::setShootNodePositions()`, which re-poses a grown shoot so that its nodes are at given positions, for example laid along a trellis wire or fitted to a measured centerline, by working out and setting the pose of each of its internode joints.
- **Behavior change:** `Phytomer::rotatePetiole()` now takes a signed pitch: a positive pitch tilts the petiole away from the internode and a negative pitch toward it, where the sign used to be ignored and both tilted it away. It also raises an error where it used to do nothing: for a pitch of a petiole that has no pitch axis, and for a yaw or roll about an internode or petiole of zero length.
- Fixed `Phytomer::rotatePetiole()` not turning the axis of the petiole's curvature under a yaw or roll, so that a plant written with `writePlantStructureXML()` afterwards was read back with the turned petiole curving in the wrong direction (nodes about 9 mm out of place on a bean petiole turned by 60 degrees), and not moving the stalk base of a leaf placed with `setPetioleLeafGeometry()`.
- **Behavior change:** `PlantArchitecture::setPetioleNodePositions()` now carries the petiole's leaves to the new centerline, each kept at the fraction of the petiole's length it was attached at and turned with the petiole there. The leaves used to be left where the old petiole had held them, detached from the new one. Leaves already placed with `setPetioleLeafGeometry()` are carried too, so place leaves after the petiole, as the documentation has always asked.
- `PlantArchitecture::advanceTime()` makes the pose of a posed plant permanent before growing it, as the new `bakePlantPose()` does, so growth continues from the posed plant (for example a shoot tied to a trellis wire). A plant that is posed, or whose pose has been made permanent, cannot yet be written by `writePlantStructureXML()` or copied by `duplicatePlantInstance()`, which raise an error.
- Added `PlantArchitecture::getPlantArticulation()`, which returns the links and joints of a plant as an articulated rigid body for physics simulation, the same description written by `writePlantStructureUSD()`. Each link names the joint of the plant's skeleton that carries it.
- Fixed `PlantArchitecture::writePlantStructureUSD()` writing joints whose two ends did not meet in the rest pose for segments not in line with their parent, and for leaves, flowers and fruit, which made a physics engine move those organs when a simulation started; and giving the same name to flowers or fruit of different floral buds on one phytomer.
- Fixed the terminal floral bud of a shoot type without petioles (`petioles_per_internode` of 0) being left behind when an internode below it elongated, so that the flower or fruit was built away from the tip of its shoot (2.5 cm away after one internode grew from 2.5 to 5 cm).
- Fixed the flowers and fruit of a shoot type without petioles (`petioles_per_internode` of 0): the floral buds at its nodes were never placed, so their flowers and fruit were all built at the origin of the scene rather than at their nodes, and its peduncles, including that of a terminal flower, ignored their pitch and ran straight along the stem. `readPlantStructureXML()` now reads such a plant back with its flowers and fruit where they were written.
- Fixed the stalk base of a leaf placed with `PlantArchitecture::setPetioleLeafGeometry()` being left behind when the plant was moved with `setPlantBasePosition()` or its node moved as the stem grew, so that a plant written with `writePlantStructureXML()` afterwards was read back with the stalk attached at its old position.
- **Behavior change:** The stalk of a leaf placed with `PlantArchitecture::setPetioleLeafGeometry()` is now no thicker than 2% of the leaf's length in radius (`Phytomer::placedStalkRadiusMax()`). It used to take the full thickness of the petiole where it left it, so a small leaflet on a thick rachis had a stalk nearly the size of its blade.
- `PlantArchitecture::setPetioleLeafGeometry()` now accepts a stalk base from which the stalk turns up to 120 degrees to meet its blade (`Phytomer::placedStalkTurnMax()`), so a stalk can rise to the blade from beneath, as for a leaflet held just over its petiole. Such a base used to be refused with an error at a turn of 90 degrees or more.
- Fixed lateral shoots widening after their first phytomer (GitHub issue #110): only the first phytomer was limited to the radius of the phytomer bearing the lateral, so later phytomers were built at the shoot type's full `radius_initial`. Shoots continued from a lateral with `PlantArchitecture::appendShoot()` keep the same limit.
- **Behavior change:** Epicormic shoots are no longer thicker than the internode they emerge from, at birth or as they grow; `PlantArchitecture::addEpicormicShoot()` now reduces a requested `internode_radius` larger than the current radius of that internode.
- Fixed the nitrogen model taking up, remobilizing and senescing nitrogen in every plant whenever any plant was advanced. Advancing plants one at a time with `advanceTime(plantID, dt)` therefore ran the nitrogen dynamics of each plant once per plant in the model.
- Fixed `duplicatePlantInstance()` raising an error or attaching shoots to the wrong parent for plants with two petioles per node (e.g., olive), where each lateral shoot was copied once per petiole, and for plants with pruned shoots, where the copy's shoot IDs no longer matched the original's.
- Fixed a plant read with `readPlantStructureXML()` coming back fully dormant with its season clock at zero, so that the first `advanceTime()` broke dormancy again: fruit reverted to flower buds and nodes that had already branched could sprout further shoots. `writePlantStructureXML()` now records the season clock, the dormancy of each shoot and phytomer, and the state and clocks of each bud; files written by earlier versions load as before.
- Fixed `setPlantJointPose()` accepting a pose for an internode, petiole or peduncle that has no length, for which it should raise an error, in about one plant in four. Rounding left such an organ a few nanometres long, and the pose was then applied about an arbitrary direction.

## Photosynthesis
- Added optional outputs "electron_transport_rate" (J) and "dark_respiration" (R_d) for the Farquhar model, which are also written automatically when global data "buckley2026_stomatal_model_enabled" is 1.

## Plant Hydraulics
- Added `PlantHydraulicsModel::outputPlantConductancePrimitiveData()`, which writes the whole-plant (soil-to-leaf) hydraulic conductance per unit leaf area as primitive data "plant_hydraulic_conductance", and "soil_water_potential" for plants whose value was set with `setSoilWaterPotentialOfPlant()`. Both are also written automatically when global data "buckley2026_stomatal_model_enabled" is 1.
- **Behavior change:** `PlantHydraulicsModel::run()` and `computeConductance()` now raise an error when a root, stem or leaf hydraulic conductance is negative or NaN (e.g., a negative conductance set in `PlantHydraulicsModelCoefficients`, or a NaN water potential), instead of computing water potentials from it without warning.
- Fixed the time-stepped solution of `PlantHydraulicsModel::run()` (a `timespan` greater than 0) simulating a different length of time than requested: the adaptive step changed how far the clock advanced but not the step that was integrated. For example, a `timestep` of 1 s covered only about a tenth of the `timespan`, and larger steps could run past it. The `timestep` is now the first step, later steps are adapted between 10 and 500 s, and the run ends exactly at the `timespan`. A `timestep` of zero or less with a non-zero `timespan` is now an error.

## Visualizer
- Context textures, `validateTextureFile()`, `displayImage()`, `displayImageWithBoundingBoxes()`, `displayImageWithSegmentationMasks()` and the annotation files they read are now found relative to the `HELIOS_BUILD` directory as well as the working directory.
- Fixed `Visualizer::enableNormalMaps()` and `disableNormalMaps()` leaving the last frame current, so that `getWindowPixelsRGB()` and `printWindow()` returned the image rendered before the change instead of raising an error until the next render.
- Fixed points far from the camera being drawn larger on every `plotUpdate()` when point culling is active (10,000 or more points by default). The enlargement meant to keep distant points visible was applied again to the already enlarged size.
- Fixed point culling using the camera of the previous frame, so that after the camera was moved, points coming into view were hidden, and points leaving it were still drawn, for one update.

## Energy Balance
- **Behavior change:** `EnergyBalanceModel::run()` now raises an error for an air temperature below 150 K, an air relative humidity outside 0-1, an air pressure below 10000 Pa, or any of these or a radiation flux that is not finite, and when the surface temperature solution is not finite. These were replaced by default values (or by 300 K for the temperature), with a warning that was not shown when messages were disabled, so that a humidity given in percent or a temperature in Celsius ran as the default.

## Collision Detection
- Fixed `CollisionDetection::findOptimalConePath()` reporting a clear path with full confidence, without testing any geometry, when it was the first query made on the object or the first after `clearBVH()`. It now builds the acceleration structure on demand as the other queries do.

# [1.3.97] 2026-11-13

## Core
- Projects now get `AGENTS.md` and `CLAUDE.md` files with instructions for AI coding agents (Claude Code, Codex, Cursor, Copilot and others): the Helios install path and version, build commands, conventions and common pitfalls, and an index of the documentation, headers and samples of every plug-in. The files are written by `utilities/create_project.sh` and refreshed whenever a project is configured with CMake, and can be written into an existing project with the new `utilities/generate_agent_files.sh`. A file whose first-line marker has been removed is never overwritten; generation is disabled with `-DHELIOS_GENERATE_AGENT_FILES=OFF` or the environment variable `HELIOS_GENERATE_AGENT_FILES=OFF`. Projects inside the Helios tree other than under `projects/` are skipped.
- Added a Claude Code plugin marketplace to the repository, with a `helios` plugin whose `helios-simulation` skill finds a project's Helios install and its agent instructions.
- Added `Context::getDeletedUUIDs(uint64_t mark)`, which returns the primitives deleted since a caller's mark from `Context::getModifiedUUIDs()`. Unlike `getDeletedUUIDs()`, whose list `markGeometryClean()` empties, it gives each caller every deletion since it last looked.
- Added normal maps and bump maps to materials, so that relief such as leaf veins and bark furrows shades without extra geometry: `Context::setMaterialNormalMap()` (a tangent-space RGB normal map, OpenGL/glTF convention, with an optional strength and green-channel flip for DirectX maps), `Context::setMaterialBumpMap()` (a grayscale height map, converted to normals once), `setMaterialNormalMapStrength()`, `clearMaterialNormalMap()` and their getters, and the per-primitive `setPrimitiveNormalMap()`, `setPrimitiveBumpMap()`, `clearPrimitiveNormalMap()` and getters, which, like a color change, do not alter other primitives sharing the material. Maps are decoded once and shared through `Context::getMaterialNormalMapTexels()`; a primitive needs (u,v) coordinates (a patch, or a textured triangle).
- Added `helios::decodeNormalMapImage()`, `helios::classifyBumpImage()`, `helios::computeTangentFrame()` and `helios::applyTangentSpaceNormal()`, and the `helios::NormalMapTexels` type, which define Helios's normal-map conventions for plug-ins.
- **Behavior change:** `Context::loadOBJ()` now reads the "norm", "map_Bump" and "bump" lines of OBJ material files, which it ignored before, so a model whose material names a bump image that is missing, is not a PNG or JPEG, cannot be classified as a height or normal map, or has no "map_Kd" texture to give its triangles (u,v) coordinates now raises an error naming the material instead of loading without the map.
- Material normal and bump maps are saved to and read from XML files (`<normal_map>`, `<normal_map_strength>`, `<normal_map_flip_green>`, `<bump_map>`, `<bump_map_strength>`), read from OBJ material files ("norm" as a normal map; "map_Bump" and "bump" as a bump map if the image is grayscale and as a normal map otherwise, with "-bm" as the strength), and written by `Context::writeOBJ()` as the normals Helios applies (strength, DirectX green flip and the conversion of a bump map included), in an image named after the written model, `<name>_normal_<n>.png`, under "norm" and "map_Bump" lines.
- `Context::assignMaterialToPrimitive()` with a list of primitives checks them all before changing any, so an error (such as a material with a normal map given to a triangle without (u,v) coordinates) leaves every primitive as it was.
- Fixed `Context::copyPrimitive()` dropping the (u,v) coordinates of a patch or triangle whose texture had been removed; a copy of such a primitive with a normal map raised an error wherever its map was used.
- **Behavior change:** `Context::appendTubeSegment()` gives a new segment the named material of the tube's other segments when it is appended with that material's texture (or color), so the material's properties, such as a normal map, two-sided flag or surface roughness, extend along the tube; the new segment used to get an automatic material.
- Corrected the documentation of `helios::resolveAssetPath()`, which claimed executables could be run from any directory. Assets are found relative to the working directory or the `HELIOS_BUILD` environment variable, so an executable must be run from its build directory (or one below it) unless `HELIOS_BUILD` is set.

## Visualizer
- Fixed rendering with more than one Visualizer in a program. Each Visualizer drew and read back in whichever OpenGL context was current, and its destructor deleted its OpenGL objects in that context, so after another Visualizer was created, used or destroyed, `getPixelUUIDs()`, `getDepthImage()` and other read-backs failed with "OpenGL error 1282" or read the other Visualizer's buffers. Each Visualizer now makes its own context current first. On Linux headless (EGL) rendering, destroying one Visualizer also no longer terminates the EGL display that the others render through.
- Fixed a Context primitive that was deleted, and then cleared by `Context::markGeometryClean()` before the Visualizer next rendered, staying on screen and being reported by `getPixelUUIDs()`.
- Fixed Context primitives that were hidden with `Context::hidePrimitive()` and later shown again with `showPrimitive()` never being drawn again. Hiding and showing a primitive now keeps its geometry in the Visualizer, flagged invisible, so it no longer rebuilds the geometry layout or the annotation lookup.
- Fixed the default camera, which is fitted to the scene when no camera position is set, also fitting primitives that had been deleted or hidden since the Visualizer was given its geometry.
- Added `Visualizer::getPixelUUIDsAndDepth()`, which returns the pixel-to-primitive map and the depth image from one render, and overloads of `getPixelUUIDs()`, `getDepthImage()` and `getPixelUUIDsAndDepth()` that render and return only a rectangle of the image, pixel for pixel identical to the same part of the whole image.
- `getPixelUUIDs()`, `getDepthImage()` and the other annotation calls no longer render the colour image as well as their own pass, which they do not draw from.
- **Behavior change:** `Visualizer::getWindowPixelsRGB()` now raises an error when no frame has been rendered, or when something the Visualizer draws (geometry, camera, colours, lighting, background, colorbar, watermark and similar settings) has changed since the last render, instead of silently returning an empty or out-of-date image. Call `plotUpdate()` before reading the pixels back. `plotOnce()` now counts as a render for this purpose, and the frame left by `printWindow()` can be read back.
- A headless Visualizer on macOS no longer puts an icon in the Dock: a process whose Visualizers are all headless is made an accessory application, with no Dock icon or menu bar, while one with a windowed Visualizer keeps its icon and menu bar.
- Scenes made of patches now render about as fast per primitive as scenes made of triangles. Opaque rectangles are drawn in one indexed draw call; on macOS they were drawn one call per rectangle, about four times slower.
- The visualizer now shades primitives with the normal or bump map of their material, using the same tangent-space convention as the radiation model, with a shadow-terminator term so that relief fades smoothly where the surface turns away from the light. Each map is stored once on the GPU (two bytes per texel plus mipmaps, all maps at the size of the largest, reduced if needed to stay within 256 MiB) and costs nothing per primitive. `Visualizer::disableNormalMaps()` and `enableNormalMaps()` switch them off and on.
- **Behavior change:** a textured patch without (u,v) coordinates (e.g., an untextured patch later given a textured material) now maps its whole image, as it does in the Context, instead of being drawn in its material color.
- The visualizer warns when primitives with a normal or bump map have collinear (u,v) coordinates, which leave the map without an orientation (it is not applied to them), and, unless messages are disabled, when it draws normal maps at reduced resolution to keep them within its 256 MiB texture budget.

## Plant Architecture
- Added a long greenhouse cucumber ("cucumber") to the plant library: a single stem trained up a string in the high-wire system, which is lowered and leaned along the row (+y) once its head reaches the 3.8 m wire, so that the head stays at the wire while the stem keeps growing. Fruit are picked as they reach full size, and the crop is grown for about 165 days. Reflectivity and transmissivity spectra of its leaf, stem, fruit and petals were added to the radiation plug-in's surface spectral libraries (e.g., `cucumber_leaf_reflectivity`).
- Added `Phytomer::canReshapeLeafInPlace()`, which tells whether `Phytomer::reshapeLeaf()` would keep a leaf's primitives for a new shape, or would re-mesh its blade and change their UUIDs.
- Fixed `Phytomer::reshapeLeaf()` (and `setPetioleLeafShape()`, `setPetioleLeafRoll()` and `setPlantLeafRoll()`, which call it) displacing a leaf the first time it was reshaped: the new blade was placed as if the leaf's own frame began at its base, so a leaf reshaped even to its own recorded shape (`getLeafShape()`) moved by about a tenth of its length on library maize and a third on bean, and leaves reloaded from XML with a recorded shape were placed with the same error. A leaf reshaped to its own shape now stays where it is.
- `PlantArchitecture::writePlantStructureUSD()` now writes the normal or bump map of a material as a tangent-space normal map connected to the `UsdPreviewSurface`'s normal input, and named organ materials keep the normal map of the automatic material they are made from. The one-sided material given to the closed surfaces of a fruit keeps the fruit material's normal or bump map. A patch without (u,v) coordinates is written with the (u,v) coordinates of the whole image, instead of (0,0) at every corner.
- **Behavior change:** Fixed the dormancy cycle of `PlantArchitecture::advanceTime()` running one day longer than `time_to_dormancy_break + time_to_dormancy` from `setPlantPhenologicalThresholds()`. The library tree models, whose cycle is 365 days, re-entered dormancy every 366 days, so a run advanced by `advanceTime(365)` per year drifted a day further from its phenological calendar each year. Phenology in multi-year runs now falls one day earlier per year than before, a tree model built with `buildPlantInstanceFromLibrary()` at an age of 365 days is now dormant and leafless, and a mature apple fruiting wall is built at an age of about 1825 days (five 365-day seasons) instead of 1830.
- Removed `Phytomer::setInternodeMaxRadius()`, which stored a value that nothing read and so never capped the internode radius. The almond, apple and pistachio models called it on their spurs; their geometry is unchanged.
- Corrected the documentation of `ShootParameters::insertion_angle_tip`, `insertion_angle_decay_rate`, `internode_length_max`, `internode_length_min` and `internode_length_decay_rate`, which described them as setting the shoots that emerge from a shoot of this type. They are read from the type of the emerging (child) shoot. The plug-in documentation also wrongly said `insertion_angle_decay_rate` is unused for shoot types with `growth_requires_dormancy` false.
- Corrected the documentation of `ShootParameters::vegetative_bud_break_probability_min`, `vegetative_bud_break_probability_max` and `vegetative_bud_break_probability_decay_rate`, which had the direction of the decay reversed, described a zero decay rate as giving every bud a probability of 1 (it gives `vegetative_bud_break_probability_min`), and listed the wrong default decay rate. With the defaults, no vegetative bud ever breaks. `PlantArchitecture::makePlantDormant()` and `addShootFromNodePositions()` now document that making a plant dormant kills every bud that is not already dormant.
- Fixed the "apple", "pistachio" and "walnut" library models failing for a `trunk_height` above 0.8 m (apple, walnut) or 1.0 m (pistachio), although the parameter is accepted up to 3 m. `PlantArchitecture::buildPlantInstanceFromLibrary()` raised an internal node-count error from `addBaseStemShoot()` that did not name the parameter; the whole 0.1-3 m range now builds a trunk of that height.
- Fixed the "almond", "almond_independence", "apple" and "walnut" library models failing with "Parent shoot does not have a node 4294967295" when the trunk was too short to carry every scaffold, for example a `trunk_height` of 0.1 m with 8 scaffolds. The build now raises an error naming `trunk_height` and `num_scaffolds`.
- Recalibrated the "bean" library model to a determinate bush bean: a main stem of 4-7 trifoliate nodes, a few branches, about 15-30 trifoliates and 0.35-0.5 m tall. It previously grew a 25-node main stem, 70-120 trifoliates and 0.7-0.9 m, so a field-density bean canopy had a leaf area index near 33; it is now about 5. Pods per plant are about 10 instead of about 35.
- Recalibrated the "soybean" library model to an indeterminate field soybean: a main stem of 16-19 nodes that keeps growing after flowering, one to four short branches from the lowest nodes (the new "branch" shoot type), about 20-40 trifoliates and 0.85-1.0 m tall. It previously grew a 25-node main stem with branches as long as the main stem, up to 180 trifoliates. The model now uses its own `SoybeanPhytomerCreationFunction()`, which existed but was never used; it took the bean's.
- Fixed the "capsicum" library model growing without limit. Its side shoots kept branching for as long as the plant was grown, reaching about 2.6 m^2 of leaves at 270 days and 6.3 m^2 with over 250 shoots at its 365-day maximum age. The main stem now carries most of the branching and the side shoots branch far less, so the plant stops growing within the season at about 0.5-1 m^2 of leaves, like a field pepper.
- The "olive" library model now takes a `trunk_height` build parameter (0.2-1.5 m, default 0.6 m). Its trunk was previously hard-coded at 0.19 m, well below orchard olives, so default olive trees now carry their scaffolds about 0.4 m higher than before.
- The valid range of `trunk_height` for "apple_fruitingwall" is now 0.1-1.0 m (was 0.1-3.0 m). A value above about 1.05 m left no room for the feathers below the dormant buds at the top of the nursery leader, and the build failed inside `Context::randu()` or not, depending on the leader height drawn; such a value is now rejected up front with an error naming the parameter.
- Fixed the yaw offset given to a compound leaf's terminal leaflet by `PlantArchitecture::setPetioleLeafletAngleOffsets()` being dropped, so that a terminal leaflet always pointed along its petiole's tip. A yaw offset now turns it to one side of the tip (counter-clockwise seen from above for a positive offset), and a roll offset turns it about its own midrib, since the terminal takes no roll from `leaf.roll`. Leaflet angle offsets are now written to and read from the plant structure XML (`<leaflet_angle_offset>`).
- `PlantArchitecture::setPetioleLeafGeometry()` takes optional `leaf_stalk_lengths` and `leaf_stalk_bases` arguments, which give each placed leaflet a stalk (petiolule) of a measured length, or one running straight from where it leaves the petiole to the start of its blade instead of back along the blade's line. Stalk bases are recorded in the plant structure XML (`<leaf_stalk_base>`), and a stalk longer than its blade or reaching it from ahead of its base raises an error.
- Fixed leaflets placed by `PlantArchitecture::setPetioleLeafGeometry()` getting stalks scaled with the leaf from the shoot type's own leaflet at that position, so that a large leaflet placed where the type has a small one had a stalk several times the petiole's thickness. A placed leaflet's stalk is now as thick as the petiole where it leaves it.
- `LeafPrototype::midrib_fold_fraction` and the `midrib_fold_fraction` of `setPetioleLeafShape()` now accept values from -1 to 0, which fold the blade's halves down along the midrib (they were limited to 0-1, halves folded up).
- The fruit of the "apple" and "apple_fruitingwall" library models now carries its class map (`AppleFruit_classes.png`, the skin's blush), refitted relative to `apple_fruit_reflectivity_0000` as body scales under the fruit's waxy surface layer, so radiation cameras show its lighter and darker parts. The layer's refractive index (`specular_n`) is now 1.45 instead of 1.5, which reflects less at normal incidence than the darkest part of the spectrum.
- Added `PlantArchitecture::appendShootFromNodePositions()`, the measured-geometry counterpart of `appendShoot()`: the shoot is seated on the tip of the parent's last node and continues its axis. Previously a measured shoot continuing another (e.g., a stem built on a measured hypocotyl) could only be added with `addShootFromNodePositions()` as a lateral, which stood nearly a parent radius beside the axis it continued.
- Fixed `PlantArchitecture::setPetioleLeafGeometry()` leaving a stray leaf blade in the Context when a leaflet's stalk was refused (e.g., a stalk base ahead of the blade's base). The leaf built for the refused stalk is now deleted before the error is raised.

## Radiation
- **Behavior change:** Radiation camera metadata (`RadiationModel::getCameraMetadata()` and the JSON written with images) now records the longitude and UTC offset positive East, the usual convention and that of the image's EXIF tags. The longitude was copied from the Context's west-positive location, so every image was recorded in the wrong hemisphere (e.g., Los Angeles at +118.24, although the metadata documents longitude as positive East), and the UTC offset had the opposite sign to the image's EXIF OffsetTime. The UTC offset is also written with two decimals instead of one, so that UTC+5:45 is no longer written as 5.8.
- Fixed the reflected radiation seen by a radiation camera with a spectral response in a band with emission enabled, including SIF emission bands, when some radiation in the band had a spectrum (e.g., the sun in a SIF band or a source with a spectrum in a 3-5 um band). The reflected radiance kept the magnitude of the response while the emitted radiance (thermal emission or fluorescence) did not, so the two parts of a pixel were on different scales (with a response of 0.5, the reflected part was halved, and a SIF image overstated fluorescence relative to reflected light). The reflected radiance is now normalized by the response, as it already was when no radiation in the band had a spectrum.
- The radiation model now applies the normal and bump maps of materials on all three backends (OptiX 8, OptiX 6.5, Vulkan) and in every mode, conserving energy: the direct and diffuse radiation a primitive intercepts is unchanged (a relief intercepts what its footprint does), so a Lambertian primitive absorbs the same with or without a map, while the shading normal sets the angle at which specular surface layers split, reflect and emit radiation, and the shading in radiation camera images of direct radiation, of sky and scattered radiation (by the mean direction it arrived from, interpolated across facets with camera flux smoothing), and of layer viewing angles and highlights, with or without camera flux smoothing and spectral textures. Maps cost 2 bytes per texel and 6 bytes per primitive on the GPU, plus 24 bytes per band of a launch for each primitive with a map, and nothing when no primitive has one. Translucent covers with a normal map raise an error.
- **Behavior change:** With `RadiationModel::enableCameraFluxSmoothing()`, cameras now decide whether each source's direct radiation reaches a smoothed surface per pixel sample, with a shadow ray toward a point on the source drawn as the radiation solve draws it, instead of taking the shadow from each facet's solved direct radiation. A cast shadow on a coarse tube, sphere, cone, imported mesh or tile now falls where the geometry puts it within a facet, where it used to fill each facet it crossed evenly at the facet's lit fraction and step at the facet edges; the light also fades correctly across the terminator, which was up to 8% too dark on coarse tubes, and the penumbra of the sun and finite sources is resolved by the camera's antialiasing samples. This adds one shadow ray per pixel sample and source on smoothed geometry.
- Fixed camera flux smoothing (`RadiationModel::enableCameraFluxSmoothing()`) shading triangulated surfaces such as `Tube` and `Cone` objects unevenly: each vertex normal was averaged over the triangles meeting there by area, so it leaned toward the facet split into two triangles at that vertex and the opposite way at the facet's other end, and a straight sunlit tube brightened or darkened along its length by up to about a third. Vertex normals are now weighted by the angle each facet makes at the vertex.
- `RadiationModel::enforcePeriodicBoundary()` can exclude primitives from the periodic boundary, so that an object such as a sensor mast or a plant of another species exists only once in an infinitely repeating canopy, and can repeat the scene a limited number of times on each side (`enforcePeriodicBoundary("xy", {}, make_int2(5,5))` for an 11 x 11 field). With excluded primitives the model also solves the radiation field without them, which the periodic copies and cameras use, so the sky an excluded object hides and the light it scatters appear once rather than around every copy; this makes `runBand()` about 5-15% slower. The boundary "none" (or "") now removes a periodic boundary.
- Fixed a primitive in a periodic domain never being hit by rays from itself in its periodic copies, so that it was blind to its own copies: it received sky through them and was not shaded by them.
- Spectral textures can now be combined with specular surface layers, which raised an error before. A class map's definitions can be marked `scales="body"`, so that each class's `reflectance_scale` scales only the body under the layer, and `RadiationModel::applySpectralClassMaps()` builds a separate palette for each layer the primitives have; a class that reflects less than the layer alone raises an error.

## Photosynthesis
- **Behavior change:** `PhotosynthesisModel::getFarquharCoefficientsFromLibrary()` and `setFarquharCoefficientsFromLibrary()` now raise an error, listing the species in the library, for a species it does not hold, as the C4 library already did. Previously the species was given the Almond coefficients with a warning that `disableMessages()` silenced, so a misspelled species name silently gave the wrong plant.

## Soil Transport
- Fixed the build failing when the CUDA toolkit is found but the CUDA language cannot be enabled (e.g., Visual Studio without its CUDA integration). The plug-in now builds CPU-only in that case.

## Energy Balance
- `EnergyBalanceModel::run()` now raises an error for a primitive whose "moisture_conductance" is negative or not finite. A negative conductance was used as given and reversed the surface's transpiration, so that it gained latent heat.

## Collision Detection
- **Behavior change:** `CollisionDetection::slicePrimitive()` and `slicePrimitivesUsingGrid()` now give the pieces of a sliced primitive its material (its label, normal or bump map, two-sided flag and other properties) instead of an automatic material of the same color or texture. Slicing an untextured primitive with a normal or bump map raises an error, since its triangle pieces have no (u,v) coordinates to carry the map.
- Fixed `CollisionDetection::castRay()` and the other CPU ray casts missing geometry for a ray parallel to a coordinate axis that ran on or near a bounding-box face, in builds with SSE4.1 enabled (e.g. `-march=native` on x86-64, or compilers that target x86-64-v2 or later by default). A ray exactly on a face, such as one along the edge of a patch or voxel, missed it, and one running a distance d inside a face missed everything farther away than d x 10^8.

## Voxel Intersection
- **Behavior change:** `VoxelIntersection::slicePrimitive()` and `slicePrimitivesUsingGrid()` keep the material of a sliced primitive in its pieces, and refuse an untextured primitive with a normal or bump map, as in the Collision Detection plug-in.

## Utilities
- Added `utilities/pbr_maps`, a Python script (numpy, scipy, Pillow) that makes a tangent-space normal map and a 16-bit bump map from an RGB(A) texture photograph for `Context::setMaterialNormalMap()` and `setMaterialBumpMap()`. It treats brightness at each feature's scale as relief, after removing large-scale lighting and filling the transparent and blended edge texels of cut-outs; a `--height-source shading` mode uses the shading image of `utilities/leaf_class_maps/decompose.py` so that albedo marks are not read as grooves. The normal map is computed with the same kernel Helios applies to bump maps, so both maps give the same normals.
- Added `run_tests.sh --shards <N>`, which runs each test executable as N concurrent processes over interleaved ranges of its test cases, each in its own working and temporary directory, and replays their output in test order. It cannot be combined with `--memcheck` or a doctest `--out` file.
- Added a `--layer N` option to `utilities/leaf_class_maps/fit_classes --surface`, which fits the classes of a surface with a specular surface layer of refractive index N as scales of the body under the layer (`scales="body"`).
- Fixed `run_tests.sh` exiting with status 0, reported as success, when it was interrupted (Ctrl-C or SIGTERM, e.g. a cancelled CI job) before any test had failed. It now exits with 130 or 143.
- Fixed `run_tests.sh` hiding every Vulkan driver except NVIDIA's on Linux, so that on a machine with an AMD or Intel GPU, or with a driver chosen through `VK_ICD_FILENAMES` (such as lavapipe), the radiation plug-in found no GPU and its GPU tests were skipped. The NVIDIA-only driver selection is now applied only where an NVIDIA driver is installed and no driver was chosen.

# [1.3.96] 2026-11-08

🚨+ NEW PLUG-IN + 🚨
- Added a new `soiltransport` plug-in, which models soil water flow with the Richards equation. It provides a 1D column (`SoilColumn`), a 2D array of columns for 1D and quasi-3D modes (`SoilGrid`), and a full 3D solver (`SoilSolver3D`) that runs on an NVIDIA GPU via CUDA when one is available. These sit behind the `SoilTransportModel` interface, along with root water uptake coupled to plants (`RootSoilCoupling`), van Genuchten-Mualem soil properties for the 12 USDA texture classes, and soil visualization. The solvers are validated against HYDRUS, MODFLOW 6 and DuMux benchmark problems (see `samples/soiltransport_benchmarks`). Credit to Kyle Rizzo for developing this plug-in.

## Core
- Added `helios::classMapAreaFractions()`, which gives the fraction of a primitive's (u,v) area in each class of a class map, sampled as the radiation model samples it.
- Added `Context::replacePolymeshObjectPrimitives()`, which replaces some of a polymesh object's primitives with new ones while keeping the object's ID, object data and transformation matrix; each new primitive takes the primitive data of a given source primitive.

## Radiation
- Added `RadiationModel::applySpectralClassMaps()`, which gives primitives carrying a surface class map (the primitive data "spectral_class_map", as PlantArchitecture records on the bark and fruit of library models that have one) a spectral texture whose classes are the surface's library spectra scaled by each class's brightness, from the class definitions XML beside the class map (`<surface_class_map>`); primitives carrying a leaf class map, whose classes LeafOptics derives, are left alone.
- **Behavior change:** radiation cameras whose red, green and blue bands have spectral responses, including every RGB camera in the camera library, now colour correct their images: after white balance, the camera's own RGB is converted to linear sRGB with a 3x3 matrix derived from its spectral responses, as a real camera does. Previously the camera's RGB was written as it was, and because the responses overlap, colours came out washed out (about 5-6 CIEDE2000 units from their true values, now about 1-2). Set the new `CameraProperties::color_correction` to `"off"` to keep the camera's own RGB. Raw camera data (`writeCameraImageDataEXR()`) is unchanged.
- **Behavior change:** `RadiationModel::writeCameraImage()` now applies the typical in-camera tone curve to RGB camera images before sRGB encoding, which darkens shadows and rolls off highlights as real cameras' JPEGs do; images were previously sRGB encoded only and looked flat and hazy. The curve was measured on the in-camera JPEGs of 413 camera models. Set the new `CameraProperties::tone_curve` to `"off"` for sRGB encoding only. Pixel data and raw data stay linear.
- **Behavior change:** `"auto"` exposure of RGB cameras now meters a centre-weighted mean luminance with a default `CameraProperties::exposure_target` of 0.235, instead of the median luminance with a target of 0.18, and is applied after white balance and colour correction. This matches the exposure real cameras choose more closely; auto-exposed images change brightness, and projects that set `exposure_target` for the old median rule need a new value.
- **Behavior change:** white balance, colour correction, auto exposure and the tone curve now find a camera's red, green and blue bands from the bands' spectral responses when every band has one, and otherwise from bands named exactly "red", "green" and "blue" (or "R", "G", "B"), or the order of a three-band camera's bands. Previously white balance always took the first three bands, and auto exposure took any band whose name contained "red", "green" or "blue", so a "red_edge" or "infrared" band could be metered as red. A camera that looks like an RGB camera but has no red, green and blue bands (e.g. a colour-infrared camera), or a camera with more than three bands that cannot be identified, is no longer white balanced and is exposed band by band, with a warning for the former; bands named red, green and blue whose spectral responses are swapped raise an error.
- Fixed radiation camera images being processed again when only some of their bands, or none, were rendered: `RadiationModel::runBand()` re-applied exposure to every camera on every call, so an `"ISOXXX"`-exposed camera's gain was multiplied again each time `runBand()` was called for any band, and re-rendering one band of a camera exposed its other bands a second time. White balance, colour correction and exposure are now applied once every band of a camera has been rendered since its image was last processed, and reading an image with only some bands re-rendered raises an error.
- Fixed `RadiationModel::autoCalibrateCameraImage()`, whose colour correction matrices were unusable: the third column of every fitted 3x3 matrix was computed with the wrong signs (so the default `MATRIX_3X3_AUTO` always fell back to a diagonal correction), the fit mapped linear camera RGB onto gamma-encoded reference colours, the corrected image was written without sRGB encoding, and the Calibrite and SpyderCHECKR reference colours were assigned to the wrong patches. Reference colours are now computed from the reflectance spectrum each patch was rendered with, the fit is linear to linear sRGB, and the image is written sRGB encoded. The function now raises an error instead of silently returning an identity or clamped matrix when no usable patches are in view, and an automatic fallback to a diagonal correction prints a warning. The hand-entered `CameraCalibration::getReferenceLab_DGK()`, `getReferenceLab_Calibrite()` and `getReferenceLab_SpyderCHECKR()` tables were removed; `CameraCalibration::linearRgbToLab()` was added.
- Added `RadiationModel::getCameraColorCorrectionMatrix()`, which returns the colour correction matrix a camera applies; it is also recorded in the camera's image metadata.
- **Behavior change:** `RadiationModel::applyCameraColorCorrectionMatrix()` now raises an error for a camera whose current image was already colour corrected automatically, instead of correcting the colours twice. Set `CameraProperties::color_correction` to `"off"` for cameras given their own matrix.
- Added the CIE 1931 2-degree colour-matching functions and CIE illuminant D65 to the spectral library (`spectral_data/cie_colorimetry.xml`), so that, for example, `"CIE_D65"` can be used as a source spectrum.
- Fixed the camera library's `SpectralDevicesMSC_spectral_response` red, green and NIR980 responses, whose wavelengths were out of order in places. Any camera using them failed with an error from `RadiationModel::loadSpectralData()`.
- Fixed radiation cameras rendering a black strip between the far edge of a finite ground and the horizon, introduced when the diffuse sky was limited to the upper hemisphere. A camera ray that leaves all geometry below the horizon now sees the sky radiance at the horizon in the same azimuth, so the sky is continuous across the horizon; the diffuse radiation that lights the scene still comes from the upper hemisphere only. With `RadiationModel::enableBelowHorizonDiffuseRadiation()` the camera sees the full-sphere sky as before.
- Added `RadiationModel::getCameraPixelBrightnessTemperature()`, which converts a thermal camera's pixels in an emission band to brightness temperatures, for a camera near the surface as well as one above a sensor atmosphere (where it gives the brightness temperature above the atmosphere, weighted by the camera's spectral response).
- Fixed the transmissivity of primitives with a "transmissivity_spectrum" in a band without wavelength bounds that a camera with a spectral response images (e.g., a satellite band defined by its response). The reflectivity spectrum was weighted by the camera response to give the band reflectivity, but the transmissivity stayed 0, so such leaves were opaque in the radiation solution: they absorbed their transmitted radiation, the surfaces beneath them received none, and camera images of canopies over soil were too dark.
- Fixed the absorbed radiation of layered scenes, such as leaves or a cover over the ground, in bands that scatter strongly (e.g., near-infrared). The radiation left after the last scattering iteration was extrapolated from that iteration alone, but in such scenes the fraction scattered again alternates between iterations, so absorption was overestimated after an even scattering depth and underestimated after an odd one: for a leaf over soil, by up to +400% at a depth of 2, -15% at the default depth of 3 and +10% at a depth of 10. These scenes are now accurate from a depth of 3. Results for canopies, where the alternation is weak, are essentially unchanged.
- Radiation camera images now include the radiation scattered beyond the scattering depth, summed as it already was for the absorbed flux. Previously images of strongly scattering bands were too dark unless the scattering depth was raised well beyond what the absorbed flux needs: a near-infrared image of a canopy was about 11% too dark at the default depth of 3 and 4% at a depth of 5.
- **Behavior change:** A radiation camera added with `RadiationModel::addRadiationCamera()` whose bands all have emission enabled and wavelength bounds in the thermal infrared (starting at 3000 nm or above) is now treated as a thermal camera: with the default "auto" exposure its pixel data stay radiances, and written images are not sRGB encoded. Previously its pixels were rescaled so that their 95th percentile was 0.7, so they no longer held radiances.
- Radiation cameras now image bands with a scattering depth of 0. Previously, when no band in a `RadiationModel::runBand()` call had a scattering depth of at least 1, cameras were not rendered and recorded 0, e.g., a thermal camera imaging surfaces at a known temperature. As in the radiation solution, surfaces in such a band are black: the camera sees their blackbody emission and the sky behind them, but no reflected or transmitted radiation.
- With camera flux smoothing enabled (`RadiationModel::enableCameraFluxSmoothing()`), primitives with a specular surface layer (`specular_roughness`) are now smoothed in camera images as well. Previously their highlight of the direct radiation, their reflection of sky and scattered light, and their brightening toward grazing angles were still evaluated per facet, so a coarsely tessellated glossy tube, sphere or mesh rendered with a step at every facet edge even with smoothing on.
- Camera flux smoothing now evaluates the direct radiation of the sources per facet with a shading normal interpolated from the vertices, and averages only the remaining radiation onto the vertices, which are now shared across the rings of spheres and the segments of tubes and cones. Previously, smoothed images of coarsely tessellated sunlit surfaces were darker than the surface they represent by about cos(π/N) for N divisions (about 13% for six), spheres kept a visible step at each latitude ring, and a cast shadow was spread onto the neighbouring facets.

## Plant Architecture
- Added leaf rolling: the new `LeafPrototype::roll_fraction` wraps each blade cross-section onto a circular arc about the midrib toward the upper side (0 flat, 1 a closed tube) without changing blade area, so the projected area falls (to 2/pi of flat at 0.5 for a uniform strip). `PlantArchitecture::setPetioleLeafRoll()` and `setPlantLeafRoll()` roll the leaves of an existing plant in place, keeping each leaf's object ID and object data, and the roll is saved to and restored from the plant structure XML.
- **Behavior change:** `LeafPrototype::lateral_curvature` now bends the blade across its width without stretching it. It was applied as a vertical displacement with the width unchanged, which changed blade area: a value of -1 on wheat nearly doubled it, and at the library's own values sorghum and wheat blades were about 10% too small, maize about 5% too small and rice about 5% too large (other library species within 4%). Leaf area of species with non-zero `lateral_curvature` changes accordingly; the blade shape at small values is nearly unchanged.
- Fixed `PlantArchitecture::setPetioleLeafShape()` replacing the petiole's leaves with new objects, which changed their object IDs and discarded their object data (e.g. the nitrogen model's "leaf_nitrogen_gN_m2"), along with their pose. Leaves are now reshaped in place, and the shape is saved to and restored from the plant structure XML, where it was previously lost.
- Added `PlantArchitecture::enableFruitBranchCollisionAvoidance()`, which keeps growing fruit out of the internodes of their own plant by swinging the peduncle about its node or tilting the fruit about its attachment point, and lets a moved fruit settle back toward hanging once it is clear. It is off by default; `setFruitBranchCollisionParameters()` sets the largest rotation, the candidate refresh period, a clearance and the settling rate, and the swings and tilts are saved to and restored from the plant structure XML.
- Fixed fruit records being shifted onto the wrong fruit when ground clipping (`enableGroundClipping()`) or solid-obstacle pruning removed some, but not all, of the flowers or fruit on one peduncle. The removed fruit's rotation and base scale were left behind, so each later fruit on that peduncle took the previous one's, and `writePlantStructureXML()` saved those.
- Fixed peduncle tubes of tilted or drooping pedicels being rebuilt on every time step of `advanceTime()`: the per-step re-anchoring of the peduncle to its node compared the bottom of the tube's bounding box with the node, which only coincide for a peduncle that rises straight from it. It now compares the tube's first node. Geometry is unchanged.
- The fruit of the "apple" and "apple_fruitingwall" library models now carries, as defaults for the radiation model, the primitive data "reflectivity_spectrum" (`apple_fruit_reflectivity_0000`, new in the fruit spectral library as a stand-in: the strawberry spectrum at 0.6), "specular_roughness" (0.15) and "specular_n" (1.5), a red skin under a waxy surface layer, set by `AppleFruitPrototype()`; previously the fruit had no spectrum unless the user gave it one. A user overrides them by setting the same primitive data, or the fruit material's data, after the plant is built.
- Added `InternodeParameters::image_class_map_file` and `InflorescenceParameters::fruit_class_map_file`, class maps of the bark and fruit textures that are recorded on those primitives as the primitive data "spectral_class_map" for `RadiationModel::applySpectralClassMaps()`, as `LeafPrototype::leaf_class_map_file` is for LeafOptics. The "apple" and "apple_fruitingwall" library models now carry class maps of their leaf (`AppleLeaf_classes.png`, 16 classes fitted relative to the LeafOptics default leaf) and bark (`AppleBark_classes.png`, 8 classes relative to the library's `bark_reflectivity_0000`) textures; a fruit class map (`AppleFruit_classes.png`, relative to `strawberry_reflectivity_0000`) is shipped but not set, because the fruit has a surface layer instead (below). `utilities/leaf_class_maps/fit_classes` has a `--surface` mode that fits such maps for any texture that is not a leaf; by default it holds every class under a visible reflectance of 0.6, since a photograph's brightest parts are gloss and lit curvature rather than reflectance, and it can compress the class range (`--scale-exponent`) and scale the surface relative to its spectrum (`--reflectance-factor`), both used for the apple fruit.
- **Behavior change:** the "apple_fruitingwall" library model is now a tall-spindle apple fruiting wall that grows from a feathered nursery tree (a 1.5-1.8 m whip of 1.6 cm caliper with 10 pendant feathers) and is trained each winter by its phytomer callback as a tall spindle is: the leader, once it reaches the wall's height, is headed back to the fruiting branch just below it, competing shoots at its top are pinched, fruiting branches thicker than half the leader or older than six winters are cut to a stub that regrows a replacement (at most three a winter), branches are kept columnar, and the wall is hedged to its width and to half the tree spacing along the row. After about five seasons it is a mature wall about 3.1 m tall with a trunk about 5.4 cm in diameter, 30 or so pendant spur-clad fruiting branches and a leaf area index of 2-3 at a 0.9 m x 3.3 m spacing. Previously it was a dead 2.5 m leader with eight laterals of random azimuth steered toward trellis wires, with no pruning and a `max_age` of two years. The model accepts the build parameters `tree_height`, `trunk_height`, `num_feathers`, `tree_spacing` and `row_spacing`, its shoot types are now "leader", "branch", "renewal", "proleptic" and "spur", it no longer sets attraction points, and its `max_age` is 3650 days.
- The leaves of the "apple" and "apple_fruitingwall" library models are now tessellated with 6 subdivisions rather than 3, so that their curvature renders smoothly.
- `PlantArchitecture::setPetioleLeaflets()` takes an optional intercalary leaflet scale, so a leaf rebuilt on one phytomer can carry intercalary leaflets of its own size, or none (zero). A leaf measured without them inherited its shoot type's, which filled the gaps between its primary pairs with leaflets it does not have.
- **Behavior change:** the per-phytomer leaflet setters (`setPetioleLeaflets()`, `setPetioleLeafCount()`, `setPetioleLeafletAngles()`, `setPetioleLeafShape()`, `setPetioleLeafletAngleOffsets()`) now leave a leaf that is still expanding, and was not prescribed, to keep growing: its leaflets are rebuilt at their mature size times how far it has expanded, and its petiole keeps elongating. They pinned every leaf as a prescribed one is pinned, so a phytomer creation function that gave each new leaf its own leaflets froze the leaf at full size on the day it appeared and its petiole at its length then. Prescribed and fully expanded leaves are pinned as before.
- Added `LeafPrototype::leaf_class_map_file`, a class map of the leaf texture that PlantArchitecture records on each leaf triangle covering a class as the primitive data "spectral_class_map", for LeafOptics to give the leaf's tissues their own spectra. The "sorghum", "maize" and "wheat" library models set it to the new SorghumLeaf_classes.png, which picks out the midrib of their leaf photograph. **Behavior change:** replacing the leaf texture of these models with an image of another resolution or outline, or giving them a `leaf_texture_series`, now raises an error unless `leaf_class_map_file` is cleared or replaced with a class map for the new texture.
- **Behavior change:** plants of the "sorghum" library model now vary from plant to plant, so that the heads of a plot are no longer all directly above their bases at the same height: each plant leans 1-6 degrees from vertical at its base in a random direction, its peduncle is tipped 0-6 degrees off the culm and nods by up to 12 degrees (peduncle pitch, yaw and curvature, which were zero), and its main-stem `internode_length_max` is drawn for each plant within +/-10% of 0.075 m. The main-stem `gravitropic_curvature` is now 0; its previous negative value had no effect on an upright culm, but would have bent a leaning one further over.
- Fixed a peduncle lying within about 0.06 degrees of vertical being flipped end over end in a single segment when its `PeduncleParameters::curvature` bent it away from that vertical, e.g. an upright peduncle with a negative curvature, which hung its inflorescence straight down instead of letting it nod. This happened both when the plant was grown and when it was read with `PlantArchitecture::readPlantStructureXML()`. Such a peduncle now bends gradually from its own direction, and one exactly vertical is left unbent.
- The nitrogen a plant gives its fruit, from the available pool or remobilized from its leaves, is now tracked and returned by the new `PlantArchitecture::getPlantFruitNitrogen()`; the root pool is returned by the new `PlantArchitecture::getPlantRootNitrogen()`. Previously fruit nitrogen left the plant's budget untracked, so a fruiting plant's nitrogen did not add up.
- Added an overload of `PlantArchitecture::enablePlantLeafElevationAngleDistributionTracking()` that takes a list of plants. As for every tracking mode, the distribution is realized within each plant, which is now documented together with how to realize it over a canopy.

## Collision Detection
- Added the header `CollisionGeometry.h` with the exact closest-point queries `helios::collision::closestPointsOnSegments()`, `closestPointOnTriangle()` and `closestPointsSegmentTriangle()` that the capsule queries use, so that other code can measure segment-triangle distances without building a BVH.

## Leaf Optics
- `LeafOptics::run()`, `LeafOptics::runFromObjectData()` and the nitrogen-based mode now give leaves carrying the primitive data "spectral_class_map" a spectral texture, whose classes have the leaf's PROSPECT properties with the chlorophyll, carotenoid and visible reflectance factors of each class read from the XML file beside the class map. Leaves of the PlantArchitecture "sorghum", "maize" and "wheat" models given spectra by LeafOptics therefore have a pale midrib in the radiation model and its cameras. Class maps for other leaf textures can be made with the scripts in utilities/leaf_class_maps.
- **Behavior change:** The default dry matter content of `LeafOpticsProperties` (`drymass`), and of the "default" entry of the species library, is now 0.006 g/cm^2 instead of 0.09 g/cm^2, about 20 times that of a typical leaf. Leaves computed with the default dry matter had about half the near-infrared reflectance and transmittance they should (0.24 instead of 0.45 at 850 nm) and were too dark in the green and shortwave infrared.
- Corrected the documentation of the nitrogen-based mode (`LeafOpticsProperties_Nauto`), which attributed its chlorophyll-per-nitrogen relationship to Evans (1989) and gave `N_to_Cab_coefficient` as unitless. The default of 0.20 g chlorophyll per g leaf N is a model assumption; the documentation now gives its plausible range (about 0.10 for sun leaves to 0.30 for shade leaves) and recommends calibrating it.
- **Behavior change:** `LeafOptics::getPropertiesFromLibrary()` now raises an error, listing the species in the library, for a species it does not hold. Previously it returned the default leaf with a warning that `disableMessages()` silenced, so a misspelled species name silently gave the wrong leaf.

## Plant Hydraulics
- `PlantHydraulicsModel::run()` is faster for scenes with many plants: it now gathers every plant's primitives in a single pass over the Context instead of one pass per plant, using the new `PlantHydraulicsModel::getPrimitivesByPlantIDs()`. Results are unchanged; a 16-tree orchard runs 3.7 times faster.
- Fixed `PlantHydraulicsModel::getPlantID()` with an empty list of primitives returning plant 0 (while printing that it returned -1), so `getStemWaterPotential()`, `getRootWaterPotential()` and `getSoilWaterPotential()` given an empty list silently reported plant 0's values. It now raises an error.

## Photosynthesis
- **Behavior change:** fixed the C4 model multiplying the primitive data "radiation_flux_PAR", which is already the absorbed PAR flux, by a leaf absorptance of 0.85 a second time. Electron transport was driven by 85% of the absorbed light, so electron-transport-limited C4 photosynthesis was underestimated (by about 7% at an absorbed PPFD of 1700 µmol/m²/s). The `C4ModelCoefficients::absorptance` field and its material data were removed; code that supplied incident PAR to the C4 model to compensate must now supply absorbed PAR, as for the C3 model.
- Added the library entries "Cowpea" and "CommonBean" (or "Bean") to `PhotosynthesisModel::getFarquharCoefficientsFromLibrary()` and "Sorghum_GEMINI2026" (or "Sorghum") to `PhotosynthesisModel::getC4CoefficientsFromLibrary()`, calibrated from field measurements of well-watered plants in the GEMINI breeding trials at Davis, CA.

## Stomatal Conductance
- Added the BMF library entries "Cowpea", "CommonBean" (or "Bean") and "Sorghum" to `StomatalConductanceModel::getBMFCoefficientsFromLibrary()`, calibrated from porometer surveys of the GEMINI breeding trials at Davis, CA; the documentation also gives their BWB, BBL and Medlyn coefficients and recommended "stomatal_sidedness" values. The sorghum entry is practically insensitive to VPD because the field data showed no VPD response.
- The Ball-Woodrow-Berry, Ball-Berry-Leuning and Medlyn models no longer give a negative stomatal conductance when respiration far exceeds photosynthesis (strongly negative "net_photosynthesis"); the conductance is now floored at zero. A negative "moisture_conductance" made the photosynthesis model print a warning for every such leaf and clip it to zero, and reversed the leaf's transpiration in the energy balance model. Conductances for milder respiration, which lie below gs0 as the models were fitted, are unchanged.

## Solar Position
- Fixed the PAR/NIR split of the measured flux under cloud calibration (`enableCloudCalibration()`): `SolarPosition::getSolarFluxPAR()` and `getSolarFluxNIR()` divided the measured global flux using the PAR fraction of the clear-sky direct beam, which becomes much redder than the global flux at low sun, so PAR was underestimated (and NIR overestimated) by about 10% at a solar zenith angle of 60 degrees, 30% at 80 degrees and 60% at 85 degrees. The clear-sky PAR fraction of the global (direct plus diffuse) flux is now used.
- Added `SolarPosition::getDirectSolarFlux()`, `getDirectSolarFluxPAR()` and `getDirectSolarFluxNIR()`, which give the direct-beam flux perpendicular to the sun for `RadiationModel::setSourceFlux()`, and `getDiffuseSolarFlux()`, `getDiffuseSolarFluxPAR()` and `getDiffuseSolarFluxNIR()`, which give the diffuse flux on a horizontal surface for `RadiationModel::setDiffuseRadiationFlux()`. The documented pattern of giving the radiation model R*(1-f) as the direct flux and R*f as the diffuse flux, with R from `getSolarFlux()` and f from `getDiffuseFraction()`, overestimated the diffuse flux by up to 1/cos(zenith) (2x at a zenith angle of 60 degrees, 6x at 80 degrees) because R is referenced to a surface perpendicular to the sun; the documentation, ProjectBuilder and tutorial 14 now use the new functions.
- **Behavior change:** without cloud calibration, `SolarPosition::getSolarFlux()`, `getSolarFluxPAR()` and `getSolarFluxNIR()` now return the global (direct plus diffuse) flux divided by cos(zenith), as documented, rather than the direct beam only, so they are about 7% higher with the sun overhead and about 35% higher at a zenith angle of 80 degrees. `calibrateTurbidityFromTimeseries()`, which fits this flux to a measured global flux, therefore now returns a larger turbidity than before.
- **Behavior change:** with cloud calibration enabled, the flux functions now raise an error when the measured flux is positive but the sun is so close to the horizon (zenith angle above about 89.6 degrees) that the clear-sky flux is 1 W/m² or less. They previously ignored the measurement and returned the uncalibrated clear-sky flux.
- **Behavior change:** `SolarPosition(UTC_hrs, latitude_deg, longitude_deg, context)` now raises an error for a latitude outside -90 to 90, a longitude outside -180 to 180, or a UTC offset outside -14 to 12 hours. Previously an out-of-range latitude or longitude printed a warning and the site was silently moved to Davis, CA, and the UTC offset was not checked.
- `SolarPosition` now warns when the UTC offset and longitude are more than 3 hours of solar time apart, which usually means that one of them was given in the usual east-positive convention instead of Helios's west-positive one.

## Visualizer
- Added `Visualizer::setCameraUpDirection()` and `Visualizer::clearCameraUpDirection()`, which set the world direction that is up in the image (the camera's roll) instead of the automatic +z/+y choice, and `Visualizer::setCameraPrincipalPoint()`, which places the optical axis at a given pixel, so that the Visualizer can reproduce a real pinhole camera. The documentation of `Visualizer::setCameraFieldOfView()` was corrected: the angle is the vertical field of view, not the width.
- Fixed a camera set with `Visualizer::setCameraPosition()` to the default position, (0,0,2) looking at the origin, being moved without notice to a view fitted to the scene by `plotInteractive()` and `plotUpdate()`. Only a camera that was never set is now fitted to the scene.
- Fixed `Visualizer::setCameraFieldOfView()` called after a frame was rendered having no effect on `printWindow()` and the annotation writers, which reused the previously rendered frame until the camera position or geometry changed.
- Redrawing after displayed geometry changes is much faster: changed primitives are now uploaded to the GPU in a few merged blocks per buffer instead of one upload per primitive per buffer. Previously, moving a plant of about 2900 primitives cost about 220 ms per frame in driver overhead (on macOS).
- Fixed `Visualizer::getWindowPixelsRGB()` throwing "Framebuffer is not complete" for a headless `Visualizer` using the EGL context (Linux with no display server), for example when called after `printWindow()`. It checked whichever framebuffer happened to be bound rather than the offscreen framebuffer it reads, and an EGL context has no default framebuffer.
- Fixed pixel-level outputs of an anti-aliased `Visualizer` (more than one anti-aliasing sample) extending one pixel beyond every edge of every primitive on GPUs whose drivers honor polygon smoothing, such as NVIDIA. This affected `getPixelUUIDs()`, `getDepthImage()`, `getDepthMap()`, and the bounding boxes and segmentation masks written by `writeImageBoundingBoxes()` and `writeImageSegmentationMasks()` (and their `_ObjectData` variants), so they no longer matched the same render without anti-aliasing.

# [1.3.95] 2026-11-03

## Core
- `Context::setTileObjectSubdivisionCount()` now keeps the materials of a tile's sub-patches. A material assigned after the tile was created was replaced by an automatic one, so its data and color override were lost, and the tile's original texture came back. A tile created with a color and later given a textured material raised an error.
- `Context::getObjectTextureFile()` and `Context::objectHasTexture()` now report the texture of the object's first primitive. They returned the texture the object was created with, which was out of date after a material change and was always empty for a polymesh.
- Added `Context::setPrimitiveColorTexture()`, which gives a primitive an image for its color while the texture of its material continues to give its shape. The two must have the same resolution and transparency. It changes the primitive's appearance in the visualizer and in exported files without changing its material or area, or making a radiation model rebuild its geometry.
- `Context::setPrimitiveColor()`, `Context::setPrimitiveTextureFile()`, `Context::overridePrimitiveTextureColor()` and `Context::usePrimitiveTextureColor()`, and the object-level equivalents, no longer alter the automatic material of a primitive created without an explicit material. When the primitive was the only user of that material, the material was edited in place, so primitives created later with the original color or texture silently got the new appearance, including the wrong texture and transparency mask. The edited primitive now moves to the automatic material of its new appearance, and primitives recolored alike share one material instead of each receiving a copy.
- `Context::setPrimitiveColor()`, `Context::setPrimitiveTextureFile()`, `Context::overridePrimitiveTextureColor()` and `Context::usePrimitiveTextureColor()` now copy a material renamed with `Context::renameMaterial()` from an automatic one, such as the leaf and fruit materials PlantArchitecture names, instead of editing it when the primitive was its only user. Primitives created later with the original color or texture, such as leaves grown afterward, are still given the renamed material, so they silently took on the edit.
- Corrected the documentation of `Polymesh::computeVertexNormals()`, which said normals are never generated on load. `Context::loadOBJ()` and `Context::loadPLY()` generate them for a mesh whose file supplies none.
- **Behavior change:** `Context::renameMaterial()` no longer keeps an automatic material's old label as a lookup alias. Renaming an automatic material, as PlantArchitecture does for its organ materials, used to make it the material of every primitive created afterward with the same color or texture, whoever created it: a plain black patch added by another plug-in was given a plant's peduncle material, and with it that material's two-sided flag, which takes precedence over the patch's own `twosided_flag` data. A primitive created later now gets an automatic material of its own, and a renamed material is shared only by the primitives it is assigned to. Deleting a renamed automatic material also left its old label pointing at the deleted material, so the next primitive of that appearance was given a material that no longer existed.
- Added spectral textures, which give a patch or triangle optical properties that vary across its surface: `Context::setPrimitiveSpectralTexture()` lays a class map (a grayscale PNG of integer classes) over the primitive, and a palette registered with `Context::addSpectralPalette()` names the reflectivity and transmissivity spectra of each class. `Context::setPrimitiveSpectralPalette()` switches the palette without changing the primitive's shape. Spectral textures are written and read by `Context::writeXML()` and `Context::loadXML()`.
- Added `helios::readPNGSingleChannel()` and `helios::writePNGSingleChannel()`, which read and write 8-bit and 16-bit grayscale PNG images as integer values without scaling.

## Radiation
- Fixed the OptiX 8 backend accepting ray hits at zero distance, which a ray launched in the plane of a neighbouring surface (such as at the shared edges of tube triangles) can produce. Such a ray was lost and could read past the end of a device buffer. In large scenes this made `RadiationModel::runBand()` fail with "an illegal memory access was encountered" (seen in wheat canopies of about a million primitives, more often with a specular surface layer). Hits at zero distance are now ignored, as in the OptiX 6.5 and Vulkan backends; a primitive lying exactly on another no longer receives radiation from it.
- The radiation model supports spectral textures (`Context::setPrimitiveSpectralTexture()`): each ray leaving a primitive uses the reflectivity and transmissivity of the class at the point it leaves from, so the radiation it absorbs, reflects and transmits follows its class map, and radiation cameras see the class at each pixel (shaded smoothly across facets when camera flux smoothing is enabled). Spectral textures combined with translucent covers or specular surface layers, with constant `reflectivity_[band]` or `transmissivity_[band]` data in a band without thermal emission, or with classes that differ in a band with thermal emission (unless such constant data is given), raise an error.
- The class each radiation camera pixel sees is recorded as global data "camera_[camera]_pixel_spectral_class", and the new `RadiationModel::writeImageSegmentationMasksBySpectralClass()` writes COCO segmentation masks for each class.
- With the Vulkan backend, the direct radiation a primitive reflected or transmitted was assigned to the wrong face when rays from the same primitive reached both of its faces, as from a sphere or other extended source to one side of it. Each face now scatters what reached it; before, one face could receive 10-20% too much, affecting absorbed fluxes, camera images and white balance.
- Corrected the specular surface layer example in the radiation plug-in documentation. Assigning its new `bean_leaf` material to textured leaves removed their texture and increased their area, by 37% on a test bean plant. It also named a material, `bean_mainstem_leaf`, that does not exist.
- `RadiationModel::enableLightModelVisualization()` and `RadiationModel::enableCameraModelVisualization()` now find their model files in the plug-in's `camera_light_models` directory. They looked only in the working directory and the build directory, so they raised an error unless the files had been copied there.
- Calling `RadiationModel::enableLightModelVisualization()` or `RadiationModel::enableCameraModelVisualization()` again now rebuilds the models instead of adding a second set, which the matching disable call then left in the Context. Calling a disable twice, or after some model primitives were deleted, no longer raises an error.
- Fixed `RadiationModel::runBand()` stopping with "The energy to be scattered ... did not decrease" in scenes with a large primitive under a few small reflective ones, such as a single ground patch below young leaves. The ratio q used to sum the scattering iterations beyond the scattering depth was measured from the energy each primitive gathered with its own rays, so with the reduced ray count of a late iteration one ray hitting a small leaf could credit a large primitive with more energy than all the leaves launched. The same noise could also, without an error, inflate the absorption added for those iterations. q is now measured from the energy each primitive launches and the fraction its rays' surfaces scatter again; it cannot exceed the largest reflectivity plus transmissivity in the scene, so the error now occurs only for surfaces that scatter all of what reaches them.

## Parameter Optimization
- Added the `TPE` algorithm (`ParameterOptimization::setAlgorithm(const TPE &)`), a C++ port of the Tree-structured Parzen Estimator sampler from Optuna 5.0.0. It supports FLOAT, INTEGER and CATEGORICAL parameters. For a given seed it evaluates the same parameter values as Optuna up to single-precision rounding, except for INTEGER parameters on x86 CPUs with AVX2 or AVX-512, where NumPy orders tied values differently.
- `ParameterOptimization::run()` now defaults to `TPE` instead of `GeneticAlgorithm` when no algorithm is selected and there are INTEGER or CATEGORICAL parameters, unless there are more than 50 parameters. Existing discrete optimizations relying on the default will give different results and run far fewer evaluations (100, instead of up to 2000), an objective returning NaN now raises an error, and so does setting `read_input_from_file`. Call `setAlgorithm(GeneticAlgorithm{})` to keep the previous behavior.
- `ParameterOptimization::run()` now raises an error if a FLOAT or INTEGER parameter has an infinite `min` or `max`. The bounds were accepted, and the objective could then receive NaN parameter values.

## Plant Architecture
- Added `PlantArchitecture::setPetioleShape()`, which regenerates one petiole of an existing phytomer from its own pitch, curvature, length and the direction it leans, by the rules a new phytomer's petiole is generated with, and rebuilds its leaves on it. A shoot type gives every phytomer the same distribution of these, so until now a plant built or fitted leaf by leaf could only have its petioles prescribed point by point.
- Added `PlantArchitecture::setPetioleLeaflets()`, which rebuilds the leaflets of one petiole with their own count, spacing (`leaflet_offset`), size ratio (`leaflet_scale`) and terminal size (`prototype_scale`). A spacing too large for the count is refused rather than reduced, as a new phytomer silently reduces it.
- Added `PlantArchitecture::setPetioleLeafletAngles()` and `PlantArchitecture::setPetioleLeafShape()`, which rebuild one petiole's leaflets turned by their own pitch, yaw and roll, and with their own blade aspect ratio, curvatures and midrib fold. Both were until now one value for every phytomer of a shoot type.
- Leaflets rebuilt on one phytomer now take their petiolules from their own size and the petiole they sit on. They were sized from the shoot type's leaflets, so a phytomer whose leaflets were rebuilt larger than the type's carried stalks several times too thick on its outer pairs.
- Added `LeafPrototype::leaf_texture_series`, which gives a leaf prototype several texture images so that leaves vary across a plant. Each unique prototype uses one of the images and each leaf keeps the image of the prototype it draws, with no additional random numbers drawn. It is not yet available for leaves built from an OBJ model or a custom prototype function.
- Leaves can now change appearance as they age, such as yellowing and browning as they senesce. `LeafPrototype::leaf_texture_series` lists the images each leaf passes through and `LeafPrototype::leaf_texture_stage_ages` gives the leaf age at which each begins. `PlantArchitecture::setPlantMinimumLeafTextureStage()` moves a whole plant to a later image, for changes that do not follow leaf age. Only the visualizer and exported files show this, since the radiation model uses a texture's transparency but not its color.
- Added the optional output object data "leaf_texture_stage", enabled with `PlantArchitecture::optionalOutputObjectData()`, which gives the image of `LeafPrototype::leaf_texture_series` each leaf currently uses.
- Added `PlantArchitecture::generateLeafTextureStages()`, which makes the images for `LeafPrototype::leaf_texture_series` from an image of the young leaf, so that hand-made images are not required. By default a leaf turns yellow and then brown from its margin inward, and `LeafTextureStageOptions` sets other colors or images and which parts turn first.
- Rebuilt the "rice" library model so that its form follows published measurements of modern semi-dwarf cultivars. A mature plant was a single 37 cm stem with 15 cm leaves; it is now a hill of 13 culms about 0.97 m tall, with distichous leaves up to 43 cm long, a crown at the soil surface, and new leaf textures that yellow and dry as leaves age. **Behavior change:** the shoot type "tiller" is added, the phyllochron is 6 days instead of 2, so panicles appear at about day 78 and begin ripening at about day 91, and a mature plant has about 150,000 primitives instead of about 10,000.
- Replaced the panicle of the "rice" library model with a procedural model in which every spikelet is resolved as its own mesh, instead of 60 copies of a grain model on each of 5 peduncles. The panicle is erect and green at heading, carries hanging anthers at anthesis, and nods with hanging branches as it ripens. **Behavior change:** a culm carries one fruit object instead of 300 grains, and `RiceSpikePrototype()` is replaced by `RicePaniclePrototype()` and `RiceFloweringPaniclePrototype()`.
- The "rice" library model now accepts build parameters, so plants of different genotypes can be built side by side with `PlantArchitecture::buildPlantInstanceFromLibrary()`. "tiller_count" sets the number of tillers, "panicle_type" selects erect through lax panicles, and further keys set panicle size, branching, droop, spikelet size, ripeness and color. See the Procedural Rice Panicle section of the documentation.
- `InflorescenceParameters::inflorescence_maturity_period` can now be zero, for an inflorescence that is already full size when it forms. A negative value still defers to the plant-level fruit maturity threshold; zero previously did as well.
- Replaced the tassel of the "maize" library model with a procedural model in which every spikelet and anther is resolved as its own mesh, instead of 11 copies of a textureless branch model that had no central spike and far oversized orange spikelets. The new tassel is one object with a central spike, branches over its lower part, and anthers hanging below the spikelets; its dimensions and spikelet counts follow published measurements. A default tassel is 39 cm long from its lowest branch, up from about 31 cm, with about 35,000 triangles, up from about 17,000. **Behavior change:** the tassel is one fruit object instead of 11, the maize `inflorescence.flowers_per_peduncle` and `inflorescence.fruit_prototype_scale` are now 1, and a mature plant is about 0.2 m taller at its tassel tip.
- The "maize" library model now accepts build parameters for its tassel, so plants of different genotypes can be built side by side with `PlantArchitecture::buildPlantInstanceFromLibrary()`. "tassel_type" selects few-branched through many-branched forms, and further keys set tassel length, branch number, length, angle and droop, spikelet density and size, and glume and anther size and color. See the Procedural Maize Tassel section of the documentation.
- Corrected the documentation of `PlantArchitecture::initializeNitrogenPools()` and `PlantArchitecture::initializePlantNitrogenPools()`, which described the argument as a leaf nitrogen concentration in g N/g DW. It is the leaf nitrogen content per unit leaf area in g N/m² given to every existing leaf.
- Corrected the carbohydrate model documentation, which gave wrong defaults for `carbon_conductance_down` and `carbon_conductance_up` (0.9 and 0.18; the defaults are 0.95 and 0.475) and for `carbohydrate_pruning_threshold` (0.01; the default is 0.025).
- Corrected a comment in the nitrogen model documentation's example, which said the Photosynthesis plug-in reads `nitrogen_stress_factor`. It does not; calling code must apply it.
- Fixed fruit being built as two-sided surfaces. Fruit materials kept the default two-sided flag, which overrides the `twosided_flag` primitive data, so the inside faces of a closed fruit (a grape berry, an apple) exchanged radiation with each other: the radiation model added roughly the fruit's own emission to its absorbed longwave, and the energy balance counted emission and heat exchange on both faces, which pulled fruit temperatures toward the air temperature. The closed, outward-facing parts of every fruit are now given one-sided copies of their materials, labelled `<material>_closed`; open parts such as a calyx, stem or pod keep their two-sided material.
- Fixed the nitrogen model leaving young leaves permanently depleted under nitrogen limitation. A leaf that expanded while the plant had no nitrogen to give it was diluted by its own growth and, once fully expanded, could be topped up only from uptake, never from remobilization, so a nitrogen-limited "wheat" plant ended with its flag leaf at about half the nitrogen per area of the leaves below it, inverting the canopy profile seen in the field. `PlantArchitecture::advanceTime()` now also remobilizes nitrogen from older leaves to younger fully expanded leaves below `NitrogenParameters::target_leaf_N_area`, after the demand of expanding leaves and fruit is served.
- Organs grown after a plant is built are now given the plant's named materials explicitly, one per kind of organ and appearance, so edits made to those materials (`Context::setMaterialColor()` and so on) still reach new organs without relying on the Context's former automatic-label alias. Organs of different kinds no longer share a material because they happen to have the same color: the stems of every shoot type used the material of whichever was named first (for example `almond_trunk_stem`), so editing it recolored the others. Each shoot type's stem, petiole and peduncle now has its own material.
- Library plants are now named for their model while they are built. They were built under the name "custom" and their `custom_` materials renamed afterward, which also renamed the `custom_` materials of any manually built plant already in the Context to the library model's name.

## Leaf Optics
- Added `LeafOptics::runFromObjectData()`, which gives each leaf the spectra for the value of one of its object data, using one set of PROSPECT properties per value. With the new "leaf_texture_stage" object data from PlantArchitecture, leaves that change appearance as they age can have the optical properties of each stage, so that the radiation model sees the change as well.
- Corrected the documentation of `LeafOptics::run()`, which said nitrogen spectrum bins are placed at quantiles. They are spaced evenly across the range of nitrogen values.

## Plant Hydraulics
- Removed the documentation's statement that non-steady-state mode is under construction.

## Synthetic Annotation
- Corrected the documentation of instance segmentation, which described un-occluded masks with one rendering per object. Masks give each object's visible extent and come from a single rendering of the scene, so disabling them does not save a rendering pass.

# [1.3.94] 2026-10-30

## Core
- Added `Context::splitTubeObject()`, which splits a tube object in two at a node. The upper segments move to a new tube object with their existing primitives, colors, texture coordinates and primitive data, and the new object gets a copy of the original's object data.
- `Context::setPrimitiveTextureFile()` now loads the texture and updates the primitive's solid fraction and area. A texture the Context had not already loaded was reported as having no transparency channel, so the radiation model traced the primitive as fully opaque, and the area stayed that of the previous texture. A file that does not exist now raises an error, and the method is no longer `const`.
- `Context::assignMaterialToPrimitive()` and `Context::assignMaterialToObject()` now mark the primitive as changed and update its solid fraction and area when the new material's texture differs. The visualizer and radiation model could keep using the old material's appearance and transparency mask. Assigning a material without a texture to a textured primitive now gives it the full area of its solid surface, rather than leaving the area of the texture it lost.
- `Context::setMaterialColor()`, `Context::setMaterialTexture()`, `Context::setMaterialTextureColorOverride()`, `Context::deleteMaterial()`, and `Context::addMaterial()` when it overwrites a material, now update the primitives using the material. They were not marked as changed, so the visualizer and radiation model could keep using the old color, texture or mask, and a new texture did not update the primitives' solid fractions or areas.
- `Context::loadXML()` now restores the opaque area of primitives whose texture comes from a material. They were loaded with the full area of the patch or triangle, so transparent parts of the texture were counted in `Context::getPrimitiveArea()`.
- `Context::queryTimeseriesData()` now returns the stored value when queried by date and time at an exact sample time. For some sampling intervals (e.g. 2 or 4 hours), a stored 0 could come back as a tiny non-zero value such as -1.42e-14, which made `SolarPosition` flux methods raise a "negative measured flux" error at sunset when cloud calibration was enabled.

## Plant Architecture
- Added `PlantArchitecture::prunePlantsByPlane()`, which cuts plants across a plane, as in a hedging pass. Internodes, petioles and peduncles that cross the plane are cut, taking with them everything they bear. Shoot cuts snap to the last node short of the plane. By default the trimmed material is deleted. It can instead be kept in the Context, detached from the plant, and returned as connected fragments, for example to hand to a physics simulation.
- Added `PlantArchitecture::getPrimitiveOrganLocation()`, which maps a Context primitive, for example one hit by a ray or a LiDAR beam, to its plant, shoot, phytomer (node) and organ (internode, petiole, leaf, peduncle, flower or fruit), with the petiole, leaf and floral bud indices where they apply. For an internode primitive it gives the phytomer whose internode the triangle belongs to. Also added the bulk form `getPrimitiveOrganLocations()`, `getObjectOrganLocation()`, and `isPlantPrimitive()` for filtering out primitives that are not part of a plant. Lookups take constant time and stay current through growth, pruning and other edits.
- `PlantArchitecture::pruneBranch()` can now keep the removed material in the Context, detached from the plant, and returns its object IDs, as `prunePlantsByPlane()` does. Its return type changed from `void` to `std::vector<uint>`; existing calls are unaffected.
- Added `PlantArchitecture::pruneBranchAtPrimitive()`, which prunes a shoot at the node of a given internode primitive, for example the one a pruning tool's ray hit.
- Added `PlantArchitecture::getPlantSkeletonSegments()`, which returns the centerline segments of a plant's internodes, and optionally its petioles and peduncles, with their radii and the organ each belongs to, for proximity tests against the plant's skeleton.
- Removed from the public API the helpers added in 1.3.93 for building organ prototypes from build parameters: `buildSorghumPanicle()`, `SorghumPanicleParameters`, `GrapeClusterParameters`, `sorghumTillerCount()`, `getBuildParameterValue()` and `getBuildParameterIntegerValue()`. The sorghum panicle and grape cluster are still set through the build parameters passed to `PlantArchitecture::buildPlantInstanceFromLibrary()`, which are unchanged.
- Recalibrated the library "wheat" model against field measurements. Its blades were about three times too large: the flag leaf was 32 cm long, 3.1 cm wide and 68 cm² against a typical 20 cm, 1.3 cm and 19 cm², so one plant carried 600 cm² of leaf. It now builds a 21 cm, 19.5 cm² flag leaf on a culm of about 120 cm², with the lowest blade about 10 cm. Each blade now begins at the top of its leaf sheath rather than at its culm node: the lowest blade emerges 1.5 cm above the soil instead of below it, and the flag leaf at 0.54 m instead of 0.38 m, on a plant still 0.83 m tall. The peduncle is now 0.32 m, about 40% of plant height, with 0.155 m of it showing above the flag-leaf sheath, where the whole 0.1 m peduncle was exposed before. Development is about three times slower. Leaves appear every 6 days instead of 2, so the eight leaves are out by about day 45 instead of day 14, and the ear reaches full size about 12 days later.
- The library "wheat" model can now tiller, through the build parameter "tiller_count" (0-4, default 0) passed to `PlantArchitecture::buildPlantInstanceFromLibrary()`. Tillers T1 to T4 grow from the axils of the lowest main-stem leaves, one per phyllochron starting as main-stem leaf 3 appears. Each has one leaf fewer than the main stem for every main-stem leaf below it and ends in an ear, using the new "tiller" shoot type.
- Leaves with `LeafPrototype::flexibility` now droop under real gravity instead of along their own prototype frame's -z. Before, a leaf that left the stem pitched upward could bend at most 90 degrees from its starting direction. A grass leaf emerging nearly vertical from the whorl therefore stopped just below horizontal and could never arch over and hang. `deformLeafLattice()` takes the gravity direction as a new optional last argument, defaulting to the frame's -z. The deflection is now solved to equilibrium rather than stopping after a fixed four passes. Those four passes fell short of equilibrium on very flexible blades. At the stiffness taper of 150 used by the library maize, sorghum and wheat, they were exact up to a flexibility of 6. At 14, which those species' oldest leaves reach through ageing, the tip was 7% of the blade length short of equilibrium. Beyond about 20 the four passes could leave a blade less drooped than a stiffer one. Leaves of those species also now droop further where they leave the stem pitched upward.
- The build parameters of a library plant can now be drawn from distributions, so the plants of a canopy differ, for example in their number of tillers. `PlantArchitecture::buildPlantInstanceFromLibrary()` and both `buildPlantCanopyFromLibrary()` overloads accept a `std::map<std::string, BuildParameterDistribution>`, with constant, uniform, truncated normal and weighted discrete distributions. A parameter that shapes the plant, such as "tiller_count" or "trunk_height", is sampled once for each plant. A parameter that shapes its flowers and fruit, such as "berry_diameter", is sampled once for each flower and fruit prototype, and plants given the same distributions share one set of prototypes. A distribution that reaches outside its parameter's valid range, or a non-integer distribution for a parameter that counts something, throws before any plant is built. Added `PlantArchitecture::getPlantOrganBuildParameters()`, and `writePlantStructureXML()` saves the distributions of the flower and fruit parameters. **Behavior change:** a build parameter argument written as an empty `{}` no longer compiles, because it matches both overloads; omit the argument instead.
- Fixed `PlantArchitecture::readPlantStructureXML()` occasionally rebuilding a shoot along a different path than the plant that was written. Where an internode was almost exactly horizontal, the reloaded shoot could take a gravitropic turn of a different size, leaving the rest of the shoot up to about 2 cm from where it was on a few in every thousand "almond" plants. `writePlantStructureXML()` now records `<gravitropic_angles>` for each internode; files written before this tag existed still load, as before.

## Boundary-Layer Conductance
- Added the "Graefe" boundary-layer conductance model, a port of Jan Graefe's leaf-boundary-layer package (https://github.com/Code4Plants/Leaf-Boundary-Layer), which extends the free-convection model of Graefe et al. (2022) for inclined elliptical leaves to forced and mixed convection. It resolves the two faces of a leaf separately (the stable and unstable faces under free convection, and the windward and leeward faces in wind), includes the laminar-turbulent transition, and gives the conductances to heat, water vapor and CO2 of each face. It reads the new optional primitive data "wind_direction", "turbulence_intensity", "air_pressure", "leaf_length" and "leaf_width"; by default the leaf size and orientation come from the primitive's parent object.
- `BLConductanceModel::run()` now also writes the per-face conductances "boundarylayer_conductance_front", "boundarylayer_conductance_back", "boundarylayer_conductance_vapor_front", "boundarylayer_conductance_vapor_back", "boundarylayer_conductance_CO2_front" and "boundarylayer_conductance_CO2_back" for every model. Models other than "Graefe" split their conductance equally between the faces, so their results in the energy balance, photosynthesis and stomatal conductance plug-ins are unchanged.
- Corrected the "InclinedPlate" model, whose conductances for two-sided leaves were roughly half what they should be.
  - **One face only:** The Chen et al. (1986) correlations give the heat transfer of one face, but the result was used as the conductance summed over both faces.
  - **Angle reference:** The inclination angle was measured from the horizontal rather than from the vertical, so nearly horizontal leaves used the correlation for vertical and inclined plates, and vertical leaves used the one for horizontal plates.
  - **F1 coefficient:** It used 0.399, as printed in the paper, rather than 0.339 from the Churchill and Ozoe (1973) correlation the paper cites, which made forced convection about 18% too high.
  - **Per-face values:** The model now gives each face its own conductance. On a nearly horizontal leaf, buoyancy assists the flow on the face it rises from and opposes it on the other.
  - **Wind along the slope:** With the new optional primitive data "wind_direction", buoyancy opposes wind blowing down the slope of a heated leaf. Strongly opposing buoyancy, which previously could give NaN, now gives the face's free-convection value.
  - **Effect:** For a horizontal two-sided 8 x 4 cm leaf at 0.5-5 m/s, the summed conductance is now about 1.7 times its previous value.
- Corrected the boundary-layer conductance plug-in documentation, which said the default length scale is the square root of the primitive's area; it is the square root of the area of the primitive's parent object (for example, the tile object forming a leaf) when there is one.
- `BLConductanceModel::setBoundaryLayerModel()` now raises an error for an unknown model name. Previously it printed a warning and left the model unchanged, so a misspelled name such as "ground" silently used the default "Pohlhausen" model.

## Radiation
- **Behavior change:** the default scattering depth of a radiation band is now 3 instead of 0, so surfaces given a reflectivity, transmissivity, or emissivity below 1 now scatter without a call to `RadiationModel::setScatteringDepth()`. Previously such properties were ignored, with a warning, and every surface absorbed all the radiation it intercepted. Bands in which no surface reflects or transmits give the same results as before, with negligible extra run time. To restore the old behavior for a band, call `setScatteringDepth(band, 0)`. The scattering depth of SIF excitation bands (`SIFCameraProperties::excitation_scattering_depth`) still defaults to 0.
- Corrected the reflectivity of a band without wavelength bounds whose primitives use "reflectivity_spectrum" and which a camera with a spectral response sees. When the source or diffuse radiation had a spectrum, the reflectivity was scaled by the magnitude of the camera response, for example to 20-40% of its true value with the "iPhone12ProMAX" response, so surfaces absorbed too much radiation in these bands.
- Added specular surface layers, which make the reflection, transmission and emission of a surface depend on angle, as a leaf's waxy cuticle does. A layer is set with the primitive or material data "specular_roughness" (GGX roughness, 0.05 to 1), "specular_n" (refractive index, default 1.5) and "specular_n_<band>", and it reflects direct radiation from sources into a Fresnel + GGX lobe around the mirror direction, in both the radiative fluxes and camera images. The given reflectivity and transmissivity are the totals at normal incidence, so `RadiationModel::runBand()` raises an error if a band's reflectivity is below what the layer alone reflects at normal incidence or its emissivity is above 1 minus that amount (0.96 for a refractive index of 1.5).
- **Behavior change:** the primitive data "specular_exponent" and "specular_scale" are no longer supported, and `RadiationModel::runBand()` raises an error if a primitive or its material has them. The Blinn-Phong highlight they controlled appeared only in camera images and added energy on top of the diffuse reflection. Use "specular_roughness" instead; an exponent k corresponds roughly to a roughness of sqrt(2/(k+2)).
- Added `RadiationModel::enableEmissionReferenceField()` and `RadiationModel::disableEmissionReferenceField()`, which trace a band's emission as its departure from a uniform blackbody field. Absorbed fluxes are the same on average, an isothermal scene with mixed surface properties is in exact radiative equilibrium at any ray count, and the ray-sampling noise scales with the temperature differences in the scene. The option is off by default, since it can raise the noise by about 5-10% on leaves in an open canopy under a cold sky, and `runBand()` raises an error for a band without emission, scattering or diffuse rays, or one with translucent covers or SIF emission.
- Fixed direct and diffuse radiation passing through a surface where it meets another. A ray launched very close to an adjacent surface, within up to about 0.1 mm depending on the ray type and backend, could pass through it, so the inside of a closed box could receive radiation from outside: several W/m² on average in a 1 cm box under a sun and sky of 1000 W/m² each.
- Fixed the sky seen by radiation cameras when atmospheric conditions are set (e.g. by `SolarPosition::setAtmosphericConditions()` with `SolarPosition::updatePragueSkyModel()`). It was rendered π times too bright or more, its angular pattern (horizon and circumsolar brightening) was averaged over the band's diffuse spectrum instead of the camera's spectral response, and every camera saw the sky weighted by the spectral responses of the alphabetically first camera. Each camera now sees the Prague sky radiance through its own spectral response, so sky pixels are darker and images that include sky expose differently under "auto" exposure.
- Fixed the circumsolar brightening of the sky seen by radiation cameras when the Prague sky model is used with no collimated or sun sphere source that has a flux in the bands being run. It surrounded the zenith rather than the sun direction of the sky model, which the diffuse radiation already used.
- `RadiationModel::runBand()` now raises an error when global data "prague_sky_valid" is set but "prague_sky_spectral_params" does not exist. Previously, in a band with no diffuse radiation, a camera silently saw a black sky.
- **Behavior change:** without the Prague sky model, radiation cameras now see the diffuse sky that lights the scene - the band's flux from `RadiationModel::setDiffuseRadiationFlux()` with its angular distribution (isotropic, or the power law of `RadiationModel::setDiffuseRadiationExtinctionCoeff()`) - weighted so that a white surface under it looks as bright as the sky. Previously the sky was black unless atmospheric conditions were set, in which case a fixed approximate blue sky unrelated to the scene's lighting was shown with a warning. Images that include sky are therefore brighter, and expose differently under "auto" exposure.
- **Behavior change:** a `reflectivity_spectrum` or `transmissivity_spectrum` label, or a camera spectral response, that is not in the Context is now loaded from the radiation plug-in's spectral libraries when it is one of theirs, and raises an error naming the label when it is found nowhere or names global data that is not a spectrum. Previously these cases printed a warning or nothing (hidden by `RadiationModel::disableMessages()`) and used a reflectivity or transmissivity of 0 or a flat camera response, so scenes whose spectral libraries were not loaded with `Context::loadXML()` rendered black.

## Project Builder
- A `<scattering_depth>` of 0 in the radiation block of the project XML file now turns scattering off. It was previously treated like a missing value, which left the radiation model default in place. A missing value now gives the radiation model default of 3, where it previously gave no scattering and a warning.
- A `<ground_reflectivity_spectrum>` in the radiation block of the project XML file that is not yet in the Context is now assigned to the ground, so the radiation model loads it from its spectral libraries or raises an error naming it. Previously it printed a warning and left the ground black, even for a library spectrum such as "soil_reflectivity_0000" when the project did not list the library file.

## Collision Detection
- Added exact capsule proximity queries: `CollisionDetection::findMinimumCapsuleDistance()` returns the smallest gap between a set of capsules (line segments with a radius) and the primitives in the BVH, with an optional early exit for a quick clearance test, and `findPrimitivesNearCapsule()` / `findPrimitivesNearCapsules()` return every primitive within a given gap of a capsule. Unlike `findCollisions()` and `findCollisionsWithinDistance()`, which compare bounding boxes and centroids, they measure the distance to the actual triangle and patch geometry.

## Visualizer
- `Visualizer::LIGHTING_PHONG_SHADOWED` now renders shadows with cascaded shadow maps and real soft-edge filtering, so close-up shadows are smooth instead of blocky, stair-stepped, and speckled with self-shadowing dots, and shadow edges no longer shimmer as the camera moves. Shadows from geometry above or outside a low camera's view are no longer dropped, and shadowing reaches the farthest geometry in view rather than stopping at a distance set by the camera's height.

## Energy Balance
- The latent heat flux now uses the boundary-layer conductance to water vapor of each face, from primitive data "boundarylayer_conductance_vapor_front" and "boundarylayer_conductance_vapor_back" when present, with each face's stomata in series with its own boundary layer. Previously both faces were given half of 1.08 times "boundarylayer_conductance". "stomatal_sidedness" is now defined as the fraction of the stomata on the front face (the face the primitive normal points out of, which is the upper face of PlantArchitecture leaves); some documentation called it the fraction on the lower face, which made no difference while both faces had the same conductance.

## Photosynthesis
- The CO2 supply conductance now uses the boundary-layer conductance to CO2 of each face, from primitive data "boundarylayer_conductance_CO2_front" and "boundarylayer_conductance_CO2_back" when present, with "stomatal_sidedness" the fraction of the stomata on the front face. Previously both faces were given half of 1.08/1.37 times "boundarylayer_conductance".

## Stomatal Conductance
- The leaf-surface humidity and CO2 concentration now use the boundary-layer conductances to water vapor and CO2 of each face, from primitive data "boundarylayer_conductance_vapor_front"/"_back" and "boundarylayer_conductance_CO2_front"/"_back" when present, with "stomatal_sidedness" the fraction of the stomata on the front face. A face that has stomata but a boundary-layer conductance that is not positive is now an error.

# [1.3.93] 2026-10-24

## Plant Architecture
- Replaced the sorghum panicle (`SorghumPaniclePrototype()`, used by the "sorghum" library model) with a procedural model in which every grain is resolved as its own mesh with a pair of glumes, borne on racemes along a branched rachis, instead of textured seed tubes around a textured ellipsoid. The new `buildSorghumPanicle()` builds a panicle from a `SorghumPanicleParameters` structure whose head length, branch length profile and angles, compactness, grain count, size and color, and glume coverage and color span compact, semi-compact and loose genotypes; `SorghumPanicleParameters::compact()` and `SorghumPanicleParameters::loose()` give the two ends of the range. A default panicle is 25 cm long with 2000 grains and about 44,000 triangles, up from about 8,600. Each library model now generates 3 panicle prototypes instead of 1. The rachis now has the peduncle's diameter and cross-section where the two meet, and the sorghum peduncle now shades from the culm color at its base to the rachis color at the head. **Behavior change:** the prototype is now built in meters, so `inflorescence.fruit_prototype_scale` for the sorghum model is 1 instead of 0.18; custom sorghum parameters that set this value must be updated.
- A peduncle that continues the culm (a terminal inflorescence on a herbaceous stem, the same peduncles whose radius is matched to the culm tip) now blends in color from the internode color at its base to `peduncle.color` at its top, so it meets the culm without a color step. Library models whose peduncle color equals their internode color (maize, rice, wheat and others) are unchanged; peduncles at the shoot tips of "bean", "cowpea" and "strawberry", whose peduncle color differs slightly from their stem color, now start from the stem color.
- Rebuilt the grapevine fruit cluster (`GrapevineFruitPrototype()`, used by the "grapevine_VSP" and "grapevine_Wye" library models) to match a mature Cabernet Sauvignon cluster. Clusters are now conical, about 12 cm long and 7 cm wide, with 75-105 tightly packed berries about 12 mm in diameter and sometimes a wing. Previously they were loose, roughly cylindrical stacks of about 55 berries 20 mm in diameter, about 20 cm long. Each library model now generates 5 different cluster prototypes instead of 1, and the triangle count per cluster is about the same as before. **Behavior change:** the prototype is now built in meters, so `inflorescence.fruit_prototype_scale` for these models is 1 instead of 0.04; custom grapevine parameters that set this value must be updated.
- The "apple" and "apple_fruitingwall" library models now bear their flowers and fruit where an apple does. Previously nearly all fruit hung singly from the leaf axils of one-year-old long shoots, spread evenly along their length, and none was borne on older wood. A new "spur" shoot type grows from a fifth of the lateral buds on year-old wood that do not grow a long shoot and ends each year in a cluster of five or six flowers. Axillary flower buds of a long shoot now occur only below its three most distal nodes and above the four basal nodes of each season's growth. Each flower now sets fruit independently, and pedicels are 2.5 cm long. In a four-year-old "apple" tree about 60% of the fruit is now on spurs, with total fruit and the number of long shoots about the same as before.
- The "apple" and "apple_fruitingwall" library models now have leaves of about 30 cm^2 (spur leaves about 22 cm^2) rather than about 55 cm^2 (`prototype_scale` 0.12 to 0.09), and recalibrated wood diameters. A four-year-old "apple" tree, about 4.5 m tall and 2 m across, now has a trunk about 9 cm in diameter rather than 10.5 cm, matching unpruned trees of that size, scaffolds about 0.6 of the trunk diameter rather than 0.9, and a leaf area index of about 2.2 at a 4.5 m x 2.5 m spacing; a two-year-old "apple_fruitingwall" tree has a trunk about 3 cm in diameter rather than 7.6 cm. Both models start from a 1.6 cm nursery-tree trunk, and the `girth_area_factor` of every shoot type is lowered.
- Fruit of the "apple" and "apple_fruitingwall" library models now hangs closer to straight down (`fruit_gravity_factor_fraction` 0.5 to 0.7), so fruit at spur tips sits less among the spur leaves.
- Fruit of the "apple" and "apple_fruitingwall" library models is now about 8 cm across rather than 10 cm (`fruit_prototype_scale` 0.1 to 0.08).
- The "apple" and "apple_fruitingwall" library models now form flower buds according to the light the node received in the previous summer: a cluster in deep shade forms no flowers, one in partial shade keeps a proportional share, and one in full light keeps all of them. Fruit is now borne more in the outer and upper crown, and a four-year-old "apple" tree carries about 30% fewer fruit.
- Fixed spent terminal flower clusters of tree library models flowering again every spring. At each break of dormancy, every terminal flower bud on a shoot whose tip was still growing was revived, including the clusters of past seasons that the shoot had since grown past, and buds removed by a phytomer callback. Older shoots and spurs therefore carried one extra flower cluster per year of age, concentrating flowers and fruit on old wood in the lower and inner crown; a four-year-old "apple" tree now carries about 15% fewer flowers. All library models whose shoots form terminal flower buds over winter are affected.
- Fixed `fruit_gravity_factor_fraction` being undone for fruit whose peduncle is far from vertical. Gravity was applied as a pitch before the fruit was turned about its peduncle by the peduncle roll and the spread of a multi-fruit inflorescence, so a fruit on a horizontal peduncle with a quarter-turn roll ended up horizontal however strong its gravity factor; this affected the "apple", "apple_fruitingwall", "strawberry", "bean", "soybean", "cowpea", "asparagus" and "cherrytomato" library models. Gravity is now applied last, turning the fruit about a horizontal line through its base, and is saved with each fruit by `writePlantStructureXML()`; files written by earlier versions load with their fruit oriented as before.
- Added `PlantArchitecture::getSeasonPeakLightExposureAtPoint()`, which reads light exposure from the shadow grid captured at the plant's most recent seasonal peak canopy. Unlike `getShadowLightExposureAtPoint()`, it still reports the past summer's shade through dormancy.
- `PlantArchitecture::writePlantStructureUSD()` and `PlantArchitecture::writePlantGrowthUSD()` now raise an error naming the missing file when a texture used by the plant does not exist. Previously the export silently wrote the original path into the `.usda` file, so the textures were missing when the file was opened, with no error reported.
- `PlantArchitecture::setPlantBasePosition()` now moves a plant that already has shoots: its geometry, stored organ positions, per-plant attraction points and cached shading state are translated to the new base, and later growth continues from there. Previously it only changed the reported base position, leaving the existing plant where it was, so `getPlantBasePosition()` no longer matched the geometry. Code that moved a plant by translating its objects in the Context and then called `setPlantBasePosition()` must drop the manual translation, or the plant will be moved twice.
- The build parameters passed to `PlantArchitecture::buildPlantInstanceFromLibrary()` and `buildPlantCanopyFromLibrary()` can now set the flowers and fruit of a library plant, not only its training system, so plants of different genotypes can be built side by side. The "grapevine_VSP" and "grapevine_Wye" models accept "berry_diameter" and "cluster_berry_count", and the "sorghum" model accepts "panicle_type" (compact, semi-compact or loose) together with keys for the panicle form, grain count, size and color, and glume size and color (see `SorghumPanicleParameters::fromBuildParameters()`). A plant keeps all of its build parameters as it grows; they are copied by `duplicatePlantInstance()`, saved by `writePlantStructureXML()`, and returned by the new `PlantArchitecture::getPlantBuildParameters()`. Plants that differ only in parameters that do not shape their flowers and fruit, such as trellis or training parameters, share their flower and fruit prototypes. Added `PlantArchitecture::getPlantModelBuildParameterNames()`, which lists the parameters a model accepts.
- The "sorghum" library model can now tiller. The build parameter "tiller_count" (0-6, default 0) gives a plant tillers growing from the axils of its lowest leaves, added in the order T3, T4, T2, T1, T5, T6. Each tiller emerges about 9 days after its subtending leaf, has one leaf fewer than the main stem for each main-stem leaf below its own, ends in a panicle, and leans out over its subtending leaf at 10-20 degrees from vertical by maturity. With the default of 0 the plant has no tillers, as before.
- Fixed the `shoot_node_index` passed to a phytomer creation function (`PhytomerParameters::phytomer_creation_function`) for the phytomers a shoot is created with. Each was given the shoot's final node count instead of its own position along the shoot, so the first phytomer of every shoot was given 1, the same as the second, and every node of a shoot created with several phytomers (such as a library tree's trunk and scaffolds) was treated as its top node. Library models whose creation functions vary by node now apply those rules to these phytomers: the four basal trunk and scaffold nodes of "walnut", the basal node of each "pistachio" shoot, and the basal nodes of "apple" and "apple_fruitingwall" growth units built with the tree no longer flower or branch; the three initial leaves of "butterlettuce" are angled by position; and the first leaf of each shoot of the grasses and other models with size ramps is sized as the lowest leaf. Custom creation functions that worked around this by reading `Phytomer::shoot_index.x` are unaffected.
- Fixed leaves on the uphill side of a tilted stem being turned over. When a stem within 45 degrees of vertical leans by more than a leaf's petiole angle off it, the petiole of a leaf on its uphill side still leans downhill, past vertical; the leaf was posed from that direction and came out upside down, curling back toward the stem instead of arching away from it. This was most visible on the flag leaf, whose petiole is set 5 degrees off the stem, on any stem tilted more than that, such as the tillers of the "sorghum" model. Leaves on stems closer to horizontal are unchanged.
- A leaf can now have no petiole at all, as the leaf of a grass does, by giving it a petiole length (`PhytomerParameters::petiole.length`) of exactly 0. Such a leaf sits at the node, `leaf.pitch` is its angle off the internode (zero or negative), and its blade is posed in the frame of its stem, with its upper face toward the stem, however the stem is tilted; the other petiole parameters are not used. A positive leaf pitch or a compound leaf on such a phytomer raises an error. `writePlantStructureXML()` saves which leaves have no petiole. **Behavior change:** a petiole length of 0 was previously treated as a minimal petiole posed like any other; a plant string (`generatePlantFromString()`) whose `Leaf()` has no `Petiole()` now also gives leaves without a petiole.
- **Behavior change:** The leaves of the "maize", "rice", "sorghum" and "wheat" library models now have no petiole, rather than a short undrawn one, so each grass leaf leaves its culm at the node instead of 2 mm (sorghum) to 1 cm (maize, rice) above it, and their former `petiole.pitch` distributions are now their `leaf.pitch` distributions. Leaves on tilted culms, such as sorghum tillers, now face their culm instead of being partly turned over. The flag leaves keep their angles off the culm (maize 23, rice 5, sorghum 30, wheat 33 degrees), now set by each model rather than by the general near-zero pitch of the last petiole on a shoot, which no longer applies to leaves without a petiole. Code that changes the leaf angle of these models must now change `leaf.pitch` instead of `petiole.pitch`.
- **Behavior change:** The lowest six main-stem internodes of the "sorghum" library model now form an 8 mm-per-internode crown at the soil surface, from which the lowest leaves and the tillers emerge, and the next two internodes are transitional. Previously the lowest internodes were 4.5-6.9 cm long, so the lowest leaves were spread over the bottom 27 cm of the stem. The plant is about 36 cm shorter: the main stem is now 0.98 m tall at maturity instead of 1.34 m.
- **Behavior change:** Flower and fruit prototype functions (`InflorescenceParameters::flower_prototype_function` and `fruit_prototype_function`) now take the build parameters of the plant as a final `const std::map<std::string, float> &` argument. A custom prototype function must add this argument, which it may ignore, or it will no longer compile.
- **Behavior change:** `PlantArchitecture::buildPlantInstanceFromLibrary()` and `buildPlantCanopyFromLibrary()` now raise an error listing the accepted names when given a build parameter that the plant model does not accept. Previously an unrecognized name, such as a misspelling, was silently ignored and the default used.
- **Behavior change:** Build parameters that count something, such as "num_scaffolds", must now be whole numbers; a fractional value raises an error. Previously "num_scaffolds" was truncated, so 3.9 gave 3 scaffolds.
- Fixed a NaN build parameter being accepted as within range by `PlantArchitecture::buildPlantInstanceFromLibrary()`. It now raises an error naming the parameter; previously a NaN "trunk_height" for "grapevine_VSP", for example, failed later with an unrelated `vector` exception.
- Corrected the documented default trunk heights and scaffold angles of the "almond", "almond_independence", "apple" and "walnut" library models and the scaffold angle range of "walnut", which did not match the values the models use.
- `PlantArchitecture::getPlantBasePosition()` now returns the stored base position of a plant that has no shoots yet instead of raising an error, and its error for a nonexistent plant now names `getPlantBasePosition` rather than `setPlantBasePosition`.

## Stomatal Conductance
- **Behavior change:** `StomatalConductanceModel::getBMFCoefficientsFromLibrary()` and all three `setBMFCoefficientsFromLibrary()` overloads now raise an error naming the species and listing the valid names when the species is not in the library. Previously an unrecognized name, such as a misspelling, printed a warning and silently used the Almond coefficients.

## Weber-Penn Tree
- `WeberPennTree::loadXML()` now reads the optional `<LeafShape>` tag into `WeberPennTreeParameters::LeafShape`, which defaults to 0 when the tag is omitted. Previously the tag was ignored and `LeafShape` was left uninitialized for every tree, including the built-in library trees. The value is stored but does not affect the tree geometry.

## Leaf Optics
- Corrected the documented defaults of `LeafOpticsProperties_Nauto::reassignment_threshold` and `min_reassignment_change` (0.0 and 0.05 g N/m^2, not 0.30 and 0.3), and removed the setting of `reassignment_threshold = 0.30` from the nitrogen-mode example.

## Energy Balance
- **Behavior change:** The canopy airspace model (`EnergyBalanceModel::enableCanopyAirspaceModel()`) now applies Monin-Obukhov stability corrections to the aerodynamic resistance above the canopy and to the eddy diffusivity at the canopy top, using the Obukhov length implied by the canopy-to-reference air temperature and humidity difference. Previously it assumed neutral stability, which overestimated the resistance over a canopy warmer than the air (daytime) and underestimated it over one cooler than the air (night), so daytime canopy air temperatures came out too warm and nighttime ones too close to the reference air. The correction is on by default and can be turned off with `EnergyBalanceModel::disableCanopyAirspaceStabilityCorrection()`; the model also writes global data "friction_velocity" and "canopy_stability_parameter".
- Fixed thermal emission in `EnergyBalanceModel::run()` when an emitting radiation band has wavelength bounds. The radiation model emits only the in-band share of the blackbody spectrum in such a band, but the energy balance always emitted the full broadband epsilon*sigma*T^4 using the emissivity of the first emitting band, so a thermal spectrum split among bounded bands with different emissivities gave wrong temperatures (32 K too warm at radiative equilibrium for a surface with emissivity 0.6 below 8 um and 0.95 above). Emission is now sigma*T^4 times the sum over the emitting bands of each band's emissivity and blackbody fraction.
- Fixed `EnergyBalanceModel::run()` using the primitives' `emissivity_<band>` for an emitting band whose scattering depth is 0. The radiation model treats surfaces in such a band as black and emits sigma*T^4, so the energy balance under-stated emission and over-stated temperature (e.g., by 15 K at radiative equilibrium for an emissivity of 0.8); it now uses an emissivity of 1 for such bands, as the radiation model does.
- **Behavior change:** `EnergyBalanceModel::run()` now raises an error when its emitting radiation bands do not account for the blackbody spectrum once, i.e., when bounded emitting bands overlap, when they hold less than 95% of the emission (e.g., an 8-14 um thermal camera band as the only longwave band), or when more than one band without wavelength bounds emits, or one emits alongside a bounded thermal band. Previously it warned and used the first band's emissivity, and the absorbed longwave radiation was counted twice or only partly.

## Radiation
- `RadiationModel::runBand()` now records the scattering depth of each band in global data `scattering_depth_<band>` (uint) and the wavelength bounds of each band that has them in `wavelength_bounds_<band>` (vec2, nm), which the energy balance model uses to match its thermal emission to that of the radiation model.
- Corrected the documentation of `RadiationModel::applyCameraImageCorrections()`, which described it as applying gamma compression. It applies lens flare (if enabled), brightness/contrast and saturation to the linear pixel data; the sRGB gamma curve is applied when `RadiationModel::writeCameraImage()` writes an RGB image. The description of the `image_processing` camera metadata was corrected to list the fields actually written.

# [1.3.92] 2026-10-20

## Core

- Fixed the `.dat` files written by `Context::writeOBJ()` for `primitive_dat_fields` having their rows out of order with the faces of the `.obj` file whenever any primitive carried `object_label` primitive data, which includes plants from the PlantArchitecture plug-in. Faces are grouped by object label but the rows were written by material only, so a mesh colored from these files showed each value on the wrong face, with no error reported. Row i now always corresponds to face i.
- `Context::writeOBJ()` now raises an error naming the label and primitive UUID, before writing any file, when a primitive lacks a data label requested in `primitive_dat_fields` or that data is not a scalar type. Previously it wrote every file, filled the `.dat` rows for those primitives with 0, and only then raised a generic error.
- Fixed `Context::writeOBJ()` silently writing an incomplete `.obj` file when given fewer threads than it requested - when called from inside an OpenMP parallel region, with `OMP_THREAD_LIMIT` set, or in any build without OpenMP. Only part of the vertex, normal, texture-coordinate and face records was written (a quarter of them for a call from inside a parallel region), so the file loaded as a valid but truncated mesh. Without OpenMP this affected every scene with 1000 or more vertices.
- Added `Context::getGeometryRevision()`, a counter that advances whenever a primitive is modified or deleted. Together with `getPrimitiveCount()` it lets a plug-in tell in constant time that nothing has changed since it last looked, instead of scanning `getDirtyUUIDs()`. Unlike the dirty flags it is not reset by `markGeometryClean()`.
- Added `Context::getShapeRevision()`, a counter like `getGeometryRevision()` that advances only when a primitive is moved, rotated, scaled, given new vertices, texture, (u,v) coordinates or solid fraction, or deleted. Setting primitive data or color does not advance it, so a plug-in that caches geometry can tell whether the cache is stale without being invalidated by data writes.
- Added `WarningAggregator::addWarning(category, message, count)`, which adds `count` instances of a warning in one call. Code that tallies warnings separately, such as per thread in an OpenMP loop, can report them without taking the aggregator's lock once per instance.
- `Context::writePrimitiveData()` now raises an error when the output file cannot be opened, instead of silently writing nothing. Its warning for unsupported data types now lists `string` among the supported types, and its documentation no longer claims that missing primitive data raises an error - a 0 is written with a single warning, as before.

## Radiation

- `RadiationModel::runBand()` now rebuilds the geometry automatically when primitives have been moved, rotated, scaled, reshaped or re-textured since the last run. Previously only a change in the number of primitives was detected, so modified primitives were traced at their old positions unless `RadiationModel::updateGeometry()` was called, and deleting and adding the same number of primitives between runs threw an `unordered_map::at` exception. Setting primitive data does not trigger a rebuild, so `updateGeometry()` must still be called after changing `twosided_flag` or `invisibility_flag` on existing primitives.
- **Behavior change:** the diffuse (ambient) sky radiation set by `RadiationModel::setDiffuseRadiationFlux()` now fills only the upper hemisphere. Rays that leave all geometry heading below the horizon, past the edge of a finite ground or from the underside of an isolated object, receive no ambient radiation, and camera pixels looking below the horizon no longer show sky. Previously the sky filled the full sphere, so an isolated two-sided horizontal patch absorbed twice the diffuse flux, an isolated vertical patch absorbed the full flux instead of half, and surfaces near the edges of a finite ground received sky radiation from below. Fluxes near the edges of finite domains and on isolated objects therefore decrease, which in thermal bands also lowers the longwave absorbed by their undersides. Use `RadiationModel::enforcePeriodicBoundary()` to remove domain edge effects, or call the new `RadiationModel::enableBelowHorizonDiffuseRadiation()` to restore the previous behavior.
- Fixed a radiation camera placed laterally outside the domain disabling periodic boundary conditions (`RadiationModel::enforcePeriodicBoundary()`) for the whole model, which removed periodicity from all subsequent flux calculations and made the camera image a single unrepeated domain. A camera outside the domain in a periodic direction is now traced from the equivalent position inside the domain, so it sees the repeated scene and periodicity remains enforced.
- Fixed primitives with `twosided_flag` set to 3 (or 2) still blocking rays and appearing in camera images on the OptiX 8 and Vulkan ray-tracing backends. Only the OptiX 6 backend skipped them, so on the other backends such primitives cast shadows and were rendered, and on Vulkan a primitive with `twosided_flag` 3 also absorbed diffuse radiation from both faces. All three backends now treat these primitives identically. This affected the radiation source and camera models added by `RadiationModel::enableLightModelVisualization()` and `RadiationModel::enableCameraModelVisualization()`.
- Sped up the Vulkan ray-tracing backend: diffuse, emission and scattering calculations now run about 2x faster and direct radiation about 1.2x faster, with unchanged results. On a homogeneous canopy of 824,000 primitives, a 1024-ray diffuse band went from 91 s to 42 s on an Apple M2 Pro. `RadiationModel::updateGeometry()` takes slightly longer (0.3 s more on that scene), and the backend's GPU memory grows by about 15 bytes per primitive. The OptiX backends are not affected.
- Added the `invisibility_flag` primitive data (`uint`). Setting it to 1 makes a primitive invisible to the radiation model: it is not intersected by any ray, does not appear in camera images, and neither absorbs nor emits radiation. It takes precedence over `twosided_flag`, including a `twosided_flag` set through a material, which previously made `twosided_flag` 3 primitive data ineffective on primitives with a user-assigned material. Setting `twosided_flag` to 3 still has the same effect.
- Fixed repeated calls to `RadiationModel::runBand()` giving increasing absorbed fluxes on the Vulkan ray-tracing backend for bands with scattering but no direct radiation source (diffuse-only or emission-only bands, such as longwave in an energy-balance loop). The scattered energy left over from the previous call was added to the next one, so only the first call was correct; in a reflective scene the floor flux rose 17% on the second call and 22% on the third.
- Fixed specular highlights (`specular_exponent` primitive data) never appearing on the bottom face of a two-sided surface on all three ray-tracing backends, so a leaf lit and viewed from below showed no highlight. The OptiX backends also drew a highlight on the face the camera sees from a source lighting only the other face. The highlight is now computed for the face the camera sees, and only from sources on that side of the surface.
- Fixed sparsely textured-masked primitives absorbing far too little radiation on the Vulkan backend. Rays whose starting point kept landing on transparent texels were discarded with their energy, so a patch with 1% opaque texels absorbed about a tenth of the diffuse radiation of an unmasked patch, and a masked triangle lost energy from direct sources as well.
- Fixed objects just behind a rectangle, disk or sphere radiation source shadowing surfaces lit by it on the Vulkan backend. Shadow rays ran to the distance of the source's center rather than of the point sampled on it, so for a surface off to the side of a large source, a plate just behind the emitting face cut its direct flux by more than half.
- **Behavior change:** rays now wrap through periodic boundaries (`RadiationModel::enforcePeriodicBoundary()`) up to 999 times on all ray-tracing backends, up from 9 on the OptiX backends and 31 on the Vulkan backend. A ray needing more wraps was treated as blocked on the OptiX backends (and counted as reaching the source or sky on the Vulkan backend), so at low sun angles in periodic domains that are narrow compared with their height, such as a single plant per domain, a large part of the truly sunlit area was shaded and direct and diffuse fluxes were too low. Rays that still reach the new limit deposit nothing on every backend.
- `RadiationModel::runBand()` now writes a warning to standard error when more than 0.01% of the direct and diffuse rays it launches are treated as blocked at the periodic wrap limit.
- Fixed a radiation camera above (or below) a periodic domain changing the radiation fluxes. The periodic boundary was extended up to the camera's height, so every ray had to wrap through the empty space up to the camera before leaving the domain, and at low sun angles most ran out of wraps: with a camera 3 m above a periodic canopy, the ground could be left in full shade with the sun 10 degrees above the horizon. Camera rays starting above or below the domain now reach it in one step, so oblique camera views of periodic scenes also no longer show empty pixels.
- Fixed rays drifting off their straight path each time they wrapped through a periodic boundary on the OptiX 6 and Vulkan backends. Each wrap moved the ray 10 micrometres along the boundary's axis, so after hundreds of wraps it landed millimetres from where it should have.
- Fixed rays wrapped through a periodic boundary passing through geometry within 0.1 mm of the boundary they were wrapped to, and rays starting within 0.1 mm of a periodic boundary heading out of the domain not being wrapped at all, on all ray-tracing backends. Such rays reached the sun or sky through objects at the domain edge, so a surface shaded through the boundary by an object touching the opposite edge received a small amount of direct light.
- **Behavior change:** the period of a periodic domain (`RadiationModel::enforcePeriodicBoundary()`) is now exactly the width of the geometry's bounding box, on all ray-tracing backends. It was 20 micrometres larger, which left a gap that thin between neighbouring copies of the scene, so rays passed between an object touching one edge of the domain and its copy across the boundary.
- A radiation camera pixel whose ray reaches the periodic wrap limit now has no primitive and a depth of -1 in `camera_<label>_pixel_UUID` and `camera_<label>_pixel_depth` on the OptiX backends, as for a ray that leaves the scene and as on the Vulkan backend. Its depth was 0.
- Fixed shadow rays toward a rectangle, disk or sphere source that wrap through a periodic boundary running past the source on the OptiX backends. After each wrap the ray was traced the full distance to the source again, so an object beyond the source could shadow the surface, and in tall periodic domains the ray ran out of wraps and was counted as blocked. A receiver lit through two wraps by a sphere source received none of its light when any surface lay above the source.
- Fixed primitives with `twosided_flag` 2 absorbing direct radiation arriving from below on the OptiX 8 backend. Such a primitive receives direct radiation on its top face only, as on the OptiX 6 and Vulkan backends.
- Fixed surfaces far from the origin shadowing themselves on the OptiX 8 backend, as in UTM-referenced scenes. A ray launched from a primitive could hit the same primitive once the rounding error of large coordinates exceeded the minimum ray distance, so a patch 5 km from the origin lit 10 degrees from its plane absorbed 42% less direct radiation than it should. Rays now never hit the primitive they were launched from, as on the other backends.
- Fixed the OptiX 8 backend seeing the wrong face of a patch whose transform is mirrored, such as one scaled by -1 along an axis with `Context::scalePrimitive()`. A ray hitting such a patch picked up the radiation leaving its other face, so a surface in the shade of a reflective mirrored patch received the light reflected from its sunlit side.
- The OptiX 8 backend now launches direct rays on a square grid of ceil(sqrt(N)) x ceil(sqrt(N)) points for a direct ray count N (`RadiationModel::setDirectRayCount()`), as the other backends do. It used floor(sqrt(N)) columns, so a count that is not a square gave fewer rays than the other backends and, for small counts, launch points that were not spread across the primitive.
- Fixed primitives 65535 apart in the scene drawing identical random samples on the OptiX 8 backend. Rays are launched for at most 65535 primitives at a time and each batch restarted the random sequence, so in larger scenes the Monte-Carlo noise of a primitive was repeated exactly in another.
- Fixed the transparency mask of texture-masked triangles being sampled half a texel off on the OptiX 6 and Vulkan backends, relative to patches, the OptiX 8 backend and the solid fraction the Context computes from the mask. On a coarse mask the shadow of such a triangle did not match the radiation it absorbed; for high-resolution leaf textures the difference is negligible.
- Fixed rays from texture-masked triangles whose plane passes through the origin (0,0,0) being launched from transparent parts of the triangle on the OptiX 6 backend. A triangle opaque over three quarters of its area, shaded only over the transparent quarter, absorbed 75% of the beam instead of all of it.
- `RadiationModel::updateGeometry()` now raises an error for a scene containing voxels on every ray-tracing backend. The OptiX 6 backend traced them but never set the point or normal their direct rays were launched from, so their direct radiation was meaningless; the OptiX 8 and Vulkan backends already rejected them.
- `RadiationModel::updateGeometry()` now raises an error for a triangle with a texture that has a transparency channel but no texture (u,v) coordinates, such as one given a texture with `Context::setPrimitiveTextureFile()`. The Context treated it as solid while each backend masked it with a different default mapping.
- `RadiationModel::getSkyEnergy()` is deprecated and now raises an error. No ray-tracing backend computes the energy lost to the sky, so it always returned 0.
- The OptiX backends now raise an error when a radiation camera image contains a non-finite pixel, as the Vulkan backend does, rather than returning an image that auto-exposure turns uniformly black.
- `RadiationModel::queryBackendGPUMemory()` now prints the available GPU memory on the OptiX 6 backend; it printed nothing.
- Fixed `RadiationModel::runBand()` overestimating absorption for bands with scattering. The energy still waiting to be scattered after the last scattering iteration was absorbed where it sat, which for near-infrared leaves (reflectivity and transmissivity of 0.4) overstated canopy leaf absorption by about 20% at a scattering depth of 3 and 1% at 8. The remaining iterations are now summed as a geometric series, so leaf absorption in such a canopy is within about 0.1% of the converged value after three iterations (results for a scattering depth of 0 are unchanged), and an error is raised if a band's scattered energy does not decrease between its last two iterations.
- Scattering iterations now launch fewer diffuse rays per primitive as the energy left to scatter decreases (proportionally, with a minimum of 16), which makes strongly scattering bands faster: in a canopy of near-infrared leaves at a depth of 16, about half the time for a 1% increase in the per-primitive noise of the absorbed flux. Deeply shaded primitives and camera images, which receive mostly scattered light, become noisier than that; `RadiationModel::disableScatteringRayReduction()` restores the full diffuse ray count in every iteration, and `RadiationModel::enableScatteringRayReduction()` turns the default reduction back on.
- Fixed one-sided primitives emitting twice the direct radiation they scattered in the first scattering iteration. Their reflected and transmitted direct radiation was copied into both faces, so a one-sided primitive seen from both sides - such as a one-sided leaf - sent its reflected light out of its bottom face and its transmitted light out of its top face as well. One-sided ground is not affected, since nothing sees its underside.
- `RadiationModel::setMinScatterEnergy()` now stops a band's scattering iterations once no primitive has more than the given flux left to scatter; it previously had no effect. It takes a `float` instead of a `uint` and raises an error for a negative value, and the default threshold is 0, so a band runs to its scattering depth unless a threshold is set.
- The ray tracer's random sampling now follows the Context's random seed (`Context::seedRandomGenerator()`) instead of the system clock, so seeding the Context makes `RadiationModel::runBand()` fluxes and radiation camera images reproducible, as for the other plug-ins. Previously every run gave different Monte-Carlo noise regardless of the seed. Each ray-tracing launch now draws from the Context's random generator, so in a seeded simulation the random numbers seen by code that runs after `runBand()` (e.g., plant growth) differ from previous versions. Results from the same seed are reproducible on a given backend up to floating-point summation order, not across backends.

## Collision Detection
- Fixed `CollisionDetection::calculateVoxelRayPathLengths()` returning fabricated hit counts on CUDA builds with a GPU present. The GPU version never traced the scene geometry: when any geometry existed it counted every fourth ray as a hit and classified it with fixed distance thresholds, so the transmission probabilities and the `getVoxelRayHitCounts()` values did not reflect the scene. It also silently fell back to the CPU on error. The calculation now always runs on the CPU, which traces the geometry and gives the same results on every build.
- Fixed a BVH built with `CollisionDetection::buildBVH(UUIDs)` being rebuilt from scratch on every subsequent `castRay()`, `castRays()` or `findCollisions()` call while the excluded primitives were still flagged dirty in the Context, which is the normal state for newly created geometry. Ray-casting loops inside the plugin (`calculateVoxelRayPathLengths()`, `calculateRayPathLengthsDetailed()`, `performGridRayIntersection()`) also no longer re-check the whole Context for geometry changes on every ray, and `calculateVoxelRayPathLengths()` no longer risks several threads rebuilding the BVH at once.
- Fixed `CollisionDetection::findNearestSolidObstacleInCone()` reporting no obstacle when tree-based BVH culling was enabled (as `PlantArchitecture` always does) and the obstacle was large: obstacles were culled by the distance to their bounding-box centre, so shoots grew straight through the ground or a wall whose centre was farther away than the detection distance. Obstacles are now judged by the distance to their bounding box, and the second overload no longer casts rays against the static obstacles in place of the candidates it was given.
- Fixed `CollisionDetection::findCollisions()` with `allow_spatial_culling = true` (the default) and tree-based BVH enabled replacing the caller's targets with the nearby static obstacles, so collisions with any other target (e.g., another plant) were not reported. Culling now only drops targets whose bounding box does not overlap the query's. `getRelevantGeometryForTree()` likewise now judges static obstacles by their bounding box, finds large obstacles from anywhere above them, and returns the geometry of trees registered with `registerTree()`, which it previously never did.
- Fixed `CollisionDetection::filterGeometryByDistance()` and `findCollisionsWithinDistance()` using the position a primitive had the first time it was seen, so geometry moved, rotated or scaled afterwards was filtered by its old position.
- Fixed `CollisionDetection::slicePrimitivesUsingGrid()` assigning mirrored texture coordinates to new vertices on an edge of constant u along which v decreases (e.g., the left edge of a default patch), so sliced textured primitives sampled the wrong part of the texture and alpha-masked leaves changed shape. Its classification of primitives into grid cells now tests only the cells a primitive can occupy instead of every cell, which was slow for fine grids.
- Fixed `CollisionDetection::slicePrimitivesUsingGrid()` and `slicePrimitive()` creating pieces with a corner at the world origin when a grid face passed through a vertex of a primitive located away from the origin (observed from about 10 m out, in roughly 10% of such primitives at 100 m). The sliced geometry then extended far outside the original primitive and its area changed. Points where an edge crosses a face are now computed directly from the edge, so a vertex lying on the face is found exactly at any distance from the origin.
- Fixed the automatic BVH rebuild missing primitives added to the Context before a call to `Context::markGeometryClean()`, which empties the dirty list the rebuild relies on: rays passed through the new geometry. A change in the number of primitives now also triggers a rebuild. Geometry moved in place before `markGeometryClean()` is still not detected; call `CollisionDetection::rebuildBVH()` in that case.
- Fixed the BVH keeping its old contents, as reported by `CollisionDetection::getPrimitiveCount()`, after all of its geometry had been deleted.
- Fixed `CollisionDetection::calculatePrimitiveVoxelIntersection()` appending to the "inside_UUIDs" data left by earlier calls, so calling it again listed every primitive twice and a primitive that had moved stayed listed in its old voxel. Each call now replaces the previous result, and the UUIDs in each list are in ascending order instead of an order that varied with OpenMP thread scheduling.
- `CollisionDetection::castRay()` now uses the same ray-primitive intersection test as `castRays()`. The two could disagree on the same ray: `castRay()` reported hits closer than 10 micrometres to the ray origin, which `castRays()` rejects to avoid self-intersection. **Behavior change:** `HitResult::normal` from `castRay()` now faces the ray origin, as it already did for `castRays()`, `castRaysSoA()` and the GPU path; previously it was the primitive's geometric normal regardless of which side the ray came from.
- Fixed `CollisionDetection::castRays()`, `castRaysSoA()` and `castRaysGPU()` reporting hits on primitives deleted since the BVH was built, and GPU `findCollisions()` reporting them as collisions, which can happen with automatic BVH rebuilds disabled (as in `PlantArchitecture`). Deleted primitives are now passed through on both the CPU and the GPU, as `castRay()` already did. Enabling GPU acceleration in that state also no longer raises a "does not exist in the Context" error.
- Fixed hierarchical BVH mode (`CollisionDetection::enableHierarchicalBVH()` with `setStaticGeometry()`) leaving the static geometry out of every query: it was built into a separate tree that no query searched. The BVH now holds the static geometry in a cached subtree joined to the dynamic geometry under a common root, so all queries see both, and rebuilding after the dynamic geometry changes reuses the static subtree unless the static geometry itself changed.
- Fixed `CollisionDetection::slicePrimitivesUsingGrid()` raising an error ("crosses the voxel face at 3 points") on the thin sliver pieces that earlier cuts leave behind, when a grid face passed through one of a sliver's vertices and crossed its opposite edge within the vertex-matching tolerance of another. Such a face runs along an edge of the sliver, which is now kept uncut.
- Sped up `CollisionDetection::castRay()` about 1000x on scenes whose geometry has not been marked clean (18 ms per ray on a 92,000-primitive scene, now 18 microseconds). Every call scanned all dirty primitives for changes, and new geometry stays dirty until `Context::markGeometryClean()`; the scan is now skipped when nothing has changed since the last check. `castRay()` also uses the same traversal as `castRays()`.
- Sped up `CollisionDetection::findCollisions()` with target primitives: when automatic BVH rebuilds are enabled and the BVH already holds the targets, it searches that BVH instead of rebuilding it over just the targets (and over all geometry again at the next query), and the ray-cast cache is no longer discarded when the BVH's primitive set changes. Alternating target-restricted collision queries with ray casts went from 130 ms to under 0.01 ms per iteration on a 92,000-primitive scene. With automatic rebuilds disabled the targets are still rebuilt, so their current positions are used.
- Sped up `CollisionDetection::findCollisionsWithinDistance()`, which ran a target-restricted `findCollisions()` (and a BVH rebuild) for every pair within the distance: 200 queries against 4,000 targets went from 12 s to 75 ms. Pairs are now ordered by query, then by target UUID.
- Sped up `CollisionDetection::slicePrimitivesUsingGrid()` about 2x by skipping grid faces that cannot cut a primitive.
- Fixed `CollisionDetection::performGridRayIntersection()` assigning hits up to one cell below the grid to its first cell, and leaving out hits exactly on the grid's top face. Grid divisions or sizes that are not positive now raise an error.
- `CollisionDetection::findNearestSolidObstacleInCone()`, `findOptimalConePath()` and `findNearestPrimitiveDistance()` now raise an error for invalid parameters (half-angle out of range, negative or, for the obstacle cone, zero height, a non-positive number of rays, a zero axis or direction) instead of warning and answering "no obstacle" or the central axis. The warnings were hidden whenever messages were disabled, as `PlantArchitecture` does, and the cone obstacle search skipped the check entirely when no candidate was nearby. `findNearestPrimitiveDistance()` now normalizes a non-unit direction instead of refusing it.
- Fixed `CollisionDetection::findCollisions()` reporting at most 1000 overlapping primitives per query primitive when GPU acceleration was enabled (the default on CUDA builds with a GPU), so collisions in dense scenes were silently missed. The GPU path also re-uploaded every primitive's bounding box for each query primitive, so a call against a scene of millions of primitives (such as a plant canopy) took many minutes; all query primitives of a call now go to the GPU in one batch.
- Fixed `CollisionDetection::castRays()` ignoring `RayQuery::target_UUIDs` for batches that ran on the GPU (at least one million rays against at least 500 primitives on CUDA builds), so rays reported hits on primitives outside their target list. Such batches now run on the CPU, and `castRaysGPU()` raises an error when a query has target UUIDs.
- `CollisionDetection::castRays()`, `castRaysOptimized()`, `castRaysSoA()` and `castRaysSoA_packets()` now normalize ray directions as `castRay()` does, so hit distances and `max_distance` are in metres. Previously a direction of length L returned distances divided by L and applied `max_distance` in multiples of L.
- Fixed `CollisionDetection::castRaysGPU()` returning `intersection_point` at the wrong position (scaled by the direction's length) for non-unit ray directions.
- GPU ray casts now accept and reject hits as the CPU does: a patch hit just beyond the ray origin, a patch hit at a grazing angle, and a ray starting just inside a voxel near its exit face are now reported, a hit exactly at `max_distance` is rejected, and a ray with a zero direction always misses (it could previously hit a voxel containing its origin). A miss now reports a distance of -1, as on the CPU, instead of the largest float.
- Once GPU acceleration is enabled, a failure to allocate device memory, upload the BVH or launch a kernel in `findCollisions()` or the ray-casting methods now raises an error. Previously the plugin printed a warning and silently continued on the CPU, or returned no collisions. GPU-sized batches in `castRays()` and `castRaysSoA()` now upload the scene when it is not on the GPU instead of quietly tracing on the CPU, and `castRaysGPU()` now raises an error when GPU acceleration is disabled instead of tracing on the CPU, which could return all misses.
- On Windows, `CollisionDetection` GPU ray casts that raised an error left their ray and result buffers allocated on the device, about 50 MB per million rays, so a program that caught the error and continued gradually ran out of GPU memory. The buffers are now freed when an error is raised.
- On CUDA builds, the `CollisionDetection` constructor now enables GPU acceleration only if the GPU can actually run the plugin's kernels (`isGPUAvailable()` also checks for a kernel image for the device and that it accepts an allocation), so a machine whose GPU is busy in exclusive-process mode, or that the binary was not built for, uses the CPU instead of failing on every GPU call.
- Fixed GPU `findCollisions()` and ray casts raising a spurious CUDA "out of memory" (or other) error after an earlier GPU error had been raised and caught, so a program could not recover by freeing memory and retrying.

## Plant Architecture
- Fixed plants and collision-target objects being registered with `CollisionDetection` by object ID where primitive UUIDs were expected (`registerTree()`, `setStaticObstacles()`), so the registered geometry was unrelated primitives or nothing.
- `PlantArchitecture::setSoftCollisionAvoidanceParameters()` now rejects a non-positive `sample_count`, and `enableSolidObstacleAvoidance()` a non-positive `avoidance_distance`, rather than failing later during growth. The error for a non-positive `look_ahead_distance` also no longer misnames it as `sample_count`.
- Fixed `PlantArchitecture::buildPlantCanopyFromLibrary()` ignoring its `build_parameters` argument in both overloads. Every plant in the canopy was built with the library defaults, so parameters such as `trunk_height`, `num_scaffolds` or `vine_spacing` had no effect; `buildPlantInstanceFromLibrary()` was not affected.

## Energy Balance
- Fixed the total moisture conductance of two-sided primitives using the boundary-layer conductance summed over both faces in series with the stomatal conductance of each face, instead of the conductance of that face alone. Since 1.3.18 this overestimated transpiration (by about 19% for a hypostomatous leaf with `boundarylayer_conductance` = 1.2 and `moisture_conductance` = 0.3 mol/m²-s, and about 10% for an amphistomatous one), giving leaf temperatures that were too low. One-sided primitives were not affected. The canopy airspace moisture source is corrected in the same way.
- Corrected the energy balance documentation: the number of heat-transferring faces `n_s` is 1 for single-sided and 2 for two-sided primitives (set by `twosided_flag`), not 1 for leaves and 0 for the ground, and the heat storage term in the unsteady energy balance equation had the wrong sign. The model itself was not affected.
- Sped up `EnergyBalanceModel::run()`, with unchanged results. Primitive data inputs are now read in parallel with OpenMP, and with the canopy airspace model (`EnergyBalanceModel::enableCanopyAirspaceModel()`) they are read once rather than on every airspace iteration. A standard run on 400,000 primitives went from 0.67 s to 0.17 s, and a canopy airspace run on 100,000 primitives from 1.35 s to 0.11 s (Apple M2 Pro). Default-value warnings in canopy airspace mode are now printed once per `run()` instead of once per iteration, and passing a UUID that does not exist now raises an error naming it.
- **Behavior change:** `EnergyBalanceModel::run()` now raises an error naming the primitive when the same UUID appears more than once in the UUIDs passed to it. Previously such a primitive was solved twice; results are now written to the Context in parallel, where a repeated UUID would be written by two threads at once.

## Photosynthesis
- Fixed the CO₂ supply conductance of two-sided primitives using the boundary-layer conductance summed over both faces in series with the stomatal conductance of each face, instead of the conductance of that face alone. This overestimated `net_photosynthesis` and `Ci` for two-sided leaves. With the default conductances, light-saturated A fell by about 5%. One-sided primitives were not affected.
- **Behavior change:** the total CO₂ conductance now uses the conventional gas-exchange ratios: the stomatal conductance to CO₂ is `moisture_conductance`/1.6 and the boundary-layer conductance to CO₂ is that to water vapor divided by 1.37, combined in series on each face. Previously the combined water vapor conductance was multiplied by a single factor of 0.75, which overstated the stomatal part. With the default conductances, light-saturated A falls by about another 5%. This makes the CO₂ pathway consistent with the stomatal conductance model.
- The stomatal sidedness now falls back to primitive data "evaporating_faces" (2 gives a sidedness of 0.5) when "stomatal_sidedness" is not set, as in the energy balance model. Previously such leaves were treated as hypostomatous by the photosynthesis model only.

## Stomatal Conductance
- Fixed the leaf-surface humidity and CO₂ concentration of two-sided primitives being computed with the boundary-layer conductance summed over both faces, although the stomata on a face exchange gas only through the boundary layer of that face. For hypostomatous leaves (the default) the surface was too close to ambient conditions. The model now reads "stomatal_sidedness" and uses the boundary-layer conductance of the stomata-bearing face(s), so the transpiration implied by the computed `moisture_conductance` matches the latent heat flux of the energy balance model. One-sided primitives and amphistomatous leaves were not affected.
- The boundary-layer conductance to CO₂ used for the leaf-surface CO₂ concentration is now that to water vapor divided by 1.37, the conventional gas-exchange ratio, instead of multiplied by 0.75. This matches the photosynthesis model.
- **Behavior change:** the default boundary-layer conductance used when "boundarylayer_conductance" is not set was raised from 0.1 to 1.0 mol/m²-s, and is now treated like a user-supplied value (a conductance to heat, multiplied by 1.08 for water vapor). The old default was unrealistically low for leaves and, with the fix above, could not supply typical photosynthesis rates.

## LiDAR
- The default synthetic-scan detection threshold (`ScanMetadata::detectionThreshold`) is now 0.001 instead of 0.05. Terrestrial RIEGL scans detect echoes 30-40 dB below a full-footprint leaf return (0.0002-0.002 of the pulse energy), so the 0.05 floor discarded partial interceptions a real instrument reports and biased multi-return leaf-area inversion low (0.93 of truth at 0.35 mrad divergence and 0.78 at 3 mrad on a uniform leaf canopy). At fewer than 1000 rays per pulse every resolved return is now reported. An XML scan without `<detectionThreshold>` now takes the same default rather than 0, and an explicit threshold that differs from the default, including 0, is written by `exportScans()`.
- Added `ScanMetadata::recordPartialMisses` (`LiDARcloud::setScanRecordPartialMisses()`, XML `<recordPartialMisses>`). With miss recording on, a partly intercepted multi-return pulse writes a miss point for its escaped energy; a real instrument never does. Setting it to false produces the record a real instrument provides (plus a gap-filled miss per fully transmitted pulse). Equal-weight leaf-area inversion reads close to unbiased with the points and high without them (1.27 of truth at 0.35 mrad, 1.57 at 3 mrad on a 5 cm-leaf canopy), so validating the inversion on default synthetic scans understates its bias on real data. The default (true) keeps the previous output.

# [1.3.91] 2026-10-10

## Core

- Added `annotation::writeLabelBoundingBoxes()`, `annotation::writeLabelSegmentationMasks()`, `annotation::labelBoundingBoxes()` and `annotation::labelMasks()` to `annotation_io.h`. These write YOLO bounding boxes and COCO segmentation masks from a per-pixel map of the visible primitive and labels stored as primitive or object data, so any renderer that can say which primitive is in each pixel writes the same annotations. The radiation and visualizer plug-ins both use them.

## Plant Architecture

- Fixed the lateral leaflets of the library bean and cowpea being mirrored about their midrib. The left and right leaflet images were assigned to each other's side of the trifoliate leaf, so the broad half of every lateral blade faced in toward the terminal leaflet instead of out toward the petiole base. `BeanLeafPrototype_trifoliate_OBJ()` and `CowpeaLeafPrototype_trifoliate_OBJ()` chose their left and right meshes the same way and are corrected as well.
- A petiole is no longer thinner than three tenths of its full radius while its leaf is emerging. A petiole's radius follows how far it has elongated and a leaf is created at a small fraction of its size, so the petiole of a new leaf was a few microns across - a hundredth of its full radius in the library's plants. Past three tenths of its length the radius follows the elongation as before, and a mature petiole has the radius it always had. A plant structure XML file written by an earlier version restores each petiole at the radius it was saved with, so one saved while thinner than the floor stays proportionally thin as it finishes elongating.
- Redrew `CowpeaLeaf_unifoliate_centered.png`, the image of the library cowpea's embryonic (unifoliate) leaves. It had been lopsided about its midrib like a lateral leaflet, where a cowpea's first pair of leaves is close to symmetric. The new image is exactly symmetric about its midrib, which runs along the centre line of the image, and rounded at the base. The outline of the embryonic leaf blade changes with it, and so does its area; the leaflets of the trifoliate leaves are unchanged.

## Radiation

- Fixed the bounding boxes written by `RadiationModel::writeImageBoundingBoxes()` and `RadiationModel::writeImageBoundingBoxes_ObjectData()` ending one pixel short of the object on its right and bottom sides, and an object only one pixel wide or tall being given no box at all. A box now encloses every pixel of its object, so its width and height are one pixel larger and its center half a pixel further right and down than before. The `bbox` of each annotation written by `RadiationModel::writeImageSegmentationMasks()` and `RadiationModel::writeImageSegmentationMasks_ObjectData()` was one pixel short in the same way and is corrected too.
- Fixed `RadiationModel::writeImageSegmentationMasks()` writing another object's values to the `attributes` of masks when `data_attribute_labels` was given and the image held a labeled region too small to outline. A visible region of one or two pixels produces no mask, but was still counted when the attribute means were paired with the masks, so every mask after the first such region carried the values of a different object. Thin or distant objects commonly leave fragments that small. `RadiationModel::writeImageSegmentationMasks_ObjectData()` was not affected.

## Visualizer

- The `Visualizer` can now write the labels for a rendered image: `Visualizer::writeImageBoundingBoxes()` and `Visualizer::writeImageBoundingBoxes_ObjectData()` write rectangular bounding boxes in YOLO format, and `Visualizer::writeImageSegmentationMasks()` and `Visualizer::writeImageSegmentationMasks_ObjectData()` write segmentation masks in COCO JSON format. Objects are labeled through primitive or object data exactly as for the camera annotations of the radiation plug-in, so a Context labeled for one can be annotated by the other without change. The annotations do not depend on colors, lighting or anti-aliasing, and writing them does not modify the Context.
- Added `Visualizer::getDepthImage()`, which returns the distance in world units from the camera to the surface visible in each pixel, and `Visualizer::writeDepthImageData()`, `Visualizer::writeDepthImageDataEXR()` and `Visualizer::writeNormDepthImage()` to write it to a text, EXR or grayscale JPEG file. The depth is measured along the viewing direction, as for the depth images of the radiation plug-in.
- Added `Visualizer::getPixelUUIDs()`, which returns the UUID of the Context primitive visible in each pixel of the current view.
- Fixed `Visualizer::getDepthMap()` returning a fragment of the depth map on a high-DPI display. It reported the window dimensions but the depth map has the dimensions of the framebuffer, which is larger there, so the values returned were the start of the larger buffer rather than an image of the scene. The `std::vector` overload now returns the whole map with the framebuffer dimensions; the deprecated pointer overload, whose buffer is sized from the window, raises an error in that case.
- Fixed a voxel in the Context being drawn as a single rectangle instead of a box. Only its +y face was displayed, so the voxel was invisible or a thin sliver from most directions. All six faces are now drawn, with normals pointing out of the voxel so that each is lit from the side it is seen from. This had been the case since v1.3.32; voxels added with `Visualizer::addVoxelByCenter()` were not affected.

## Synthetic Annotation

- The synthetic annotation plug-in is deprecated and will be removed in v2.0. Its bounding box and segmentation mask outputs are now available directly from the `Visualizer` (see above), and its documentation lists the equivalent of each method. The plug-in continues to work unchanged until then.

# [1.3.90] 2026-10-03

## Core

- Added `helios::blackbodyBandFraction()`, which returns the fraction of blackbody emissive power emitted between two wavelengths at a given temperature.
- Added `helios::blackbodySpectralRadiance()`, the spectral radiance of a blackbody (Planck's law) in W/m^2/sr/nm.

## Plant Architecture

- Fixed lateral shoots produced by bud break during `PlantArchitecture::advanceTime()` all receiving the same `internode_length_max`, a single value drawn once per run, when the shoot type gives it a distribution. Every new lateral in a plant therefore had identical internode lengths, and shoot lengths varied from run to run by the spread of the distribution rather than from shoot to shoot. Each lateral now draws its own value, as epicormic shoots already did; `internode_length_decay_rate` and `internode_length_min` are likewise drawn per lateral. Models whose `internode_length_max` is a distribution will grow differently from previous versions.
- Fixed `ShootParameters::base_roll` given as a distribution being drawn only once, so that every shoot grown from a bud started its phyllotaxy at the same orientation about its parent. It is now drawn for each shoot, like `base_yaw`; of the library models, the grapevine VSP and Wye models will grow differently from previous versions.
- Fixed `ShootParameters::insertion_angle_tip` being drawn afresh for each lateral only when `insertion_angle_decay_rate` was zero. With a nonzero decay rate every lateral of a shoot type shared one tip insertion angle however wide its distribution; each lateral now draws its own `insertion_angle_tip` and `insertion_angle_decay_rate`. Library models with both a distribution tip angle and a nonzero decay rate (almond wood-colony, apple, apple fruiting wall, olive, pistachio and walnut) will grow differently from previous versions.
- Fixed shade-driven branch shedding removing whole scaffolds from "pistachio" trees. The scaffolds were built as ordinary "proleptic" shoots, which `PlantArchitecture::isStructuralShoot()` does not protect, so at a season boundary a scaffold could be shed together with everything it carried. After a few seasons many trees had lost one to three of their four scaffolds, leaving a lopsided crown hanging off the survivors. Pistachio scaffolds now use a "scaffold" shoot type that grows exactly like a proleptic shoot but is never shed.
- Fixed the "pistachio" library model ignoring a `num_scaffolds` build parameter above 4: values of 5-8 were accepted but always produced 4 scaffolds. Scaffolds are now attached in opposite pairs down the top of the trunk, evenly spread in azimuth, and 2-4 scaffolds are placed exactly as before. A trunk too short to hold the requested scaffolds now raises an error.
- Recalibrated the "pistachio" library model against terrestrial-LiDAR reconstructions of ten 5-year-old orchard trees. The model previously grew a dense mass of long high-order shoots, with 3-4x the woody length of the measured trees. Proleptic bud break is reduced to a probability of 0.38 all along the shoot (`vegetative_bud_break_probability_max` was 1, `vegetative_bud_break_probability_min` 0.1) and proleptic `max_nodes` is fixed at 20; the proleptic `gravitropic_curvature` is lowered from 350 to 300 deg/m, `tortuosity` from 33.3 to 30, and the random per-internode pitch from +/-15 to +/-4 degrees, so shoots no longer turn up, converge into one another or zig-zag at every node. Branch emergence angles follow the measured trees (`insertion_angle_tip` 45-55 to 40-50 degrees, `insertion_angle_decay_rate` 10 to 18 degrees per node; default `scaffold_angle` 50 to 57 degrees), and new internodes start at 4 mm rather than 2 mm radius, so shoots no longer come to a sharp point. The phyllotactic angle is the golden angle (132.5-142.5 degrees) rather than 160-200 degrees, which had placed each shoot's laterals nearly in one plane, and each new shoot and scaffold starts its phyllotaxy at a random roll about its parent (`base_roll` 0-360 degrees) rather than a fixed one, which had flattened successive generations of branches into fans. Scaffolds now start as a single node with dead buds, standing in for the bud below the heading cut, and grow with 6 cm rather than 3 cm internodes (up to 30 nodes), breaking buds along their whole length; previously they were built with five nodes of existing wood whose buds pushed laterals in the first spring, a season earlier than a real scaffold can. `max_age` is raised from 1460 to 1825 days, so trees keep growing through a fifth season.
- The "pistachio" library model now trains itself as California orchard trees are trained: each scaffold is tipped at 0.45 m in its first growing season and regrows from the buds below the cut, and in the first winter each scaffold's secondaries are thinned to the three longest and headed to 0.30 m, then regrow from below those cuts the following season. The shoots that regrow below each cut grow as the vigorous limbs of a fork rather than as laterals, so every headed shoot forks into limbs of similar size and the crown fills out evenly around the trunk. The tree grows freely after that. Previously the scaffolds and their laterals grew unpruned, which does not produce the forked framework of a trained pistachio.
- `PlantArchitecture::pruneBranch()` can now be called from a phytomer callback (`PhytomerParameters::phytomer_callback_function` or `phytomer_creation_function`). The arguments are checked immediately and the cut is applied at the end of the current time step of `advanceTime()`, or before the build call that ran the callback returns. Previously pruning from a callback removed phytomers from the shoot being iterated, which was undefined behavior that could crash or corrupt the plant.
- Operations that add or delete plant structure are now guarded when called from a phytomer callback, where they previously invalidated the growth loop. `advanceTime()`, `deletePlantInstance()`, `loadPlantModelFromLibrary()`, `updateCurrentShootParameters()` with a map, `Phytomer::deletePhytomer()` and `Shoot::buildShootPhytomers()` are skipped, with one aggregated warning per operation at the end of the call. Operations that return a new ID or index raise an error: `appendPhytomerToShoot()`, the shoot-adding methods, `duplicatePlantInstance()`, the `build*FromLibrary()` methods, `generatePlantFromString()` and `readPlantStructureXML()`.
- The "pistachio" library model now declares a leaf inclination distribution (Beta mu = 1.32, nu = 1.85), so pistachio trees built with `buildPlantInstanceFromLibrary()` have their leaf angles steered toward it as they grow. Leaf angles of pistachio trees therefore differ from previous versions; call `setPlantModelLeafInclinationDistribution("pistachio", 0, 0)` before building to restore the old behavior.
- Corrected the leaf arrangement (`phyllotactic_angle`) of five library models, keeping each model's spread about the new mean. "tomato" (was 140-220 degrees), "cherrytomato" (was 14-220 degrees, a typo) and "walnut" (was 160-200 degrees) were centred on a two-ranked arrangement and "strawberry" (was 80-100 degrees) on a four-ranked one; all four species bear their leaves in a spiral, and now use 97.5-177.5, 97.5-177.5, 117.5-157.5 and 134-154 degrees. "wheat" (was 67-77 degrees) is two-ranked like other grasses and now uses 175-185 degrees. Plants of these models will grow differently from previous versions.
- The "puncturevine" library model now bears its leaves in opposite pairs (two per node) with 10 leaflets in pairs and no terminal leaflet, as *Tribulus terrestris* does. It previously had one leaf per node with 11 leaflets, one of them terminal. Puncturevine plants carry about twice the leaf area of previous versions.
- Grapevine shoots now bear their clusters at the third, fourth and sixth nodes from the base of the shoot rather than at the two basal nodes, which on a real vine carry none. On "grapevine_Wye" vines the fruit set probability is also raised from 0.2 to 1, so a fruiting shoot carries about 1.5 clusters on average rather than about 0.2.
- Fixed the "grapevine_VSP" library model never bearing fruit. Every floral bud on its fruiting shoots was removed as the shoots grew, and the shoot type set no `fruit_set_probability`. VSP vines now carry about 1.5 clusters per fruiting shoot.
- Added `PhytomerParameters::peduncle.yaw`, the angle by which a peduncle is turned about its parent internode away from the side of the node its leaf is on (default 0, the leaf axil). The "grapevine_VSP" and "grapevine_Wye" library models set it to 180 degrees, so their clusters now hang opposite the leaf, as on a real vine, rather than growing from the leaf axil into the leaf. The yaw is saved and restored by `writePlantStructureXML()` and `readPlantStructureXML()`.
- Fixed `PlantArchitecture::readPlantStructureXML()` rebuilding curved stems and branches along a different path than the plant that was written, with internodes of a reloaded plant centimetres to tens of centimetres from where they were. The reader did not apply the azimuthal restoring turn that growth has applied since v1.3.89, and curved each internode over its saved maximum length even when that length had been rescaled after the internode was built (as the "bean" and "tomato" models do along their main stems). `writePlantStructureXML()` now records `<internode_curvature_step>` and `<azimuthal_restoring_angles>` for each internode; files written before these tags existed still load, as before. Long zig-zag shoots such as those of "bean" can still end up to a few centimetres off at their tips.
- The "grapevine_VSP" library model now pulls its fruit-zone leaves: the leaves of the basal six nodes of each fruiting shoot are removed when the shoot is 45 days old, at fruit set, as in commercial leaf removal. Leaves above the fruit zone and on laterals are kept. VSP vines carry less leaf area than in previous versions.
- Fixed the "grapevine_Wye" library model building a 16 cm trunk, with the cordons near the ground and the trellis wires over a metre above them, and leaving a gap in the canopy above the trunk because every shoot grew leaning toward the end of its cordon. The trunk, the two arms of the Y and the four cordons are now laid out node by node to fit the trellis, and shoots are borne evenly along the whole of each cordon. The build parameters have changed: `trunk_height` is now the height of the cordon wires (default 1.4 m, range 0.5-2.0 m) rather than the trunk length, `cordon_spacing` and `vine_spacing` now set the position and length of the cordons rather than only of the wires, and `catch_wire_height` defaults to 0.6 m above `trunk_height`. **The row now runs along the y-axis, as for "grapevine_VSP", rather than along x**, so existing Wye vineyard layouts need to be turned by 90 degrees.
- Recalibrated the "grapevine_Wye" canopy to a quadrilateral-cordon wine grape (Kliewer & Dokoozlian 2005): about 44 shoots per vine at 1.8 m vine spacing, shoots of 21-25 nodes, primary leaves of about 100 cm^2 and summer laterals with a `grapevine_lateral` shoot type of their own. The fruit-zone leaves of each fruiting shoot are now pulled at fruit set, as on "grapevine_VSP". A vine carries about 10-12 m^2 of leaf area where the model previously carried 5-6 m^2.
- Changed the petioles of the "grapevine_VSP" and "grapevine_Wye" library models from a near-black brown to green, and shortened them from 10 cm to 8 cm. The petioles of VSP lateral shoots are now scaled with their smaller blades (4.5 cm long rather than 10 cm, which was longer than the blade).
- The "pistachio" and "olive" library models no longer bear inflorescences at the shoot tip (`max_terminal_floral_buds` 2 and 4 to 0). Both species flower only from the leaf axils of one-year-old wood, so trees of these models carry fewer flower and fruit clusters than in previous versions.
- The "pistachio" library model now has leaves of about 100 cm^2 rather than 64 cm^2 (`prototype_scale` 0.08 to 0.105), and laterals that break well below their parent's tip now grow as short leafy spurs (proleptic `internode_length_min` 0.02 to 0.004 m; a spur adds up to six leaves a season and does not branch). The proleptic `girth_area_factor` is lowered from 4.8 to 2.2 to keep branch diameters realistic with the greater leaf area. Pistachio trees carry more leaf area than in previous versions.
- The "almond" library model now grows spurs: a fifth of the lateral buds on year-old wood that did not grow a long shoot grow a shoot of the new "spur" type, which adds four leaves a season on a few millimetres of wood and does not branch. The `girth_area_factor` of the trunk and scaffolds (3.7 to 0.85) and of proleptic shoots (4.5 to 1.8) is lowered to keep wood diameters realistic with the greater leaf area. Almond trees carry more leaf area than in previous versions; the other almond models are unchanged.
- Shade-driven branch shedding now judges a branch by the mean light reaching all the foliage it supports, on its own leaves and those of the shoots it carries, relative to the mean over the whole plant, and is less likely to shed a branch the larger its share of the plant's leaf area. Previously a branch was judged by the light at its tip against a fixed level, which shed limbs carrying a well-lit crown and shed more of a tree the more foliage its species carries. The separate thinning of low-crown branches no longer runs. Tree models with "proleptic" or "sylleptic" shoots will grow differently from previous versions.
- Fixed plants exported with `PlantArchitecture::writePlantStructureUSD()` collapsing into a ball as soon as the simulation was started in IsaacSim. The joints were written as spherical joints with a drive and limit that PhysX does not apply to that joint type, so the plant had no bending stiffness; they are now D6 joints with a spring on each rotation axis, +/-60 degree bending limits, drive values in the per-degree units USD expects, and joint armature to keep the stiff springs stable. `USDExportParameters::damping_ratio` has been removed and replaced by `damping_time_constant` (joint damping is now proportional to stiffness), and `armature_stability_ratio` and `physics_steps_per_second` have been added; code that sets `damping_ratio` must be updated.

## Radiation

- An emission band added with wavelength bounds now emits only the in-band part of the Planck spectrum, epsilon*sigma*T^4 times the blackbody fraction between the bounds, so a thermal camera band such as 8-14 um records in-band radiance. Previously every emission band emitted the full broadband sigma*T^4 regardless of its bounds, over-stating in-band emission (by about 2.7x for 8-14 um at 300 K) and making a visible band with emission left enabled emit several hundred W/m^2. Bands added without bounds, such as the usual longwave band for the energy balance, are unchanged.
- Fixed a band whose lower wavelength bound is 0 nm (e.g. `addRadiationBand("band", 0, 700)`) being treated as having no bounds. Primitives' `reflectivity_spectrum` and `transmissivity_spectrum` were ignored in that band: the default reflectivity and transmissivity were used, or, when cameras had a spectral response for the band, the average over those cameras of the spectrum weighted by each camera's response. The camera sky model substituted guessed bounds for bands named red, green or blue and used the diffuse spectrum's range (or raised an error) for other bands, and the Prague sky angular distribution was not applied to the band's diffuse radiation when it had no diffuse spectrum. `addRadiationBand()` and `copyRadiationBand()` now reject negative bounds, and `copyRadiationBand()` validates the bounds it is given.
- Added `RadiationModel::enableCameraAtmosphere()` and `RadiationModel::disableCameraAtmosphere()` for simulating satellite imagery. A camera with a sensor atmosphere enabled converts each band of its images to the radiance at a sensor above the atmosphere, adding path and adjacency radiance and applying the upward transmittance computed by `SolarPosition::calculateSensorAtmosphereSpectra()`, each combined over the band with the camera's spectral response. Emission (thermal) bands are converted using the thermal atmosphere from `SolarPosition::calculateSensorThermalAtmosphere()`: the Planck spectrum at each pixel's brightness temperature is transmitted wavelength by wavelength and integrated over the band with the camera's spectral response, and the upwelling radiance is added. Any band within 5.5-15.3 um can be used, e.g. GOES ABI bands 8-16, MODIS bands 27-36, ASTER bands 10-14, ECOSTRESS, VIIRS M14-M16 and I5, Landsat TM/ETM+ band 6, Landsat 8/9 TIRS bands 10 and 11, and 7.5-13.5 um microbolometer cameras.
- Corrected the plug-in documentation, which gave the default diffuse ray count as 100 rays per primitive; the default is 1000.
- Fixed the energy balance of translucent covers (primitives with `glass_n_<band>`). A cover booked all of the radiation striking it as absorbed, so its `radiation_flux_<band>` was the full incident flux even for a lossless pane, and it reflected nothing that a camera could see, so panes rendered black. It also collected an extra share of absorbed and reflected energy for every surface in its shadow, so its flux grew with the number of plants beneath it. A cover now absorbs α(θ) and reflects ρ(θ) of the radiation striking it, at the angle at which it arrives; the radiation reaching the surfaces behind the cover is unchanged.
- Radiation cameras now see through translucent covers. A camera ray that hits a cover adds the cover's own reflection and continues undeviated to whatever lies behind it, attenuated by the cover's angular transmittance τ(θ), through any number of panes; sources and sky seen through a cover are attenuated the same way. Camera pixel labels and depths (`camera_<label>_pixel_UUID`, `camera_<label>_pixel_depth`), and so segmentation masks and auto white balance, likewise refer to the first surface behind the covers. Previously a cover was an opaque surface to cameras and hid everything behind it.
- On the OptiX 6.5 backend, camera pixels that see only sky now have depth -1 in `camera_<label>_pixel_depth`, as on the other backends, instead of 0. `RadiationModel::writeNormDepthImage()` treated those sky pixels as the nearest point in the scene.
- Fixed the OptiX 6.5 backend hiding a primitive from one pixel of every camera image: camera and pixel-label rays skipped the primitive whose UUID equalled the pixel's index, so, for example, the centre pixel of a 9x9 image could not see primitive 40 and showed whatever lay behind it, with the wrong label.
- Fixed radiation cameras rendering a sphere, disk or rectangle source that sits in front of a surface π times too dark; the same source against the sky was correct.
- Fixed the depth of camera pixels whose ray wraps through a periodic boundary (`enforcePeriodicBoundary()`): OptiX 8 and OptiX 6.5 reported only the distance travelled after the last wrap, and Vulkan reported about 1e30.
- Fixed radiation cameras rendering a surface with a constant `reflectivity_<band>` or `transmissivity_<band>` brighter than the same surface given a flat reflectivity spectrum, when the source has a spectrum and the camera a spectral response (8 times brighter in one test). The constant value is now weighted by the camera's response to a white surface, as a spectrum is. Images of scenes that mix constant and spectral properties change accordingly.
- Fixed radiation cameras not seeing the reflection from a surface given only an `emissivity_<band>` in an emission band. The reflectivity 1 - ε used for the surface's energy balance was not passed to cameras, so, for example, a thermal camera saw no reflected sky on a surface with emissivity 0.95.
- Fixed the Vulkan backend blocking direct radiation from a sphere, disk or rectangle source when a translucent cover lay between the surface and the source and any object lay beyond the source, so that surface received no light from it.
- Fixed radiation emitted or scattered by one surface and reaching another through a translucent cover not being attenuated by the cover's transmittance; only radiation from sources and the sky was. For example, longwave radiation from the ground reached a leaf above an absorbing film in full.
- Fixed radiation reflected or emitted by a translucent cover never reaching other surfaces: their rays passed straight through the cover, so, for example, light scattered up by plants and reflected back down by a greenhouse roof was lost, as was the roof's longwave emission. Surfaces now receive a cover's reflection and emission as well as what lies behind it, which raises the longwave radiation reaching plants beneath a cover that is glass in a longwave band.
- Fixed surface reflectivity and transmissivity spectra being weighted by a source spectrum outside the wavelengths at which it is tabulated: the source's edge values were held across the rest of the band and the integration was not clipped to the band, so a source tabulated over only part of a band (e.g., an LED measured from 500 to 600 nm in a 400-700 nm band) weighted surface properties by light it does not emit, although its band flux excluded that light. `RadiationModel::integrateSpectrum()` with a source ID had the same error. Reflectivity and transmissivity spectra are now zero outside their own tabulated range whether or not the source has a spectrum (a spectrum covering only part of a band was previously averaged over the covered part when the source had one), and a spectrum that does not overlap a band at all is an error when that band is run, instead of being averaged over its whole range.
- A radiation source with a flux in a band where its spectrum has no energy (e.g., a flux set with `RadiationModel::setSourceFlux()` for a band outside the spectrum), or a diffuse flux whose diffuse spectrum has no energy in the band, is now an error when that band is run with surfaces that have spectral reflectivity or transmissivity. Previously the reflectivity and transmissivity for that radiation were silently 0, so surfaces absorbed all of it. The source- and camera-weighted `RadiationModel::integrateSpectrum()` overloads likewise throw instead of returning NaN when there is nothing to weight by.
- Diffuse, scattered and emitted radiation now use reflectivity and transmissivity weighted by the band's combined incident spectrum (each source's spectrum and the diffuse spectrum, in proportion to their band fluxes) instead of by the spectrum of radiation source 0. With several sources of different spectra in a band, or a diffuse spectrum unlike source 0's, scattered and sky radiation were absorbed with the wrong properties and results depended on the order in which sources were added; for example, a leaf under scattered light from red and far-red LEDs sharing one band absorbed 1.8 or 0.2 times the correct amount.
- The maximum number of radiation sources is now 255 (was 256).
- In a band where some radiation has a spectrum, camera images now weight a source without a spectrum on the same scale as radiation with one, by treating it as a spectrum of 1 across the camera response; diffuse radiation without a diffuse spectrum is weighted the same way. Such a source was normalized by the camera response instead, so in a scene that also had radiation with a spectrum its light appeared brighter by the inverse of the response's average value (e.g., about 50 times for a response averaging 0.02), by a different factor in each camera channel. Bands where no radiation has a spectrum are unchanged.
- The camera weighting of specularly reflected source radiation is now the same as that of a spectrally white surface (the source's white reference), taken over the wavelengths where both the source spectrum and the camera response are tabulated. It was taken over the band's wavelength range, so it was smaller than the white reference when the camera response covered only part of the band, and `RadiationModel::runBand()` failed with an error when a source with flux emitted nothing where the camera responds, instead of giving that source a weight of 0.
- A camera spectral response that is zero everywhere is now an error. It gave NaN camera-weighted reflectivities for sources without a spectrum.
- A primitive's `reflectivity_<band>` or `transmissivity_<band>` primitive data now overrides its reflectivity or transmissivity spectrum in that band whenever it is set, as documented. A value of 0, the default, used to be ignored and the spectrum used instead; scenes that carry a band value of 0 alongside a spectrum (for example, loaded from XML) now use 0.
- Fixed `RadiationModel::runBand()` rejecting a surface whose emissivity, reflectivity and transmissivity sum to 1 (e.g., emissivity 0.9 and reflectivity 0.1) in an emitting band with a scattering depth of 0, with the error "emissivity, transmissivity, and reflectivity must sum to 1", whenever the scene had more than one radiation source.

## Solar Position

- Corrected the documentation of the `turbidity` argument of `SolarPosition::setAtmosphericConditions()` and related functions: the REST-2 and SSolar-GOA models use it as Ångström's coefficient β, the aerosol optical depth at 1 um, not the aerosol optical depth at 500 nm as documented. An aerosol optical depth measured at 500 nm corresponds to β of about 0.41 times that value; passing it directly over-states the aerosol load by about 2.5x.
- The total column ozone used by the REST-2 (`getSolarFlux()` family) and SSolar-GOA spectral models is now taken from a monthly zonal-mean climatology of the NASA SBUV Merged Ozone Data Set (2005-2024), and can be set directly with the new `SolarPosition::setOzoneColumn()` and read with `SolarPosition::getOzoneColumn()`. The previous empirical formula, based on van Heuklon (1979), applied its Northern Hemisphere coefficients at all latitudes, which put the Southern Hemisphere ozone maximum in autumn instead of spring. Compared with the climatology it was off by up to about 100 DU (37%) at southern mid-latitudes, up to about 90 DU (28%) near 70 degrees north, by up to 20-50 DU at other locations checked, and by 140-180 DU (a factor of about 2) in the Antarctic ozone hole in October. The climatology has no data in high-latitude winter months or poleward of 80 degrees; for those months and latitudes the ozone column must now be set with `setOzoneColumn()`.
- The Prague sky model now interprets the turbidity as the other SolarPosition models do, as Ångström's β (aerosol optical depth at 1 um). It converted turbidity to visibility as 3.9/turbidity km, which treated it as the aerosol optical depth at 500 nm; the visibility now comes from the aerosol optical depth at 550 nm through the model's continental clean, average and polluted atmospheres. Visibilities change by up to about 6.5% (e.g., 56.2 km becomes 59.4 km at a turbidity of 0.0694).
- Added `SolarPosition::setGroundAlbedo()` and `SolarPosition::getGroundAlbedo()`. The ground albedo used for ground-atmosphere multiple reflection in the spectral solar model (`calculateGlobalSolarSpectrum()`, `calculateDiffuseSolarSpectrum()`) was fixed at 0.2 and is now adjustable; the default is still 0.2, so existing spectra are unchanged.
- Added `SolarPosition::calculateSensorAtmosphereSpectra()` for simulating imagery from a sensor above the atmosphere, such as a satellite. For a given direction from the scene to the sensor it stores the path radiance, adjacency radiance, upward direct and diffuse transmittances and atmospheric spherical albedo, together with the direct, diffuse and global irradiance at the ground under the same atmosphere, from a look-up table computed with the 6S radiative transfer code (continental aerosol). In a comparison with direct 6S calculations, top-of-atmosphere reflectances differed by 0.0009 on average and by at most 0.011 (0.0054 outside the 940, 1375 and 1900 nm absorption bands for aerosol optical depths at 550 nm up to 0.4).
- The spectral solar model (`SolarPosition::calculateGlobalSolarSpectrum()`, `calculateDirectSolarSpectrum()` and `calculateDiffuseSolarSpectrum()`) was reimplemented from the published equations of Cachorro et al. (2022), and its extraterrestrial spectrum and gas absorption data were replaced, because the previous code and data files derived from the GPL-licensed SSolar-GOA reference code, which is incompatible with Helios's license. The model's changes in output are listed in the following entries; overall, for a turbidity of 0.14 (aerosol optical depth 0.3 at 550 nm), a ground albedo of 0.2 and a solar zenith angle of 60 degrees, global PAR falls by 10% and diffuse PAR by 20%; the model and its validation against the 6S radiative transfer code are described in the plug-in documentation.
- Fixed the spectral global and diffuse irradiance increasing with aerosol load, which at low sun and high aerosol load exceeded the extraterrestrial irradiance on a horizontal surface (by a factor of 2.1 at 550 nm for an aerosol optical depth at 550 nm of 1 and a solar zenith angle of 75 degrees). Compared with 6S, the global irradiance at 550 nm for an aerosol optical depth of 0.5 and a ground albedo of 0.2 was up to 117% too high (at a solar zenith angle of 75 degrees), and from 400 to 2200 nm it is now within -2.2% to +5.7% at solar zenith angles up to 60 degrees.
- Fixed the atmospheric spherical albedo of the spectral model being about a tenth of its correct value without aerosol (0.0081 instead of 0.082 at 550 nm), which made the global and diffuse irradiance too low over reflective ground. Without aerosol the global irradiance was up to 1.9% (550 nm) and 3.1% (400 nm) too low for a ground albedo of 0.2, and up to 6.4% (550 nm) and 16% (350 nm) too low for 0.8, compared with 6S; from 400 to 2200 nm it is now within 0.4% at solar zenith angles up to 60 degrees.
- Gas absorption in the spectral model now comes from transmittance tables computed with 6S, which include carbon dioxide, methane, nitrous oxide and carbon monoxide; the previous model included only water vapor, ozone and oxygen. Without aerosol the direct irradiance was up to 23% too high at 2200 nm and 4.8% too high at 1640 nm (at a solar zenith angle of 75 degrees; 5.0% and 1.1% with the sun overhead), and it now agrees with 6S to within 0.3% at these wavelengths.
- The aerosol of the spectral model now has the single-scattering albedo (0.893) and asymmetry parameter (0.634) of the 6S continental aerosol at 550 nm, in place of 0.90 and 0.85, whose origin was undocumented. For a solar zenith angle of 30 degrees, a ground albedo of 0.2 and aerosol optical depths at 550 nm of 0.05 to 0.5, this lowers the diffuse irradiance by 2.6-9.7% and the global irradiance by up to 5.2% (450-870 nm).
- The spectral model now uses the relative air mass of Kasten and Young (1989) in place of 1/cos(zenith), which is 3.0% smaller at a solar zenith angle of 80 degrees and 10% smaller at 85 degrees, raising the direct irradiance at low sun (at 550 nm with an aerosol optical depth of 0.1 at 550 nm, by about 4% at 80 degrees and 30% at 85 degrees).
- The extraterrestrial spectrum used by the spectral model and by `SolarPosition::calculateSensorAtmosphereSpectra()` is now the 1985 Wehrli spectrum as distributed by the National Laboratory of the Rockies, averaged over 1 nm bins. The previous 1 nm file had 0.4% less irradiance from 300 to 2600 nm; at individual wavelengths the new values differ from the previous ones by up to 32% below 400 nm, 15.5% from 400 to 1100 nm and 23% above 1100 nm.
- Fixed the spectral solar model (`SolarPosition::calculateGlobalSolarSpectrum()`, `calculateDirectSolarSpectrum()` and `calculateDiffuseSolarSpectrum()`) returning spectra of NaN when the relative humidity set with `setAtmosphericConditions()` was zero; it now raises an error, as do the sensor and thermal atmosphere methods that derive the precipitable water from the humidity.
- The gas transmittance tables used by `SolarPosition::calculateSensorAtmosphereSpectra()` now extend to water vapor paths of 320 g/cm² (previously 35 g/cm², beyond which an error was raised) and tabulate the well-mixed gases down to half the sea-level pressure, instead of interpolating linearly to no absorption below sea-level pressure at an overhead sun.
- Added `SolarPosition::calculateSensorThermalAtmosphere()`, which computes the spectral thermal infrared transmittance and upwelling and downwelling atmospheric radiance between the scene and a sensor above the atmosphere at 5.5-15.3 um, for view zenith angles up to 60 degrees. They are interpolated from a look-up table computed with the libRadtran radiative transfer code (REPTRAN absorption, clear sky) for climatological atmospheric profiles built from the air temperature, humidity and pressure set with `setAtmosphericConditions()` and the ozone column; the table agrees with the line-by-line model LBLRTM to within 1 K in brightness temperature for the satellite bands tested.
- Added `SolarPosition::getThermalSkyFlux()`, the clear-sky longwave irradiance within a thermal band (5.5-15.3 um) from the same atmosphere, for use as the diffuse flux of an emission band with wavelength bounds. It is the band-specific counterpart of `SolarPosition::getAmbientLongwaveFlux()`, whose broadband value over-states the sky radiance within such a band.

## Plant Hydraulics

- Added getters to `PlantHydraulicsModelCoefficients` for the leaf, stem and root hydraulic conductance and capacitance parameters (`getLeafHydraulicConductance()`, `getLeafHydraulicCapacitance()` and the stem and root equivalents), so the coefficients returned by `PlantHydraulicsModel::getModelCoefficients()` and `getModelCoefficientsFromLibrary()` can be read.

## Project Builder

- Switching a primitive type from constant to spectral reflectivity or transmissivity now removes the per-band constant values written for it earlier. They were left on the primitives and overrode the spectrum in the radiation model.

# [1.3.89] 2026-09-26

## Plant Architecture

- Internode girth in parameter-based growth now follows the pipe model with disused pipes retained: cross-sectional area is proportional to the cumulative leaf area ever carried above a node, without the previous per-phytomer `365/age` scaling of `girth_area_factor`. The old scaling shrank old basal wood at every annual leaf flush and produced stepwise, nearly cylindrical limbs on perennial trees. The girth factors of the perennial library models were refit so their base diameters are held, and tree models that borrowed another model's factor now set their own.
- Added shade-driven branch shedding to parameter-based growth. At each dormancy boundary, fine branches that stood in deep shade through the season (from a shadow-propagation voxel grid captured at the season's peak leaf area, after Palubicki et al. 2009), and low-crown fine branches, are pruned. The shade at a point can be queried with `PlantArchitecture::getShadowLightExposureAtPoint()`.
- Added growth priority to parameter-based growth. At each dormancy boundary the best-lit laterals of each parent gain node budget, internode length and bud-break probability over successive seasons, while the rest are demoted, so dominant laterals develop into limbs.
- Branch shedding and growth priority act only on shoots of type "proleptic" or "sylleptic"; all other shoot types are treated as structural wood. Models whose fine shoots use other type names are neither shed nor reprioritized. Neither process runs when the carbohydrate model is enabled. Together they reduce the leaf area of perennial tree models to roughly 55-60% of previous versions; annuals, eastern redbud and grapevines are unchanged.
- Shoot tortuosity is now an Ornstein-Uhlenbeck process on curvature over a physical correlation length, set by the new `ShootParameters::tortuosity_persistence_length` (default 0.5 m), with an azimuthal restoring rotation toward the shoot's initial heading, so long shoots no longer wander far off their original bearing. `ShootParameters::tortuosity` is now the standard deviation of that curvature in degrees per metre, rather than an angle applied to every internode segment, so shoot shape no longer depends on `PhytomerParameters::internode.length_segments`; previously each extra subdivision added another full-size random turn, and a shoot with five segments per internode could wander enough to overwhelm its gravitropic response. Library values were converted to preserve each library plant's previous amount of wiggle; convert values in your own shoot types as tortuosity × `internode.length_segments` / `internode_length_max`.
- Recalibrated the `almond` (Nonpareil) and `almond_aldrich` library models against Phytograph QSM reconstructions of seven-year-old orchard trees, and added a new `almond_independence` model calibrated the same way. Almond scaffolds now break bud acrotonically, the vegetative bud at the trunk/scaffold crotch is removed as orchard training would, and almond `max_age` is raised from 1825 to 3000 days.
- The trunks of the `almond`, `almond_aldrich`, `almond_independence` and `almond_wood_colony` models now lean (about 1.5-11 degrees) and bow gently along their length, as measured on orchard trunks, instead of being straight tubes with a small uniform tilt.
- Copying or assigning a `ShootParameters` or `PhytomerParameters` no longer consumes random draws. Previously the nested phytomer-parameter assignment resampled every distributed field, so re-defining an existing shoot type with `defineShootType()` or `updateCurrentShootParameters()`, even with unchanged values, shifted the random stream and produced a different plant. Per-phytomer variation now comes from the new `PhytomerParameters::resample()`, which each phytomer calls once when it is created, so it no longer depends on whether a sample had already been cached on the shoot type. Seeded plants therefore differ in realization from previous versions, though not in distribution.
- Fixed `PlantArchitecture::readPlantStructureXML()` restoring leaves of flexible species (e.g. `sorghum`, `maize`) with a different droop than the plant that was written. The leaf compliance drawn when each phytomer was created was not saved, so the reader drew a new one; `writePlantStructureXML()` now records it as `<leaf_flexibility>`. Files written before the tag existed still load.
- Fixed `PlantArchitecture::writePlantStructureXML()` dropping the flowers and fruit of any phytomer whose leaves had been removed (by `removeShootLeaves()`, `removePlantLeaves()`, `pruneGroundCollisions()` or leaf senescence), so a reloaded plant was missing them; for example, pods on bean or cowpea nodes whose leaves had been clipped at the ground. The retained petiole direction of such a phytomer, which orients its peduncles and the shoots growing from it, was also not saved, so it was redrawn on every load. Both are now written in a `<shed_petiole>` node. Files written before the tag existed still load.
- Fixed `PlantArchitecture::writePlantStructureXML()` dropping terminal floral buds, and the axillary floral buds of phytomers with no petioles, so a reloaded plant was missing their flowers and fruit; for example, a reloaded `sorghum` or `wheat` plant had lost its head. These are now written in an `<internode_floral_buds>` node. Also fixed the peduncle parameters recorded for a terminal bud overwriting those of an axillary bud on the same phytomer, which gave one of the two peduncles a different shape after reloading.
- Leaflet petiolules are now built parametrically: a cylinder of length `LeafPrototype::petiolule_length` (a new parameter, per compound-leaf index, as a fraction of blade length) ending where the blade begins, then a short join that flattens and tapers onto the blade base. The radius is taken from the petiole where the leaflet attaches, so the stalk continues the petiole without a step. This replaces a fixed OBJ stalk whose size was unrelated to the petiole. The `soybean`, `bean` and `cowpea` petiolules are now about 3, 2 and 3.5 mm long respectively, the same on every leaflet, within published ranges.
- The `tomato` and `cherrytomato` models now build petiolules and use a new blade-only texture, `TomatoLeaf_blade.png`, in place of textures with a stalk painted onto the blade image. Blade size is unchanged. Their petiole taper is raised from 0.25 to 0.7, so the rachis thins toward the tip as the real one does, and the leaflet stalks that follow it are about 1.2-2.3 mm thick on tomato and 1.5-4.2 mm on cherry tomato (whose lowest leaflets attach near the thick petiole base), rather than 3-4.7 mm.
- Petiolules are now drawn with their petiole's material instead of being coloured primitive by primitive. Colouring them individually gave every stalk primitive its own anonymous copy of the material, several thousand per plant for `soybean`, `bean`, `cowpea` and the tomatoes.
- Fixed `PlantArchitecture::readPlantStructureXML()` relabelling every petiolule as leaf. Restoring a leaf's saved primitive data copied the blade's `object_label` onto every primitive of the leaf, so a reloaded `soybean`, `bean` or `cowpea` plant had no primitives labelled "petiolule", and anything keyed on the label (leaf area, leaf optical properties) treated the stalks as blade.
- Leaf area now excludes petiolules. `PlantArchitecture::sumPlantLeafArea()`, `getPlantLeafAreas()`, `Phytomer::getLeafArea()`, `Shoot::sumShootLeafArea()` and the per-area leaf costs of the carbohydrate and nitrogen models counted each leaflet's stalk as leaf, over-stating leaf area by about 2% for `bean`, `soybean` and `cowpea`. The new `PlantArchitecture::getLeafBladeArea()` reports the blade area of a single leaf object.
- Fixed plant growth with leaf angle distribution tracking aborting with `std::length_error` ("cannot create std::vector larger than max_size()") when a leaf blade held a facet of zero area. Such a facet, which a bent or folded leaf mesh can come to hold, has no defined normal; its NaN inclination overflowed the tracker's bin range. Cowpea tracks a leaf angle distribution by default, so `PlantArchitecture::advanceTime()` could fail on an ordinary cowpea canopy (1 in 300 scenes in one study). Zero-area facets are now left out wherever leaf facets are area-weighted or binned, which also keeps them from turning a leaf's mean normal into NaN in `PlantArchitecture::getPlantLeafInclinations()` and from undefined bin indices in `PlantArchitecture::getPlantLeafInclinationAngleDistribution()` and `PlantArchitecture::getPlantLeafAzimuthAngleDistribution()`.
- The `grapevine_VSP` library model's primary shoots now grow to 20 nodes instead of 17, so the canopy reaches the dimensions of commercial VSP: shoot tips sit on average about 0.8 m above the cordon and the tallest reach 1.9-2.1 m, where previously most shoots stopped below the top catch wire. Leaf area per vine rises by about 13%.

## Collision Detection

- Fixed batched ray casts (`CollisionDetection::castRays()`, `castRaysSoA()` and the GPU path) missing triangles smaller than a few millimetres, and `castRay()` missing those smaller than about 0.1 mm. The test for a ray parallel to a triangle used a fixed tolerance on a quantity that scales with the triangle's area, so small triangles were rejected at every ray angle. LiDAR synthetic scans were the most visible casualty: leaflet petiolules received about 1% of the hits they should, and thin stems and other finely meshed organs were under-sampled.

## Photosynthesis

- The `electron_transport_ratio` output is now the relative light saturation Ja/Je used by the van der Tol et al. (2014) fluorescence model: the electron transport used by carboxylation, photorespiration and triose-phosphate export at the chloroplast CO2 partial pressure, divided by its light-limited potential. It is 1 in the dark and falls as light saturates photosynthesis. It was previously J/Jmax, which runs the opposite way (0 in the dark, near 1 in full sun), so SIF computed from it put leaves in maximal quenching at low light and relaxed quenching at high light.
- The C4 model now writes `electron_transport_ratio` when it is requested with `optionalOutputPrimitiveData()`. Previously only the Farquhar model wrote it, so C4 leaves could not drive SIF.

## Energy Balance

- Fixed the canopy airspace model not conserving energy or water at the soil surface. The airspace network exchanged heat with the soil through a fixed Kustas-Norman conductance while each ground primitive's own energy balance used the flat-plate conductance of its patch size, and the network ignored soil evaporation that the ground primitives computed. The heat and water vapor the soil released did not match what the canopy air received, by more than 100 W/m2 in a test case, biasing canopy air temperature and humidity, and soil temperature depended on how finely the ground was tiled. The network now uses the ground primitives' own conductances and includes soil evaporation from their `moisture_conductance` and `surface_humidity`. Soil fluxes are averaged over the ground primitives' area.
- Ground primitives passed to `EnergyBalanceModel::enableCanopyAirspaceModel()` that have no `boundarylayer_conductance` data now use the Kustas and Norman (1999) bare-soil conductance, the same relation as the boundary-layer conductance plug-in's "Ground" model, instead of the flat-plate relation. A conductance set by the user or by that plug-in is still used unchanged.
- Fixed the surface energy balance solving with a saturation vapor pressure offset by 0.15 K from the one used to report `latent_flux`, so the reported fluxes of a transpiring surface did not close its energy balance (by about 1% of the latent flux). Surface temperatures of transpiring primitives change slightly.

## Radiation

- Fixed the SIF fluorescence yield not following the van der Tol et al. (2014) model it cites. Non-photochemical quenching used an unpublished piecewise-linear curve rising to 6 at full light saturation, and the maximum photochemical yield was fixed at 0.85; the yield now uses the paper's Eq. 19 with its unstressed parameter set (the SCOPE default) and the temperature-dependent maximum photochemical yield. Fluorescence yields at full light saturation roughly double.
- Fixed SIF emission scaling with `SIFCameraProperties::excitation_bin_width_nm`. The Fluspect-B matrices were applied to band-integrated excitation flux without removing the excitation grid spacing they already contain, so emission was proportional to the bin width (10x too high at the default 10 nm). Emission also omitted the photon-to-energy conversion between excitation and emission wavelengths, over-stating it by roughly 30%. Absolute SIF values are much lower than in previous versions.
- Fixed SIF emission depending on the reflectivity and transmissivity of leaves in the excitation bands when `SIFCameraProperties::excitation_scattering_depth` is 1 or more. The Fluspect-B matrices already contain leaf absorption and act on incident excitation, but were applied to the absorbed flux, so leaf absorptance was counted twice (halving SIF for a leaf with reflectivity 0.3 and transmissivity 0.2). The default depth of 0 was not affected.
- Fixed SIF emission being assigned to the wrong leaf faces. The top face always emitted the Fluspect-B forward spectrum and the bottom face the backward spectrum, whichever face was lit, but the backward spectrum belongs on the face that received the excitation. For the usual leaf lit from above, the top face's red SIF (680-700 nm) was under-stated by about half and the bottom face's over-stated by about double, with smaller errors in the far-red. Each face now emits the backward spectrum of the excitation it receives plus the forward spectrum of the excitation received by the opposite face.
- Fixed solar-induced fluorescence ignoring changes to leaf biochemistry after the first SIF dispatch. The Fluspect-B kernel cache was keyed on the `fluspect_spectrum` label alone, and `LeafOptics::run()` in nitrogen-auto mode reuses its bin labels with new pigment values each time it rebuilds its bins, so over a simulation every leaf kept the kernel computed from its label's first values. Kernels are now recomputed whenever the biochemistry behind a label changes, and SIF follows leaves that are moved to a different label.
- `RadiationModel::runBand()` now throws when a SIF band is run and leaves carry `fluspect_spectrum` but not `electron_transport_ratio`. They were previously skipped with a warning that did not appear when messages were disabled, leaving them dark in the SIF image.
- The SIF fluorescence yield of a leaf without `temperature` data is now evaluated at the radiation model's default temperature (300 K) rather than 298.15 K. A non-positive leaf temperature is now an error instead of being replaced by 298.15 K.
- Fixed `RadiationModel::integrateSpectrum()` over a wavelength range integrating past the requested bounds. The whole spectral segment containing each bound was included, so a band was integrated over up to one extra grid interval at each end (for example, 400-450 nm integrated over 400-500 nm on a 100 nm grid), and a range extending beyond the tabulated spectrum returned 0. Bounds now clip the spectrum by linear interpolation. This changes source fluxes computed from source spectra and band-averaged reflectivity and transmissivity computed from spectra, most for coarsely tabulated spectra and narrow bands.
- Corrected the SIF documentation, which described the Fluspect-B forward matrix as leaving the illuminated face; it leaves the face turned away from the excitation.
- Fixed the OptiX 6.5 backend applying other bands' direct source flux when any camera is registered and `RadiationModel::runBand()` is called on a subset of the model's bands. The i-th launched band received the source flux of the model's i-th band in alphabetical order rather than its own, so absorbed flux could be wrong by the ratio between the two bands' fluxes (a 10 nm band received the flux of a 20 nm band, for example). SIF excitation bands were affected whenever a SIF camera was registered. The OptiX 8 and Vulkan backends were not affected.
- Fixed the OptiX 8 backend reading the transparency mask of textured triangles upside down. The cut-out was mirrored top to bottom, so a triangle whose mask is not symmetric top to bottom blocked and absorbed radiation where its image is transparent and let it pass where the image is opaque, and emitted and scattered rays were launched from the wrong part of the triangle. Patches, and the OptiX 6.5 and Vulkan backends, were not affected.

## Core

- Added the "algae" colormap (the sequential light-to-dark green colormap from the Python cmocean package) and the "lines" colormap (the seven MATLAB-style distinct colors previously available only in the visualizer) to `Context::generateColormap()` and `Context::colorPrimitiveByDataPseudocolor()`.
- Added `Context::getColormapNames()` and `Context::getColormapControlPoints()`, which return the predefined colormap names and the colors and positions that define each one. `Context::generateColormap()` is now a static method, and an unknown colormap name produces an error listing the valid names.
- `Context::generateColormap()` now throws a clear error when fewer than 2 colors are requested. Previously 1 color threw an uninformative `std::out_of_range` and 0 colors returned an empty table, which `Context::colorPrimitiveByDataPseudocolor()` then indexed out of range. The warning claiming that tables of more than 9999 colors were truncated was removed, since they never were.
- Fixed `Context::colorPrimitiveByDataPseudocolor()` dividing by zero when all primitives have the same data value (or `data_min` equals `data_max`). All such primitives are now explicitly given the first color of the colormap.
- Fixed tube objects that were rotated, translated or scaled and then edited with `Context::setTubeNodes()`, `setTubeRadii()`, `scaleTubeGirth()`, `scaleTubeLength()` or `appendTubeSegment()`. After such an edit, `Context::getTubeObjectNodes()` and `getTubeObjectNodeRadii()` applied the old transformation a second time. The errors were several centimeters on PlantArchitecture petioles, and XML output was wrong in the same way. Radius edits also moved the tube back to its untransformed position. `Context::copyObject()` on a transformed tube likewise produced a copy whose reported nodes had the transformation applied twice.
- Fixed `Context::copyObject()` on a cone that had been rotated, translated or scaled. The copy is drawn in the right place, but it reported doubly-transformed geometry: `getConeObjectNodes()`, `getConeObjectNodeRadii()`, `getConeObjectLength()` and `getConeObjectVolume()` were wrong. Its analytic vertex normals were also computed from the wrong axis, so a copied cone could be shaded with normals nearly opposite to its surface.
- Fixed `Calendar2Julian()` returning a Julian day one too high for every August date in a leap year, which made `Date::incrementDay()` skip from August 1 to August 3 and caused `Context::loadTabularTimeseriesData()` to misdate hour-2400 records in August of leap years. `Calendar2Julian()` and `Julian2Calendar()` now also apply the Gregorian century rule, so years such as 1900 and 2100 are no longer treated as leap years, and both functions now throw a clear error for an out-of-range month or Julian day.

## Visualizer

- Added the `Visualizer::COLORMAP_ALGAE` and `Visualizer::COLORMAP_GREEN` colormaps. The predefined visualizer colormaps are now taken from the Context's definitions, so each is identical to the Context colormap of the same name.

## LiDAR

- The error from `LiDARcloud::loadTreeQSMColormap()` for an invalid colormap name now lists every available colormap. It previously listed a fixed subset that omitted some valid names.
- Fixed `LiDARcloud::calculateLeafArea()` accepting scans whose timestamps are shared by several pulses when a miss without `target_count` sorted first in the scan, which is always the case after `LiDARcloud::gapfillMisses()`. The check that a timestamp group holds no more returns than its pulse's `target_count` was then skipped for the whole scan, and rounded timestamps were inverted as enormous beams with meaningless transmittance. The check now judges every beam on its real returns. It also rejects a beam in which two returns carry the same `target_index`. The error names the scan and how many beams are affected.
- Fixed `LiDARcloud::triangulateHitPoints()` producing no triangles for multi-return data whose `target_index` counts from 1, as in every LAS/LAZ export. The first-return filter kept only `target_index == 0`. It now decides per scan whether indices start at 0 or 1, as the other per-pulse filters do.
- `LiDARcloud::gapfillMisses()` now throws when a scan's timestamps were rounded more coarsely than the scanner fires (a float32 round-trip, for example). It detects this when returns sharing a timestamp point in different directions. Such timestamps were previously taken as the pulse clock, and the synthesized misses landed in the wrong scan-grid cells without error. The error states the timestamp resolution and the pulse period the scan implies.
- Added `LiDARcloud::getNominalScanGridCell()`, which returns the (row, column) cell of a static raster scan that a point lies in, taking into account the scan's tilt and azimuth offset. Returns given these cells as `row`/`column` data can be gap-filled correctly even when their timestamps are rounded.
- Added `LiDARcloud::deleteHitData()`, which removes a per-hit data column from every hit, including from misses synthesized by `gapfillMisses()` that report it.
- `LiDARcloud::gapfillMisses()` now gap-fills a static raster scan whose returns carry neither `timestamp` nor `row`/`column` data, placing each return on the declared raster by its direction (taking into account the scan's tilt and azimuth offset). Previously it threw. It first checks that the returns lie on the declared raster, and throws if their positions show a wrong size, angular range, tilt or offset. Moving, spinning multibeam and Risley-prism scans still need timestamps or row/column data. A static scan with rounded timestamps can therefore be processed by removing them with `deleteHitData("timestamp")` (and `deleteHitData("target_index")` for multi-return data) before gap-filling, and the rounded-timestamp errors now say so.
- Fixed `LiDARcloud::calculateLeafArea()` accepting rounded timestamps on returns without `target_count` or `target_index`, such as a single-return import: the returns of several pulses sharing one rounded timestamp were inverted as one beam without error. The inversion now rejects a scan whose returns sharing a timestamp point in different directions. When their directions agree but `target_index` or `target_count` contradicts the grouping, the error instead names those columns and says to remove them and keep `timestamp`.

# [1.3.88] 2026-09-23

## Core

- Helios is now licensed under the GNU Lesser General Public License, version 2.1 or (at your option) any later version (`LGPL-2.1-or-later`), replacing GPL-2.0-only. Applications that link against Helios as a library no longer need to be released under the GPL, provided users can replace the linked Helios library with a modified version as LGPL requires; modifications to Helios itself must still be shared under the LGPL.
- `CompoundObject::translate()` is substantially faster for objects with many primitives. The shift is now added directly to the translation column of each primitive's transformation matrix instead of being applied as a general 4x4 matrix product reached through `doesPrimitiveExist()`, `getPrimitiveTransformationMatrix()` and `setPrimitiveTransformationMatrix()`. Primitives whose matrix is not affine still go through the full product, so results are unchanged.
- `Context::copyPrimitiveData()` and `Context::copyPrimitive()` are faster. The former resolves the source and destination primitives once instead of looking each up by UUID for every data type copied, and the latter no longer derives a triangle's vertices and rebuilds a transformation matrix from them only to overwrite that matrix with the source's. Both are on the path that builds plants by copying prototype primitives.

## Plant Architecture

- Plant models in the library can now declare the empirical leaf inclination distribution measured for their species, as Beta distribution parameters given to `registerPlantModel()`, and `PlantArchitecture::buildPlantInstanceFromLibrary()` steers plants of such a model toward that distribution as they grow without the caller asking for it. The declaration is read, replaced or cleared with `getPlantModelLeafInclinationDistribution()`, `setPlantModelLeafInclinationDistribution()` and `doesPlantModelDeclareLeafInclinationDistribution()`; an explicit call to `enablePlantLeafElevationAngleDistributionTracking()` or `disablePlantLeafAngleDistributionTracking()` on a built plant overrides it. A model that declares no distribution consumes no additional random draws and grows exactly the plant it did before.
- The `cowpea` library model now declares the leaf inclination distribution measured for the species (Beta parameters mu=1.398, nu=1.574), so cowpea plants built with `PlantArchitecture::buildPlantInstanceFromLibrary()` are steered toward that distribution as they grow. Cowpea leaf angles therefore differ from previous versions; calling `setPlantModelLeafInclinationDistribution("cowpea", 0, 0)` before building restores the previous behavior.
- The `easternredbud` library model now declares a measured leaf inclination distribution (Beta parameters mu=1.00, nu=2.20, i.e. a mean inclination of about 62 degrees), so redbud plants built with `PlantArchitecture::buildPlantInstanceFromLibrary()` are steered toward that distribution as they grow. Redbud leaf angles therefore differ from previous versions; calling `setPlantModelLeafInclinationDistribution("easternredbud", 0, 0)` before building restores the previous behavior.
- `PlantArchitecture::writePlantStructureXML()` now records the leaf inclination distribution a plant is being steered toward and `readPlantStructureXML()` restores it. Previously a reloaded plant kept the leaf angles it had but silently stopped tracking, so any growth after the read drifted off the distribution with no indication that it had. Azimuth tracking is still not recorded, so a plant tracking both axes returns tracking inclination only, and the steering strength is restored to the default rather than a value the caller chose. Files written before the tag existed still load.
- `PlantArchitecture::registerPlantModel()` takes an additional optional `leaf_inclination_Beta` argument. Existing calls are unaffected, since it defaults to (0,0) meaning the model declares no measured leaf inclination distribution.
- Fixed leaf angle distribution tracking steering the wrong quantity, so that the distribution reported by `PlantArchitecture::getPlantLeafInclinationAngleDistribution()` moved away from the requested Beta distribution on species with non-planar blades. The tracker scored its progress using one mean normal per leaf while the reported distribution bins every blade facet, and on a curved or folded blade these differ: cowpea's facets spread about 13 degrees about the direction the blade faces. Leaf area therefore piled into the steepest bins and the flattest bin never filled at any `lambda_degrees`. Tracking now scores itself over blade facets, so the reported distribution converges on the requested one. Steered leaf angles differ from previous versions for species with curved leaves, including `cowpea`; per-step cost is unchanged, since the facets were already being read to find each blade's direction.
- Leaf angle distribution tracking is substantially faster per growth step. `chooseLeafAngleTarget()` now builds the sine and cosine of each angle bin once per leaf instead of evaluating a trigonometric pair for all 432 bins, and `Phytomer::setLeafNormal()` accepts an optional `current_normal` argument so the tracker can pass the blade normal it has already measured rather than making `setLeafNormal()` re-derive it by re-filtering the leaf object's primitives. Leaf angles are unchanged.
- Fixed leaves placed by `setPetioleLeafGeometry()` being moved off their measured positions as soon as they started expanding. `Phytomer::setPetioleAndLeafScaleFraction()` recomputed every leaf base from `LeafParameters::leaflet_offset` and the petiole parameter length, which is not where a measured leaf sits, so a reconstruction grown forward had its leaflets snap to procedural positions on the first timestep while a leaf held at full size was unaffected. A prescribed leaf now keeps its position along the petiole and its offset from it as the petiole elongates, so it stays attached the way a procedural leaf does.
- Fixed the nitrogen model creating nitrogen as leaves expanded. A leaf's nitrogen per area was carried unchanged onto the area it gained each step, so an expanding leaf appeared to accumulate nitrogen with no supply and a starved canopy could green up on its own. A leaf's nitrogen is now diluted by its growth, and only uptake or remobilization adds to it.
- Fixed the nitrogen model giving a limited supply to the oldest leaves on a plant and none to new ones. The available pool was handed out to leaves in storage order until it ran dry; newly acquired nitrogen now goes first to expanding leaves and then to mature leaves below target, each group sharing what is available in proportion to its demand, so a nitrogen shortage yellows the oldest leaves first.
- Nitrogen remobilization in `PlantArchitecture` now responds to a shortfall rather than to leaf age. When the available pool cannot meet the demand of expanding leaves or growing fruit, mature leaves (oldest first) release nitrogen above `minimum_leaf_N_area` at the first-order rate `NitrogenParameters::leaf_remobilization_rate` (default 0.03/day). Previously remobilization only began once a leaf passed a fraction of `max_leaf_lifespan`, which never happened for library plants whose lifespan is effectively infinite, and it moved an amount per call that depended on the timestep rather than elapsed time. `NitrogenParameters::remobilization_age_threshold` has been removed, so code that sets it must be updated.
- Added leaf senescence to the nitrogen model. Over the final `NitrogenParameters::leaf_senescence_duration_fraction` of `max_leaf_lifespan` a leaf gradually returns `leaf_remobilization_efficiency` of its nitrogen above the minimum to the plant's available pool and yellows before being shed, and nitrogen stress brings the onset forward by up to `stress_senescence_advance_fraction` of the lifespan. Leaves reaching `max_leaf_lifespan` previously took all their nitrogen with them when shed; plants with the default, effectively infinite lifespan are unaffected.
- Added `PlantArchitecture::getPlantAvailableNitrogen()`, which returns the nitrogen in a plant's available pool awaiting allocation to its organs.
- Corrected the nitrogen model documentation, which stated that the Photosynthesis plugin reads `nitrogen_stress_factor` automatically. It does not; calling code must read the stress factor and scale photosynthetic parameters itself.

## Leaf Optics

- Fixed `LeafOptics::run()` in nitrogen mode (`LeafOpticsProperties_Nauto`) holding leaves at a fixed spectrum as their nitrogen changed. Bins were placed only on the first call, so leaves whose nitrogen later moved beyond that range were clamped to the outermost bin for the rest of the run, and a leaf placed in a bin centered at zero nitrogen (as every newly emerged leaf is) could never be reassigned; a time series begun with uniform leaf nitrogen rendered one spectrum throughout. The bins are now rebuilt and all leaves reassigned whenever nitrogen moves outside the range they span.
- `LeafOptics::run()` in nitrogen mode now spaces its `num_bins` spectrum bins evenly across the leaves' nitrogen range instead of at quantiles of the leaf population. Quantile bins piled up wherever many leaves shared a value, leaving the rest of the range to one or two spectra so that leaves of quite different nitrogen rendered identically and the canopy showed hard colour steps.
- Changed the `LeafOpticsProperties_Nauto` reassignment defaults: `reassignment_threshold` is now 0 (relative test disabled, previously 0.30) and `min_reassignment_change` is now 0.05 g N/m² (previously 0.3). The old defaults held a leaf on a bin several bins away from its current nitrogen, e.g. a leaf that filled from 2.2 to 2.5 g N/m² kept the 2.2 spectrum for the rest of a simulation.

## LiDAR

- Fixed `ScanMetadata::rc2direction()` returning directions that did not match the scan grid the synthetic scan actually samples. Its azimuth ran *backwards* from `phiMin` instead of sweeping toward `phiMax`, and both its azimuth and zenith used an exclusive step (dividing by `Nphi`/`Ntheta` rather than `Nphi-1`/`Ntheta-1`), so a (row,column) cell was mapped to the wrong direction: on a 60-degree azimuth window the last column was off by 64 degrees, and a zenith row by several degrees. Users converting scan-table indices to directions, or calling the `addHitPoint(scanID, xyz, row_column, color, data)` overload, received incorrect beam directions. The mapping now matches the documented grid (inclusive endpoints, azimuth increasing with column); the periodic azimuth step of a spinning multibeam scan is unchanged.
- Fixed `ScanMetadata::direction2rc()` binning directions into the wrong scan-grid column and row. It scaled by `Nphi`/`Ntheta` where the grid steps by `Nphi-1`/`Ntheta-1`, stretching the index by `N/(N-1)` and mis-binning roughly half of all columns at any grid size, with the last two columns collapsing into the final cell. It also took the absolute value of the offset from `phiMin`, which folded the sweep back on itself for a scan whose azimuth range crosses 360 degrees; such directions, which `LiDARcloud::getHitRaydir()` reports wrapped into [0,2pi), now unwrap correctly. This affected `LiDARcloud::exportPointCloudPTX()`, which used the mapping to place each return into the PTX grid, so exported PTX files had points written to the wrong grid cells.
- `LiDARcloud::validateRayDirections()` now performs a check again. It compares every hit carrying `row`/`column` hit data against the direction its scan-grid cell maps to and raises an error if they disagree by substantially more than one cell. It had become a no-op after the per-scan hit table it previously walked was removed, and silently validated nothing.
- Removed the bundled libLAS and laszip libraries from `plugins/lidar/lib`. They were never compiled or linked (their CMake integration had been commented out), so LiDAR plug-in functionality is unchanged.

# [1.3.87] 2026-09-19

## Core

- Added `helios::evaluate_Beta_distribution_CDF()` and `helios::invert_Beta_distribution_CDF()`, giving the cumulative distribution function of the leaf inclination distribution sampled by `helios::sample_Beta_distribution()` and its inverse. Added `helios::evaluate_ellipsoidal_azimuth_CDF()` and `helios::invert_ellipsoidal_azimuth_CDF()` for the azimuth distribution sampled by `helios::sample_ellipsoidal_azimuth()`.
- Fixed `Context::setObjectAverageNormal()` giving a different final orientation depending on where the object sat in the scene. After aligning the normal it applies a twist about that normal to bring the object's local x-axis as near to world +x as possible, and the axis it twisted from was computed as a transformed point rather than a transformed direction, so it carried the object's translation. Two identical objects given the same normal a short distance apart ended up rotated by tens of degrees relative to one another.
- Fixed `Context::addMaterial()` leaving primitives without a material when called with a label that already exists. The existing material was erased while primitives assigned to it kept its ID, so the next call to `getPrimitiveColor()`, `setPrimitiveColor()`, `getPrimitiveTextureFile()` or similar on such a primitive threw an uninformative `std::out_of_range`. The material is now reset in place and its primitives stay assigned to it.

## Plant Architecture

- Added `PlantArchitecture::enablePlantLeafAngleDistributionTracking()`, together with elevation-only and azimuth-only forms and `disablePlantLeafAngleDistributionTracking()`, which steer a plant's leaf angles toward a prescribed Beta inclination and ellipsoidal azimuth distribution as the plant grows rather than re-aiming a finished plant. Each leaf is given a target angle as it emerges and turns onto it as it expands, so a fully grown leaf is never moved again and the canopy does not shift between timesteps. A `lambda` argument trades matching the distribution against keeping the leaf angles the model generated; zero leaves the plant unchanged.
- Leaf angle distribution tracking caches the blade primitives of each leaf between growth steps rather than re-selecting them by primitive data every step, roughly halving what tracking adds to `PlantArchitecture::advanceTime()`. Enabling tracking now costs about 50% more growth time than leaving it off, measured from a seedling to 45 days on one cowpea plant and on canopies up to sixteen; the overhead is proportional to leaf count.
- Fixed `PlantArchitecture::duplicatePlantInstance()` not carrying leaf angle distribution tracking onto the copy, so a duplicate of a tracked plant grew untracked with no indication that the setting had been dropped. The tracking configuration is now copied; the duplicate starts with its own empty primitive cache and its own random stream, so the two plants do not draw identical targets.
- Fixed `PlantArchitecture::setPlantLeafElevationAngleDistribution()` and `setPlantLeafAzimuthAngleDistribution()` assigning randomly drawn angles to leaves in traversal order rather than matching them to the leaves as documented. A leaf held more steeply than its neighbour had an even chance of ending up shallower than it, so the plant's leaf arrangement was scrambled while its histogram matched; the matching described in the documentation ran only when an elevation and an azimuth distribution were requested together.
- Fixed `PlantArchitecture::setPlantLeafAngleDistribution()` and its variants rotating every leaf about its own normal so that blades faced world +x regardless of the petiole bearing them, collapsing leaf azimuth across the canopy.
- Fixed leaf angles imposed by `PlantArchitecture::setPlantLeafAngleDistribution()` and its variants being lost when the plant was written with `writePlantStructureXML()` and read back with `readPlantStructureXML()`, which restored the leaf orientations the plant had been grown with.
- `PlantArchitecture::setPlantLeafAngleDistribution()` and its variants now weight the distribution by leaf area rather than by leaf count, matching how `getPlantLeafInclinationAngleDistribution()` reports it, and no longer build an N-by-N matrix over every leaf in the canopy -- imposing a distribution on a large canopy is substantially faster and no longer allocates memory quadratic in the leaf count.
- Added `Phytomer::setLeafNormal()`, which aims a single leaf's blade at a given direction about its own base and records the resulting orientation so that it survives an XML round trip.
- Fixed `PlantArchitecture::getPlantLeafInclinationAngleDistribution()` and `getPlantLeafAzimuthAngleDistribution()` (all overloads) counting petiolule facets as leaf lamina. The petiolule is part of the same Context object as the blade it carries, and its facets wrap a roughly cylindrical stalk, so they contributed area at inclinations where the plant has no leaf surface; on a bean this was about 2% of the reported leaf area and, because the stalk stands closer to vertical than the blade, nearly nine times heavier in the steepest inclination bin than in the flattest. Both distributions now accumulate blade facets only.
- Fixed `PlantArchitecture::readPlantStructureXML()` freezing the stem of a plant that was still growing when `writePlantStructureXML()` saved it. Every phytomer was rebuilt at full elongation and only then given back its saved target length, so an internode that had not finished elongating came back believing it was already full-grown and never elongated again, while the plant's leaves carried on expanding. Affects every species, not only plants reconstructed from measured geometry.
- Fixed the shoot type's phytomer creation function resizing measured internodes built by `PlantArchitecture::addShootFromNodePositions()`. Library creation functions scale an internode's target length by node position or plant age, which shrank reconstructed wood below the geometry it was measured from, or left it elongating on later timesteps. The creation function still runs on measured phytomers, so leaf scale and everything else it sets still apply; only its effect on the measured internode is undone.
- Fixed petiole-free phytomers losing their phyllotactic spiral when `internode.phyllotactic_angle` is given a random distribution. Such a phytomer's direction around the stem was computed as its node index times its own freshly drawn angle rather than as the running sum of the angles below it, so each draw's error was multiplied by the node index and branches seated on a trunk or other leafless axis were scattered around it instead of following the spiral. Constant phyllotactic angles, and phytomers that carry petioles, were unaffected.
- Fixed lateral leaflets of compound leaves being rolled out of the plane of their leaf whenever the petiole rises. The roll that compensates for the petiole's elevation was applied with the wrong sign, so each lateral blade was tilted by twice the elevation instead of lying flat with the rachis, standing fully edge-on at 45 degrees of elevation; terminal leaflets were correct. Affects every compound-leaved species, including tomato, bean, cowpea, soybean and strawberry. Leaves on horizontal petioles, and the sign of a user-set `leaf.roll`, are unchanged.
- Fixed `PlantArchitecture::readPlantStructureXML()` making petioles of still-growing leaves far too thin. The saved base radius is already the petiole's current radius, but the reader multiplied every node beyond the base by the leaf's growth fraction again, so a reloaded young petiole tapered to a fraction of its saved thickness; fully grown leaves were unaffected.
- Fixed `Phytomer::getPetioleLength()` returning 0 for every phytomer, which it had always done. It now reports the mean current arclength of the phytomer's petiole centerlines, and a new `Phytomer::getPetioleLength(uint petiole_index)` overload reports one petiole. Anything deriving a quantity from it -- a rachis length taken as petiole length subtracted from a leaf's reach, for instance -- was silently wrong.
- Fixed a crash when a plant carries petioles with different numbers of leaflets drawn from the same leaf prototype. The cache of unique leaf blades was keyed only on `LeafPrototype::unique_prototype_identifier` and built for the leaflet count of the first phytomer that needed it, so a later phytomer with more leaflets -- a shoot type whose `leaf.prototype` was copied from another type with a different `leaf.leaves_per_petiole` (a one-leaflet cotyledon type copied from a compound type), or a single shoot type whose `leaves_per_petiole` is a random parameter spanning a range -- threw an uncaught `std::out_of_range` from the `Phytomer` constructor with no error message in a release build. Blades are now cached per leaflet count, so each petiole is built from blades made for its own leaflet positions, and `readPlantStructureXML()` restores such a plant instead of rejecting it; species with a single leaflet count per prototype are unchanged.
- Added `ShootParameters::leaf_expansion_rate_max`, a relative expansion rate for the leaves and petioles of a shoot that is separate from `elongation_rate_max`, so a species can expand its leaves faster or slower than it elongates its internodes. It defaults to a negative sentinel meaning "not set", in which case leaves expand at `elongation_rate_max` exactly as before, so every existing shoot type and every model in the plant library is unchanged.
- Petioles now elongate at the shoot's `ShootParameters::elongation_rate_max` rather than at the rate its leaf blades expand, so a petiole keeps extending after the blade it carries has reached full size instead of stopping with it. `Phytomer::setPetioleScaleFraction()` and `Phytomer::setPetioleAndLeafScaleFraction()` set a petiole's elongation independently of its leaves, and `Phytomer::setLeafScaleFraction()` continues to move both together. A shoot type that leaves `ShootParameters::leaf_expansion_rate_max` unset -- the default, and the case for every model in the plant library -- has one rate for both and is unchanged.
- Added `Phytomer::scalePetioleMaxLength()`, the petiole counterpart of `Phytomer::scaleInternodeMaxLength()`. It scales the fully-elongated length every petiole on the phytomer is growing toward while leaving their present length unchanged, so a phytomer creation function can give a leaf born on a young plant a shorter final petiole. `Phytomer::scalePetioleGeometry()` could not be used for this, since it sets the length the petiole has now and the petiole then goes on elongating past it.
- Added `Phytomer::scaleLeafSizeMax()`, the leaf counterpart of `Phytomer::scaleInternodeMaxLength()` and `Phytomer::scalePetioleMaxLength()`. It scales the size every leaf on the phytomer is expanding toward while leaving the blades at their present size, so a leaf built from measured geometry can be handed back to the growth model still the size it was measured and go on expanding. `Phytomer::scaleLeafPrototypeScale()` could not be used for this, since it rescales the blade itself and leaves the expansion fraction unchanged.
- Added `LeafParameters::intercalary_leaflet_scale`, which builds interruptedly pinnate compound leaves -- the form of tomato, potato and much of the Rosaceae, in which small intercalary leaflets sit between the major leaflet pairs. Pairs are counted outward from the tip; the odd-numbered pairs are major and step by `leaflet_scale` once per major pair, and the even-numbered pairs are intercalary at this fraction of the major pair just distal to them, so leaflet size no longer has to fall monotonically from the tip. The total leaflet count is still `leaves_per_petiole`. The default of zero gives the previous simply pinnate behavior and leaves every existing species unchanged.
- Added petiole bending under leaf weight through `PhytomerParameters::petiole.flexibility` (dimensionless bending compliance) and `petiole.flexibility_aging` (timescale over which that compliance grows linearly with age), the petiole counterpart of the leaf prototype `flexibility` parameters. A petiole now arches downward along its length as a tapered cantilever loaded by the leaflets attached to it, bending further as its leaf grows and continuing to lower as it ages, carrying its leaflets with the local curve of the centerline and never passing hanging straight down; petioles set by `PlantArchitecture::setPetioleNodePositions()` or carrying leaves posed by `setPetioleLeafGeometry()` are not bent. The petiole is clamped where it meets the stem, so it goes on leaving the stem at the pitch it was generated with and the droop appears beyond the insertion as curvature accumulating along the length, as measured petioles do. The default of zero leaves every existing species unchanged.
- Fixed the `grapevine_VSP` and `grapevine_Wye` plant library models carrying several times the leaf area of a real vine. Leaf blades were built at roughly 250 cm^2 against the 121-127 cm^2 measured on vertically shoot-positioned vines, and on `grapevine_VSP` the lateral shoots had no shoot type of their own, so each inherited its parent's full-length, full-size-leaf type; since laterals hold over half the leaves on a mature vine, `sumPlantLeafArea()` returned about 19 m^2 per vine, a leaf area index near 4 where VSP canopies run 1.0-1.5. A `grapevine_lateral` shoot type now carries shorter shoots with ~39 cm^2 blades, and both models report a leaf area index of about 1.0-1.5 at maturity.
- The trunk and canes of the `grapevine_VSP` plant library model are now shaped like trained wood and differ from vine to vine, where every vine previously had an identical constant-radius vertical trunk and perfectly straight horizontal canes. The trunk leans and bends slightly, flares at the ground, and ends in a swollen head a little below the fruiting wire; the canes climb from the head onto the wire and then follow it loosely, tapering toward the tip. The variation is bounded, so the trunk stays upright and the canes stay within a few centimeters of the wire. The `trunk_height` build parameter is now the height of the fruiting wire, and the nominal trunk diameter was reduced from 10 cm to 8 cm.
- Corrected the documentation of `PlantArchitecture::setPlantLeafAngleDistribution()`, `setPlantLeafElevationAngleDistribution()` and `setPlantLeafAzimuthAngleDistribution()` (all overloads), which described the leaf angles as being assigned by the Hungarian algorithm. The algorithm has not been used since the assignment was rewritten in v1.3.87; angles are matched to the leaves by rank, weighted by leaf area. The multi-plant `setPlantLeafAzimuthAngleDistribution()` also described its azimuth angles as following a Beta rather than an ellipsoidal distribution.
- Fixed `PlantArchitecture::enableSoftCollisionAvoidance()` and `enableSolidObstacleAvoidance()` switching collision-detection messages on regardless of the plant's own setting, so a plant that had called `disableMessages()` began printing collision and BVH output as soon as avoidance was enabled, with no public call able to silence it. The new `CollisionDetection` instance now inherits the `PlantArchitecture` instance's message setting.

## Radiation

- Fixed `RadiationModel::runBand()` discarding scattered sky radiation whenever a band combined a radiation source, diffuse sky radiation and scattering with emission disabled -- the usual configuration of a shortwave band (present since v1.3.64). Sky radiation was never scattered beyond its first interception while the first bounce of the direct beam was counted twice, so absorbed fluxes and camera images were too low wherever multiply-scattered sky radiation matters, such as NIR deep in a canopy. Bands run with no source, or together with an emitting band, were unaffected.
- Fixed `RadiationModel::runBand()` giving a band a different result when it was run together with bands that have a larger `setScatteringDepth()`. A band whose scattering depth was exhausted kept scattering to the largest depth in the call using another band's reflectivity and transmissivity (Vulkan backend), or stopped the scattering of the remaining bands and had its slot overwritten by theirs (OptiX backends), and a band with a scattering depth of zero had its scattered direct energy launched anyway. Each band now gives the same fluxes as when it is run alone.
- Camera `white_balance` "auto" now balances against the light that actually reaches the surfaces in view. It previously divided each channel by the area under its spectral response, which assumes a spectrally flat light, so under a non-flat source such as a cool-white LED white surfaces rendered with a strong colour cast, and cameras without spectral responses were never balanced; `RadiationModel::runBand()` now scales the red, green and blue bands so that a white surface lit by the sources and sky reaching the view renders neutral, independent of the colours in the scene. A camera that sees no lit surface in one of its bands now prints a warning and is left unbalanced.
- Fixed the primitive data "specular_scale" not scaling specular reflection as documented. The scale was used only if some primitive in the scene had a value above 0: with every primitive at 0, cameras rendered full-strength highlights (a scale of 1) instead of none, and otherwise a primitive with "specular_exponent" but no "specular_scale" rendered no highlight instead of a scale of 1. The OptiX 6.5 backend ignored "specular_scale" entirely. Each primitive's specular reflection is now multiplied by its own "specular_scale", or by 1 when it has none, on all backends.
- Reduced the memory `RadiationModel::runBand()` uses in scenes with cameras but no specular reflection. The buffer of incident radiation read for specular highlights, holding a value for every source, camera, primitive and band on the OptiX backends, is now allocated only when some primitive has the primitive data "specular_exponent".

## Aerial LiDAR

- Fixed `AerialLiDARcloud::gridijk2index()` using the number of cells in y as its row stride where its inverse `gridindex2ijk()` uses the number in x, so the two disagreed on any grid whose x- and y-resolutions differ. Cell (0,1,0) of a 4x8x3 grid resolved to index 8 instead of 4, and 84 of that grid's 96 cells failed the round trip, silently mixing up leaf area and transmission probability between cells.
- The `aeriallidar` plug-in now loads the `visualizer` plug-in it links against when that plug-in is not already in the project's `PLUGINS` list, as the `lidar` plug-in already did. Building a project or test that listed `aeriallidar` alone failed at the CMake configure step with `The dependency target "visualizer" of target "aeriallidar" does not exist`.

## Boundary Layer Conductance

- Fixed the "InclinedPlate" model of `BLConductanceModel::run()` returning NaN for a surface cooler than the air in light wind (e.g., a 20 cm leaf 10 K below air temperature at 0.1 m/s), which the energy balance model then silently replaced with its default temperature. The model switched to the buoyancy-opposing form of the mixed-convection correlation for cool surfaces, although the wind is always transverse to gravity and the documentation specifies the buoyancy-assisting form. The assisting form is now always used, so the conductance of a surface cooler than the air equals that of one warmer by the same amount, and is higher than before.

## Canopy Generator

- Fixed `CanopyGenerator::buildCanopy()` for `WhiteSpruceCanopyParameters` swapping the two values of `canopy_configuration`: "uniform" placed trees at random within their grid cells and "random", the default, placed them on a regular grid. White spruce canopies built with the default parameters are now randomly arranged, as documented; set `canopy_configuration` to "uniform" to keep the regular grid.

## Photosynthesis

- Fixed `PhotosynthesisModel::run()` returning a meaningless `net_photosynthesis` for a primitive whose `boundarylayer_conductance` is zero (or negative, which is clipped to zero) while its `moisture_conductance` is not. Combining the two conductances evaluated 0/0 for hypostomatous leaves, the default, and the Farquhar solver then reported a positive assimilation rate of several umol/m^2/s despite there being no CO2 supply. Such a primitive now gives the same result as one with both conductances zero.

# [1.3.86] 2026-09-10

## Core

- Added `Context::calculateAreaIndex()`, which computes the one-sided leaf or plant area index of a group of primitives on a ground-area basis -- the quantity \f$L\f$ appearing in Beer's law. Four overloads are provided: leaves alone or leaves plus woody elements, each either deriving the ground area from the horizontal footprint of the domain bounding box or taking it explicitly. Woody primitives are counted as one half of their summed one-sided area, since a tube or cone encloses the branch it represents and so sums to the full cylinder surface rather than the projected area. Voxel primitives are rejected, because a voxel's area is its total enclosing surface area rather than a one-sided area.
- Fixed `Context::loadXML()` writing past the end of a stack array when a `<transform>` tag held more than 16 values, which could corrupt memory or crash before the "does not contain exactly 16 data values" error was raised. Such a file is now rejected with that error without touching memory beyond the matrix.
- Fixed `Context::loadPLY()` hanging forever on a PLY file whose header is truncated before the `end_header` line; it now raises an error naming the file. Also fixed `loadPLY()` treating scalar properties of the face element (for example `property int flags`, as some mesh tools export) as vertex properties, which shifted every vertex coordinate by one token and made the load fail with an out-of-range error or, if the tokens happened to parse, silently produce garbled geometry. Face rows are now read property by property so only the vertex index list is used.
- Improved `Context::cropDomainX()`, `cropDomainY()`, `cropDomainZ()` and `cropDomain()` from quadratic to linear time in the number of primitives removed. They deleted rejected primitives one at a time, and each deletion of an object member searched and re-packed the parent object's member list (and rebuilt a Polymesh's face table), so cropping half of a tile or mesh with N primitives cost O(N^2); at 64k primitives the crop is now about 50x faster and the gap grows with scene size.
- Improved `Context::cleanDeletedUUIDs()` and `Context::cleanDeletedObjectIDs()` (all overloads) and the batch form of `Context::deletePrimitive()` from O(N*k) to O(N) for a list of N entries with k stale ones; a list of 320k UUIDs with half deleted now cleans in about a millisecond instead of over a second.

## Energy Balance

- Added `EnergyBalanceModel::enableCanopyAirspaceModel()`, which resolves the within-canopy air temperature and humidity surrounding leaves from a vertically layered resistance network instead of holding them at a prescribed value, so that the canopy feeds back on the air driving its own transpiration. The airspace is divided into vertical layers of equal leaf area index, each exchanging sensible heat and water vapor with its leaves, its neighboring layers, and -- for the outermost layers -- the soil surface and the above-canopy reference air, which is imposed as a fixed boundary condition read from global data `air_temperature_reference`, `air_humidity_reference` and `wind_speed_reference`. Unlike `EnergyBalanceModel::enableAirEnergyBalance()`, which evolves a prognostic boundary layer and thereby assumes a horizontally infinite canopy, this model suits canopies of limited extent subject to advection such as an orchard block; the two determine the same air state and may not both be enabled. `run()` iterates the surface energy balance and the airspace solution to convergence, sets primitive data `air_temperature`, `air_humidity` and `wind_speed` on the canopy primitives, and reports `canopy_air_temperature`, `canopy_air_humidity`, their per-layer counterparts, `aerodynamic_resistance` and `canopy_airspace_iterations` as global data. Because it solves for a steady state it cannot be combined with the form of `run()` that takes a timestep.
- Added `EnergyBalanceModel::disableCanopyAirspaceModel()` and `EnergyBalanceModel::setCanopyAirspaceConvergence()`, the latter setting the temperature tolerance and iteration cap of the canopy airspace solution (default 0.01 K and 50 iterations).

## Plant Architecture

- Fixed `PlantArchitecture::writePlantStructureXML()` recording a shoot built by `PlantArchitecture::addShootFromNodePositions()` with one node per internode segment rather than one node per phytomer, so that `PlantArchitecture::readPlantStructureXML()` rebuilt it with `PhytomerParameters::internode.length_segments` times as many phytomers, each that fraction of its measured length. A bean stem built as three 0.1 m phytomers of a shoot type with two length segments came back as six phytomers of 0.05 m. The shape, endpoints and radii were reproduced exactly, so the discrepancy showed up only in the phytomer count and in per-phytomer quantities derived from it; shoot types with a single length segment were unaffected.
- Fixed the carbohydrate model being applied once per plant in the model on every sub-step of `PlantArchitecture::advanceTime()`. Each carbon-balance step (maintenance respiration, growth cost, starch sequestration and transfer, phyllochron adjustment, organ abortion) iterated over every plant rather than only the plant being advanced, so with N plants every shoot's pool was debited N times per sub-step and advancing a single plant also ran the carbon balance on all others. Multi-plant simulations with the carbon model enabled starved and pruned shoots far too early; single-plant runs were unaffected.
- Fixed `PlantArchitecture::advanceTime()` producing different plants depending on how the time span was split across calls. The sub-step was chosen from the phyllochrons of shoots existing when the call began, and each shoot added at most one phytomer per sub-step, so a shoot type with a shorter phyllochron than its parent that emerged during the call (bindweed primary shoots, grapevine main shoots) grew at the parent's slower rate when a season was advanced in one call but at its own rate when advanced a day at a time. Epicormic shoot emergence was also resampled over the full call span on every sub-step, inflating emergence by the number of sub-steps. Plants still depend somewhat on how the span is split, because bud break is resolved to the sub-step. Results change from previous versions for such plants and for any plant using `enableEpicormicChildShoots()`.
- Added `PlantArchitecture::setPetioleLeafCount()`, which changes the number of leaves (leaflets) on one petiole of an existing phytomer by rebuilding them procedurally. Previously the count was fixed by the shoot type's `leaf.leaves_per_petiole` for every phytomer, so a measured compound leaf with a different number of leaflets could not be prescribed with `setPetioleLeafGeometry()`.
- **Breaking change:** `PlantArchitecture::setPetioleLeafGeometry()` now applies a prescribed leaf's roll, pitch and yaw as intrinsic rotations in the leaf's rest frame on its petiole, the same way for every leaf. Previously they went through the procedural placement chain, so a single leaf's roll flipped sign on alternate nodes, a lateral leaflet's roll was mirrored by side and offset by the petiole's elevation, a terminal leaflet ignored its roll and yaw, and yaw turned about the world vertical; the same angles therefore gave differently posed blades depending on where the leaf sat. Leaves prescribed with given angles in v1.3.85 are posed differently by this version, so angles fitted or tuned against v1.3.85 must be re-derived.
- Fixed `PlantArchitecture::setPetioleLeafGeometry()` leaving the blade primitives of a re-prescribed leaf without the `object_label` primitive data of "leaf". The first prescription copied a labelled cached prototype, but every later one rebuilt the leaf from the prototype function and dropped the label, so anything selecting leaves by label (per-organ area sums, optical properties, the sorting of blades from petioles) silently missed those leaves.
- Fixed `PlantArchitecture::readPlantStructureXML()` rejecting any file written before `<leaf_prototype>` was recorded, and any file containing a leaf rebuilt by `setPetioleLeafGeometry()` or `setPetioleLeafCount()`, with an error that the prototype index exceeds the number of unique prototypes.
- Fixed `PlantArchitecture::writePlantStructureXML()` and `readPlantStructureXML()` losing prescribed organ geometry: petiole paths set by `setPetioleNodePositions()` and the poses and base positions of leaves set by `setPetioleLeafGeometry()` were not saved, and the petioles and leaves of a shoot built by `addShootFromNodePositions()` came back as the shoot type would have generated them. All of these are now written and restored.
- Added `PlantArchitecture::setShootInternodeLengthMax()`, which sets the target length of internodes grown at the apex of an existing shoot. A shoot built by `addShootFromNodePositions()` grows toward the mean of its prescribed internode lengths, and there was previously no way to change that, so a measured seedling (whose measured stem is mostly hypocotyl) could not be grown forward with realistic internodes. The value is not saved by `writePlantStructureXML()`, so it must be set again after `readPlantStructureXML()`.

## Visualizer

- Fixed the headless EGL build (`HELIOS_VISUALIZER_EGL`) failing to compile on Linux, where `<EGL/egl.h>` defaulted to the X11 platform and pulled in `Xlib.h`, whose `Colormap` typedef collides with the Helios `Colormap` struct declared in `Visualizer.h`. The EGL context is created through `EGL_PLATFORM_DEVICE_EXT` with pbuffer surfaces and never uses an X11 display, so the X11 platform headers are now suppressed.
- Fixed `Visualizer::plotUpdate()` and `Visualizer::printWindow()` never showing changes made to a primitive after it was first displayed. Since v1.3.83 the Visualizer skipped re-uploading any primitive it had already sent to the GPU, so translating, rotating, scaling or recoloring an existing primitive, changing its texture through the per-primitive texture setters, changing the data it is colored by, or calling `colorContextPrimitivesRandomly()`, `colorContextObjectsRandomly()`, `setColorbarRange()` or `setColormap()` after the first frame had no visible effect until the geometry was cleared and rebuilt; a growth time-lapse driven by `PlantArchitecture::advanceTime()` showed leaves frozen at their first-frame size. Each uploaded primitive is now tracked with a fingerprint of its transform, color, texture and color-by data so that only primitives that changed are re-uploaded, a change to the color mapping recolors the displayed geometry in a single pass, and the automatic colorbar range spans every displayed data-colored primitive rather than only those modified since `Context::markGeometryClean()`. Object data changed with `Context::setObjectData()` after `Context::markGeometryClean()`, hiding or showing a primitive, and changes made only through material setters are still not shown until the geometry is rebuilt.
- Fixed textured Context voxels being drawn by `Visualizer::plotUpdate()` and `printWindow()` with the texture and color override reversed: a voxel whose texture color was not overridden showed its flat primitive color instead of its texture, and a voxel whose texture color was overridden showed its texture instead of its color. Voxels now follow the same override rule as every other primitive type.
- Fixed point culling in `Visualizer::plotUpdate()` and `printWindow()` scaling quadratically with the number of points added with `addPoint()`, which made a point cloud of a few hundred thousand points take minutes to render and a cloud of two million points effectively never finish. The frustum and distance passes also assigned each point's visibility to an unrelated point (the lookup ran in hash order rather than insertion order), so culling hid an arbitrary subset of the cloud, and the rendered-point count reported by `getPointRenderingMetrics()` never decreased. Both passes are now linear, act on the correct point, and the distance pass no longer re-shows points the frustum pass had culled.
- Fixed `Visualizer::plotUpdate()` and `printWindow()` intermittently throwing "UUID of N does not exist in the visualizer geometry" when Context geometry was drawn together with geometry added directly to the Visualizer (`addPoint()`, `addLine()`, text). Such geometry carries a random 64-bit ID, and material assignment truncated it to a 32-bit UUID and mistook it for whatever Context primitive had that UUID; when that primitive was hidden (for example a plant model's cached leaf prototypes) the render aborted. With a large point cloud overlaid on a plant model this happened on a large fraction of renders. Recoloring the scene, for example after `colorContextPrimitivesByData()`, likewise painted such geometry with the colormap color of the Context primitive its truncated ID matched.

## LiDAR

- Fixed `LiDARcloud::lastHitFilter()` doing the opposite of what it documents: it deleted the last return of every pulse and kept all earlier returns, so a multi-return cloud filtered to "last hits only" contained everything except the last hits. It now keeps exactly the final return of each pulse, mirroring `firstHitFilter()`.
- Fixed the leaf-area inversion counting beams that were intercepted in front of a voxel as beams that entered it. `getCellBeamCount()`, the sampling variance from `getCellLADVariance()`, the intervals from `getCellLeafAreaConfidenceInterval()` and `getGroupLADConfidenceInterval()`, `exportLeafAreaUncertainty()`, and the `min_voxel_hits` threshold of `calculateLeafArea()` used the number of beams whose ray line crossed the voxel rather than the number that reached it, so for occluded voxels deep in a canopy the beam count was inflated by every beam blocked in front of them and the reported confidence intervals were far too narrow. The beam count, mean path length and variance are now computed over the same population of beams as the transmission probability.
- Per-hit scalar data columns are now typed and stored narrow while their values allow it, with one presence bit per hit instead of a byte: `target_index`, `target_count`, `is_miss`, `nRaysHit`, `channel`, `gapfillMisses_code`, `row` and `column` start as 32-bit integers, `intensity`, `distance`, `deviation`, `echo_width`, `reflectance` and `reflectivity_lidar` as 32-bit floats, and `timestamp`, `pulse_id`, `origin_x/y/z` and every unrecognized label as 64-bit doubles. A narrow column widens to double on the first value it does not hold exactly, so every value reads back exactly as stored; a label costs 4.125 bytes per hit instead of 9 while it stays narrow, which `estimateHitPointMemory()` reflects. `LiDARcloud::createHitDataColumn()` fixes a label's type explicitly (an explicit integer column rejects a non-integral value with an error; an explicit float column stores at float precision), `getHitDataType()` reports the current type, and `getHitDataColumn()`/`getScanHitDataColumn()` gained `float` and `int32_t` overloads, the latter raising an error for a value that is not a 32-bit integer. A NaN passed to `addHitPoint()` now leaves the label absent on that hit, as in `addHitPoints()`, rather than storing a NaN.
- Added `LiDARcloud::addHitPoints()`, a bulk ingest that appends `n` hits from contiguous double-precision position and value arrays with a single capacity check and a single growth of the cloud, so a loop over row chunks read from disk costs amortised constant time per point; with `reserveHitPoints()` first there is no growth transient at all. `addHitPoint()` now also honours the `setMaxHitPoints()` cap, and a rejected `addHitPoint()` (an unknown scan, a value an explicitly typed column cannot take, the cap) no longer collapses the cloud's virtualized misses into stored points or creates columns before raising its error.
- `triangulateHitPoints()` and `calculateLeafArea()` no longer walk the whole cloud once per scan: each scan's hits are located through a per-scan index built once for the cloud, and the inversion's working arrays are sized to the scan being processed rather than to `getHitCount()` (previously a `getHitCount()`-sized map was allocated per scan). Per-hit string-keyed data lookups in those paths were replaced by column reads. On a regular `addGrid()` lattice, hits are now binned to voxels arithmetically instead of by testing every cell per hit, removing an O(hits x cells) pass from both operations. Results are unchanged. The index is rebuilt at most once after each change even when const readers are called from several threads at once.
- Added per-scan bulk readers `LiDARcloud::getScanHitCount()`, `getScanHitXYZColumn()`, `getScanHitDataColumn()` and `getScanHitIndices()`, which cost O(hits in the scan) rather than O(hits in the cloud).
- Added block-tiled leaf-area inversion: `calculateLeafArea()` overloads taking an inclusive lattice range `(ijk_min, ijk_max)` invert only those cells, leave the rest untouched, and size their scratch (including the parallel walk's per-thread copies) to the block, so a grid can be inverted block by block from one culled cloud per block. `getCellGlobalIJK()` and `getGridGlobalCount()` expose the lattice coordinates.
- Added `LiDARcloud::setTriangulationSink()`, which hands each scan's triangles to a callback instead of retaining the mesh while keeping the per-voxel sums `calculateLeafArea()` needs, and `setSyntheticScanHitSink()`, which reports each traced chunk of `syntheticScan()` as soon as it is stored so the caller can write it out and release it with the new order-preserving `deleteHitPoints(first, count)`. A synthetic scan's chunk size now also accounts for the per-return staging cost, never below the existing GPU batch floor, and a seeded `syntheticScan()` no longer depends on how it is chunked: the beam-footprint random numbers are drawn in single-chunk order however the scan is divided, so a scan that previously ran in several chunks (a small `setSyntheticScanMemoryBudget()`, or a very large scan) now reproduces the single-chunk realization for its seed.
- The timestamp path of `LiDARcloud::gapfillMisses()` (scans with per-hit timestamps but no row/column indices) now synthesizes the same miss population as the row/column path, through the same code: each return is attached to its scan-grid cell from the pulse clock (the declared clock when it reproduces the timestamps, otherwise a period and anchor recovered from the data), the cells are recorded as `row`/`column` hit data, and one miss is synthesized for every empty cell of the declared grid along the direction of the fitted scan-grid model, held in virtualized form. Previously this path interpolated misses only along sweeps that contained returns, placed them by interpolating between neighbouring returns, and stored every one as a hit point (a 30-million-return scan on a production raster cost gigabytes and its misses carried `gapfillMisses_code` 2 and 3 for edge extrapolation, which no longer exist: every synthesized miss is code 1). `gapfill_grid_only` now restricts the fill to rows whose beams reach the voxel grid. Moving-platform scans are supported on this path with each miss emitted from the platform pose at its pulse's time, reported through `getHitOrigin()` and `origin_x`/`origin_y`/`origin_z`. `gapfillMissesCount()` no longer collects the filled positions it does not return.
- The scan-grid model that places synthesized misses is now fitted in the scanner head's own frame (the head axis is estimated from the returns, so a scanner that was not level is modelled exactly instead of leaving a tilt-sized error in every miss), gained a row term in the azimuth (the continuous head rotation during a column sweep, which Helios' own synthetic scanner models), and gained per-row zenith and azimuth corrections where the sweep measurably bows, as a real mirror does. Both gap-filling paths use it. For a static scan whose returns carry timestamps, the row/column path now stamps its misses on the clock recovered from those timestamps rather than the scan's declared default of one unit per pulse from zero.
- The timestamp path of `gapfillMisses()` now measures a static scan's raster from the timestamps and the beam angles whenever the declared clock and size do not describe the returns, so a declared size that only approximates the instrument's (for example one estimated from the point count) still yields the instrument's misses: columns are cut where the beam's zenith jumps back, whatever the mirror's dead time between columns; rows are counted in pulses from each column's first return and anchored to the declared zenith range; columns are numbered by the column period and anchored to the declared azimuth range (from the first column with a return on a full turn), so empty leading columns are filled; the raster holds as many rows and columns of the measured spacing as the declared angular extent spans, and that measured size replaces the declared one (`getScanSizeTheta()`/`getScanSizePhi()`). Previously such a scan was filled only in part: a 150 x 200 raster declared as 142 x 211 or 158 x 190 received about 93% of its misses. `gapfill_grid_only` selects rows by the grid's zenith range measured about the fitted head axis, exactly. Validated against a RIEGL VZ-series scan exported with its 7.5 million exact misses, declared as 2,600 x 7,000 over the zenith extent of its returns: gap-filling the returns alone reproduced 99.8% of the recorded misses within 1.5 row steps, at a median direction error of 0.016 degrees.
- Fixed `gapfillMisses()` placing synthesized misses degrees off the scanner's beams whenever returns near the zenith or nadir were present, which includes any full-sphere raster: the azimuth fit unwrapped its samples in a single chain, so one pole return (whose azimuth is meaningless) could put every later column on the wrong branch. On the synthetic scanner's full-sphere raster the misses were on average about 2 degrees (up to 8 degrees) off the misses the scanner records itself; they are now within 0.03 degrees. Returns are weighted by how well their direction determines the azimuth, and the fitted head axis is used only when it fits better than the world frame.
- `gapfillMisses()` no longer collapses the virtualized misses of other scans into stored points when it writes `is_miss`, `gapfillMisses_code` or `row`/`column` data onto a scan's returns, so gap-filling the scans of a cloud one after another keeps every scan's misses at about a bit per scan-grid cell.
- `triangulateHitPoints()` now starts each run from an empty mesh; previously a second call appended its triangles to those of the first.
- Removed the per-scan (row, column) hit table that `addScan()` allocated at 4 bytes per scan-grid cell (hundreds of megabytes for a production raster) but that no ingest path ever wrote, so `getHitIndex()` returned -1 for every cell. `getHitIndex()` now finds the hit whose `row`/`column` hit data names the cell -- a stored return, or the virtualized miss gap-filling synthesized there -- and returns -1 for an empty cell; it raises an error for a scan none of whose hits carry `row`/`column` data. `validateRayDirections()` is unchanged: it rejects moving-platform scans and performs no per-hit check for static scans.
- `LiDARcloud::calculateLeafArea()` now accounts for returns that were removed from a multi-return pulse, for example by cropping the cloud to the voxel grid or by a ground filter, when the surviving returns still carry `target_index` and `target_count`. Previously a pulse whose later returns had been deleted counted its surviving in-voxel return as the whole beam, so a mostly transmitted beam read as fully intercepted and leaf area density came out too high. Removed returns beyond the last surviving return are now counted as transmitted, and returns removed from between two surviving returns cannot be placed and are left out. Added `LiDARcloud::getCroppedReturnStats()`, which reports how many removed returns the last inversion placed before, beyond or between surviving returns.

## Radiation

- Fixed `RadiationModel::runBand()` rebuilding surface radiative properties through a different code path on every call after the first. Unless a source or band had been added or a spectrum changed in between, the second and later calls re-integrated every `reflectivity_spectrum`/`transmissivity_spectrum` per primitive with no caching (minutes of host time per call on large canopies), let a spectrum override a per-band `reflectivity_<band>`/`transmissivity_<band>` value so absorbed fluxes differed from the first call, and threw "Band has no wavelength bounds" for a camera-only band that had rendered fine on the first call. All calls now use the single cached builder with the documented per-band-overrides-spectrum precedence.
- Fixed every radiation camera after the first rendering scattered radiance weighted by the first camera's spectral response. The direct, diffuse and scattering ray launches accumulated camera-weighted scatter for a single camera and `RadiationModel::runBand()` handed that one result to every camera, so with two or more cameras whose `setCameraSpectralResponse()` curves differed, only the first camera's image was correct and the others reproduced its weighting. Each camera now accumulates and integrates scatter weighted by its own response, on all three ray-tracing backends.
- Fixed `RadiationModel::runBand()` failing on a band whose direct ray count is zero, as an emission-only longwave band set up with `setDirectRayCount(band, 0)` is. The direct ray launch was issued with no rays: on the OptiX 8 backend it aborted the run with "OPTIX_ERROR_INVALID_VALUE", and on the OptiX 6 backend it divided by zero while sizing its launch batches and then skipped the launch without reporting anything. Both backends now skip a launch that has no rays, matching the diffuse launch, which already did.

## Collision Detection

- Fixed `CollisionDetection` never noticing that a primitive already in the BVH had been translated, rotated or scaled in place. `ensureBVHCurrent()` compared only UUID sets, so `castRay()`, `castRays()`, `castRaysSoA()` and `findCollisions()` kept using the old bounding boxes until `rebuildBVH()` was called by hand, and even after that call the batched ray casters intersected against a stale vertex cache, so rays through the primitive's new position missed it and rays through its old position could still hit. While automatic BVH rebuilds are enabled, a move is now detected and triggers a rebuild on the next query, and a rebuild refreshes the cached vertices of exactly the primitives that moved. A move is not detected once the geometry has been marked clean with `Context::markGeometryClean()`, or by a target-restricted query whose target set is unchanged.
- Fixed the target-restricted `CollisionDetection::findCollisions()` overload leaving the BVH narrowed to its targets after it returned, so every later query that meant "all geometry" (the unrestricted `findCollisions()` overloads, `castRay()` with no targets and the batched ray casters) silently ignored all primitives outside those targets until `rebuildBVH()` was called by hand. While automatic BVH rebuilds are enabled, a query-scoped restriction is now widened automatically by the next all-geometry query; a BVH explicitly built over a subset with `buildBVH()` keeps its restriction, including across a target-restricted query, which no longer discards it.

## Plant Hydraulics

- Fixed `PlantHydraulicsModel::run()` computing stem and root water potentials from the whole-plant sum of `latent_flux` (W) instead of the leaf-area-weighted mean (W/m^2) that the per-unit-area hydraulic conductances require. Root and stem water potential drops below the soil water potential were scaled by the plant's total leaf area in m^2, so a 50 m^2 tree was 50x too dry and a 0.05 m^2 seedling 20x too wet; leaf water potentials inherited the error through the stem potential. Plants with exactly 1 m^2 of leaf area were unaffected.

## Boundary Layer Conductance

- Fixed the "InclinedPlate" model of `BLConductanceModel::run()` returning a boundary-layer conductance in m/s instead of mol/m^2/s when the wind speed is zero. The pure free-convection branch omitted the molar density of air, so still-air conditions (greenhouses, night, chambers) gave a conductance about 41 times too small, with a corresponding jump when the wind speed crossed from zero to any positive value; the energy balance then saw a nearly insulated leaf and the stomatal models a boundary-layer conductance far too low.

# [1.3.85] 2026-09-08

## Core

- Fixed `helios::randu()` and `helios::randu(int,int)` drawing from vastly fewer distinct values on Windows than on Linux or macOS. They were built on `std::rand()` scaled by `RAND_MAX`, which is 32767 under MSVC against 2147483647 under glibc, so on Windows `randu(0,N-1)` could only ever return one of about 32768 evenly-spaced values -- for any collection larger than that, most elements could never be selected. Both now use `std::mt19937`, which behaves identically on every platform, backed by a thread-local engine so the functions remain safe to call from parallel regions.
- Fixed `helios::randu(int,int)` and `Context::randu(int,int)` returning the two endpoints of the range only about half as often as the interior values, because a continuous draw over a half-open interval was rounded to nearest. Both now use `std::uniform_int_distribution` and are uniform over the inclusive range; `LiDARcloud` leaf-group and triangle index draws were the main callers affected.
- Added `helios::seedRandomGenerator()`, which seeds the generator behind the free-function `helios::randu()` so that a run using it can be reproduced. The generator is otherwise seeded non-deterministically from `std::random_device`, replacing the previous dependence on whether some plug-in had called `std::srand()`. The generator is shared across threads and access to it is synchronized, so a seed set from any thread applies to every subsequent `randu()` call; note that seeding fixes the sequence of values drawn rather than which thread draws which value, so it does not by itself make a parallel loop reproducible.
- Meshes loaded by `Context::loadOBJ()` and `Context::loadPLY()` from a file that supplies no vertex normals now have normals generated from the mesh connectivity, and report `NORMAL_SOURCE_COMPUTED` rather than `NORMAL_SOURCE_NONE`. Most exporters omit normals unless explicitly asked, so such a mesh previously fell back to per-face normals and rendered faceted however the shading model was configured -- a curved imported surface could not be shaded smoothly without the caller calling `Context::computePolymeshObjectVertexNormals()` itself. Normals are blended across every edge so that the mesh's shared-vertex topology is left intact and queries such as `Context::isPolymeshObjectClosed()` and `Context::getPolymeshObjectVolume()` are unaffected; normals authored in the file are never overwritten.
- Fixed `helios::validateOutputPath()` appending a redundant separator to a path that already ended in one, producing `"dir//"` or, on Windows, `"dir\/"`. The trailing-separator check was applied to `std::filesystem::path::parent_path()`, which never retains a trailing separator, so the condition was always true.
- `Context::loadOBJ()` now returns the same UUIDs in the same order on every run regardless of thread count. Triangles were appended to a shared list from inside an OpenMP critical section taken once per triangle, so the ordering followed thread scheduling; each face now fills its own bucket and the buckets are concatenated in face order, which also removes the lock contention that made the loop slower with more threads.
- Fixed `Context::addTile()` producing untextured black geometry when given a texture file. The sub-patches were created with the texture but then assigned the default material, and because the renderer takes the texture from the material rather than from the primitive, the tile drew as the default material's flat color; `Context::getPrimitiveTextureFile()` also reported no texture for them. A texture-carrying material is now created and shared across the tile's sub-patches, matching `Context::addPatch()` and `Context::addTileObject()`, which were unaffected. This is what made the leaves of the "olive" plant-architecture library model render as black rectangles.
- Fixed the textured overloads of `Context::addTile()`, `Context::addTileObject()` and `Context::addAdaptiveTileObject()` not invalidating the `Context::getAllUUIDs()` cache. These build their sub-patches directly rather than through `Context::addPatch()`, so a textured tile added after anything had already called `getAllUUIDs()` was absent from every subsequent call until some other operation happened to invalidate the cache, leaving the primitives invisible to any caller that enumerates the Context. The untextured overloads delegate to `addPatch()` and were never affected.
- The CMake project template now warns when no build type is specified and the build defaults to Debug, and prints a reminder on multi-config generators that `cmake --build . --config Release` is required. An accidentally-Debug Helios build is dramatically slower, most severely on Windows where MSVC's Debug defaults add `/RTC1` instrumentation around every local, with nothing in the output to explain the slowdown.

## Collision Detection

- Fixed cone-based queries returning a different answer on each run against unchanged geometry. `CollisionDetection::findNearestSolidObstacleInCone()` and `CollisionDetection::detectGapsInCone()` spread sample directions across the cone, and those directions were drawn from a `std::mt19937` seeded from `std::random_device` on every call, so the reported obstacle distance and direction varied between runs and an obstacle covering only part of the cone was found on some runs and missed on others -- with no way for a caller to seed it and reproduce a result. The samples are now placed on a deterministic equal-area spiral over the cone, which is both repeatable and more evenly distributed than the random draws, so small obstacles that random clumping could hide in are now resolved.
- `CollisionDetection::calculateVoxelRayPathLengths()` now returns hits in a fixed, ray-ordered sequence rather than one that depends on thread scheduling, and no longer takes a lock for every ray-voxel intersection. The loop is parallelized over voxels instead of rays so each iteration is the sole writer of its own result.

## Plant Architecture

- Fixed plant organs built from more than one material keeping an internal auto-generated label on all but the first material, which left them out of `Context::listMaterials()` and so unreachable for the user to edit. Only the material of the object's first primitive was renamed to the descriptive `<plant>_<shoot type>_<organ>` form. The olive leaf, which is built from separate upper- and lower-surface textures, was the case in the library: its lower surface never appeared in the material listing.
- Cowpea pods in the "cowpea" library model now sit above the foliage rather than inside it. Floral buds were allowed on every node of a second-order shoot and on every node above the fifth of the main stem and its branches, so most peduncles started at about half the canopy height, and the pendant pod hung back down into the leaves even though the peduncle itself reached the canopy surface. Floral buds are now confined to the upper half of every shoot, and the plant has fewer, longer internodes (13 nodes of up to 4 cm, in place of 20 of 2.5 cm) and slightly smaller leaflets, which halves its leaf area to about 0.8 m2 per mature plant in line with field measurements. `ShootParameters::flower_bud_break_probability` was raised to keep the number of peduncles per plant unchanged. Pods hidden from above by the plant's own leaves fell from about 16% to 5% of pod area on an isolated plant.
- Leaves generated by `GenericLeafPrototype()` now carry vertex normals, so they shade smoothly rather than as flat facets. The blade is assembled from individual triangles, which supply only a face normal, and Helios does not synthesize vertex normals implicitly -- so a generated leaf rendered faceted no matter how the renderer was configured, and the midrib fold and lateral curl described by the leaf lattice read as flat panels. Normals are computed across every edge of the blade, which leaves the vertex ordering of the underlying lattice unchanged. Affects every species whose leaves are generated rather than loaded from a mesh file.
- Fixed a child shoot losing its outward offset from the parent as soon as the plant grew. `Shoot::updateShootNodes()`, which runs whenever a parent's nodes are rebuilt and therefore on every timestep, re-derived a child's base as the parent's node position alone, discarding the offset that `addChildShoot()` had applied to seat the branch on the parent's surface. Every branch dropped onto the axis of the shoot it came from, and because the correction cascades to descendants the displacement compounded down each branch order; a manually-built skeleton was pulled visibly out of shape by the first call to `advanceTime()`. The offset is now re-applied on each update, cached per shoot and re-derived only when the parent internode turns or thickens.
- Fixed `PlantArchitecture::addChildShoot()` placing the base of a child shoot at the wrong point on its parent when the parent phytomer has no petioles. The base is offset by the parent's radius so the branch emerges from the parent's surface, but with no petiole present to give a direction the offset was applied along the parent's own internode axis, which points along the parent rather than away from it. On a petiole-free plant -- a leafless woody skeleton, or any shoot type defined with `petioles_per_internode = 0` -- every child was therefore shifted up its parent by 0.9 of the parent radius instead of outward. The direction is now taken from the child's own base rotation, so the base is displaced radially and toward the side of the parent that child actually grows out of; two shoots leaving one node in opposite directions no longer emerge on the same side. Plants whose phytomers carry petioles are unaffected.
- Added `PlantArchitecture::addShootFromNodePositions()`, which builds a shoot from caller-supplied internode node positions and radii rather than generating its path from the shoot type's curvature and tortuosity parameters. This is intended for reconstructing a plant from measured geometry such as a QSM, a digitized skeleton or photogrammetry: a shoot built through `addBaseStemShoot()`, `appendShoot()` or `addChildShoot()` is extrapolated from its base rotation and so cannot follow a measured curve, and approximating one by chaining many short shoots produced a separate capped tube object per link, leaving visible gaps wherever the path bent. The whole branch is now one shoot rendered as one continuous tube, with the usual phytomer, bud, petiole and leaf structure, and it can be grown normally with `advanceTime()`.
- Added `PlantArchitecture::setPetioleNodePositions()` and `PlantArchitecture::setPetioleLeafGeometry()`, which prescribe the path of a petiole and the base position, orientation and size of the leaves on it from measured geometry. These are the organ-level counterpart of `addShootFromNodePositions()`, intended for reconstructing a plant from per-organ-labelled measurements such as a segmented point cloud, where petiole path and leaflet placement were previously generated from the shoot type's parameters with no way to set them. The prescribed geometry is not re-scaled, re-placed or re-seated by `advanceTime()`, and prescribed leaves are additionally exempt from the self-weight droop. Petiole node counts are free, but the number of leaves on a petiole is fixed when the phytomer is created and a mismatch is rejected; leaf rotations are given in the petiole and internode frame rather than the world frame.
- Fixed the random placement of berries within a grape cluster using `std::rand()` scaled by `RAND_MAX`, which gave Windows roughly 65000 times fewer distinct positions than Linux and so made clusters visibly less varied there. Berry positions now draw from `helios::randu()`, which behaves identically on every platform.
- Fixed the pipe model that sets internode girth counting the area of every inflorescence, not just a terminal one, so that a woody plant's trunk thickened in response to its own bloom. Because the radius only ever increases, the thickening was permanent: an eastern redbud, which is cauliflorous and flowers heavily on old wood, kept a trunk sized by flowers it had long since dropped -- on a QSM-based reconstruction the bloom was 99% of the trunk's supported area for about two weeks and left the trunk 87% thicker for the rest of its life. Only an inflorescence borne on the shoot apex of a herbaceous stem now counts, via the new `Phytomer::inflorescenceLoadsStem()`, which is what the term was introduced for in v1.3.84; the sorghum and maize culm taper is unchanged. `Phytomer::getInflorescenceArea()` still reports the area of every inflorescence.
- Added an overload of `PlantArchitecture::addShootFromNodePositions()` taking a separate growth shoot type, so that the parameters used to build measured geometry and the parameters governing how that shoot grows afterwards no longer have to be the same. Reconstructing measured wood requires zeroing curvature and tortuosity and raising `ShootParameters::max_nodes` above the longest measured branch, and until now those build-time values also governed new growth: shoots grown from a reconstruction came out perfectly straight and never reached their node cap, with no error raised. The growth type now supplies the node caps, the gravitropic curvature of phytomers added at the apex, and the type of the shoots the vegetative buds on measured wood produce; `ShootParameters::girth_area_factor` and bud-break probability are deliberately still taken from the shoot the wood belongs to. The existing single-type form is unchanged. `PlantArchitecture::duplicatePlantInstance()` and `PlantArchitecture::readPlantStructureXML()` both carry the growth type across, so a copied or reloaded reconstruction grows the same way the original did.
- Fixed `PlantArchitecture::readPlantStructureXML()` restoring petioles at slightly the wrong angle, which tilted every leaf hanging from them. The axes a petiole was built from were not saved, so reading re-derived them by replaying the rotation chain against the previous phytomer's petiole axis; because each phytomer was reached through the one below it, small discrepancies accumulated along a shoot and were worst at the growing tip, where a phytomer a day or two old came back with its petiole up to 6 degrees out. `writePlantStructureXML()` now records the axes and reading uses them directly. Over a twenty-seed sweep the worst cowpea leaf moved from 12.7 degrees off the grown plant's orientation to 0.18. Files written before this change are still read with the previous re-derivation.
- Fixed a child shoot being lifted off the node it attaches to instead of being pushed out of its parent's surface, leaving a visible gap at the junction with the parent's petiole exposed through it. The base of a child shoot is displaced one parent radius "outward", but the direction used was the parent's raw petiole axis, and a petiole is not perpendicular to the stem -- a soybean petiole leaves at roughly 22 degrees from the stem, so most of the displacement went up the stem rather than away from it. Only the component perpendicular to the parent's axis is now used, so the offset is purely radial and the shoot meets its parent at the attachment node. Species whose petioles leave the stem near perpendicular are largely unaffected.
- Fixed a shoot created by `PlantArchitecture::appendShoot()` being displaced sideways off the axis of the shoot it continues. An appended shoot carries its parent's axis onward from the tip, but `Shoot::updateShootNodes()` re-seated it using the rule meant for a lateral branch, offsetting the base by 0.9 of the parent's radius away from the parent's axis; because the offset is proportional to the radius it grew as the stem thickened, and it was re-applied on every timestep. In the soybean, bean and cowpea models this appeared as the trifoliate shoot floating off to the side of the unifoliate shoot below it instead of continuing it, with the break widening as the plant matured. Appended shoots are now seated on the parent's axis, and `appendShoot()` places its base on the parent's node tip so that the first timestep of growth no longer shifts the shoot. Lateral branches from `addChildShoot()` keep their outward offset and are unaffected.
- Fixed `PlantArchitecture::readPlantStructureXML()` failing outright on any plant whose shoot type sets `petiole.petioles_per_internode = 0`, which is the usual configuration for a leafless woody skeleton. Reading such a file raised `ERROR (Phytomer::getPetioleAxisVector): Petiole index out of range` because the parent petiole axis was read directly rather than substituting the notional "ghost petiole" that shoot construction uses for a petiole-free phytomer, so a plant of this kind could be written but never read back. The substitution is now available to any caller as the new `Phytomer::getPetioleAxisVectorOrGhost()`.
- Fixed `PlantArchitecture::writePlantStructureXML()` discarding the shape of a shoot built by `PlantArchitecture::addShootFromNodePositions()`. Only per-phytomer lengths and angles were written, and the reader rebuilt the path by integrating forward from the shoot's base rotation -- which is identically zero for a prescribed shoot, since its direction comes from the measured node positions rather than from a rotation. A reconstruction saved and reloaded therefore came back standing vertical with its internode lengths intact and its measured shape lost. The node positions and radii are now written and the shoot is rebuilt from them, reproducing the path exactly; files for shoots that were not built this way are unchanged.
- Fixed `Shoot::sampleVegetativeBudBreak()` and `Shoot::sampleVegetativeBudBreak_carb()` reading vegetative bud-break probability from the plant's stored shoot type rather than from the shoot itself. A shoot holds its own copy of its type's parameters, taken when it was created, so setting `ShootParameters::vegetative_bud_break_probability_min`, `_max` or `_decay_rate` on an individual shoot obtained from `PlantArchitecture::getPlantShoot()` had no effect: the shoot went on breaking buds at its type's rate, and nothing indicated the setting had been ignored. This contradicted the documented behavior that bud-break probability is taken from the shoot bearing the bud, and it mattered most for reconstructions from measured geometry, where per-shoot parameters are the point. Both methods now read the shoot's own parameters, matching `ShootParameters::growth_requires_dormancy`, which the same calculation already read from the shoot; neither method is `const` any longer. Every library species assigns these probabilities as constants that a shoot inherits unchanged, so no library plant breaks buds at a different rate than before; the sequence in which buds are sampled does change, however, so a plant built from a given seed may differ in detail from one built with the same seed previously.
- Fixed `PlantArchitecture::appendShoot()` crashing when the parent shoot had no phytomers. The guard for this case had an empty body, so rather than raising an error the call went on to read the parent's last phytomer from an empty list and segfaulted. A shoot is left in this state by `PlantArchitecture::pruneBranch()` called with a node index of 0, which removes all of its phytomers while keeping it in the plant's shoot list.
- Added `PlantArchitecture::getPlantLeafAreas()`, `PlantArchitecture::getPlantInternodeLengths()` and `PlantArchitecture::getPlantLeafInclinations()`, which report the leaf area, internode length and leaf inclination the model actually produced, measured from the built geometry and returned one entry per organ. `getCurrentShootParameters()` reports a shoot type -- the distributions a parameter is drawn from -- and there was previously no way to ask what the plant was delivered with; the existing introspection is per-plant aggregates such as `getPlantHeight()` and `getPlantLeafCount()`. The distinction matters for calibration because a `RandomParameter` caches its first draw and a shoot holds a copy of its type's parameters, so a plant can be built with no variation at all while its parameters describe a wide spread -- a difference that previously required exporting the geometry and computing statistics outside Helios.
- Fixed `PlantArchitecture::advanceTime()` and `PlantArchitecture::duplicatePlantInstance()` building new phytomers from the plant's stored shoot type rather than from the shoot they belong to. A shoot holds its own copy of its type's parameters, and `advanceTime()` already read the internode radius from that copy in the same call, so every other field -- petiole, leaf and inflorescence -- ignored anything set on an individual shoot: a shoot given a longer petiole through `PlantArchitecture::getPlantShoot()` grew new phytomers at its type's petiole length instead, with nothing to indicate the setting had been dropped. `advanceTime()` now reads the shoot's parameters, and `duplicatePlantInstance()` reads each phytomer's own, so a copy reproduces the plant it was made from even where that plant's parameters were changed part-way through its life.

- Fixed the maize library model's flag leaf running into the tassel. `Phytomer::createPetiole()` pins the last phytomer on a shoot to a near-zero 5 degree petiole pitch, and the terminal floral bud carrying the tassel is anchored to the same node tip with maize's peduncle pitch of 0, so the flag leaf left the culm on very nearly the peduncle's own axis and the blade passed through the tassel. `MaizePhytomerCreationFunction()` now adds 18 degrees back as a solid-body petiole rotation, lifting the blade clear of the peduncle while leaving it the most erect blade in the canopy -- roughly 34 degrees from vertical against about 51 for the lower canopy, which is the posture maize's erectophile upper canopy calls for. The correction stays below the 25 degrees sorghum uses for the same problem, since the sorghum flag leaf is the most horizontal leaf on the plant and maize's is the most erect.
- Corrected the maize library model's upper-canopy leaf sizes, which were far too large. Maize leaf area peaks at or just below the ear and falls away sharply over the last few ranks, but the taper in `MaizePhytomerCreationFunction()` left the top three leaves at full size and the flag leaf at 0.59 of the largest leaf's area, against the 0.19-0.26 that fitted vertical profiles give for commercial hybrids. The taper is now a least-squares fit to those profiles and reaches full size about six ranks below the tassel, which puts the flag leaf near a quarter of the largest leaf's area. Total plant leaf area falls by roughly 12%, entirely in the top six ranks; plants of other species are unaffected.
- Fixed the maize library model's tassel spending its whole life undersized because it grew on the ear's clock. Inflorescence expansion is driven by the plant-level fruit-maturity threshold, which `buildMaizePlant()` sets to the 58-day R1-to-R6 grain-fill period of the ear, but a maize tassel is fully elongated at VT and does not grow afterward. The tassel was therefore at roughly 40% of full size at silking and still expanding at physiological maturity -- ten days after tasseling its primary branches measured 5.9 cm against a field value near 20 cm. The new `InflorescenceParameters::inflorescence_maturity_period` lets an inflorescence expand on its own schedule; maize sets it to 6 days and every other species is unaffected, since a non-positive value defers to the plant-level threshold as before.
- Enlarged the maize library model's tassel to field dimensions. `flowers_per_peduncle`, which sets the number of primary tassel branches, went from 7 to 11 (modern commercial hybrids carry 10-12), and `fruit_prototype_scale` from 0.15 to 0.195, giving a branch length near the 20 cm modal value measured on scanned tassels rather than 15.4 cm. `flower_offset` went from 0.1 to 0.095 to spread the larger number of branches over the upper 90% of the peduncle.
- Widened the insertion angle of the bindweed library model's first-rank lateral shoots (`primary_bindweed`) from 50-80 degrees to 70-80 degrees, so they leave the base stem closer to perpendicular without lying flat on the ground. Second-rank shoots (`secondary_bindweed`) keep the previous 50-80 degree range.
- Reduced the gravitropic curvature of the bindweed library model's primary and secondary shoots from 40 to 30, so the sprawling shoots bend toward the ground less sharply.
- Fixed the bindweed library model building every leaf on its edge, with the blade normals pointing along the shoot instead of upward. The model's `leaf.roll` of 90 degrees had been cancelling a stem-inclination term that v1.3.72 removed from the leaf roll, so from that version on the same value rolled each blade a quarter turn about its midrib on the ground-hugging shoots. The roll is now 0 and bindweed leaves face the sky again.
- Fixed the "grapevine_VSP" library model building a 10 cm trunk, leaving the cordons resting on the ground instead of on a fruiting wire. The `trunk_height` build parameter defaulted to 0.1 m against an internode length of 0.1 m, so the trunk came out one node tall; it now defaults to 0.8 m, restoring the eight-node trunk the model had before `trunk_height` was introduced. Callers that pass their own `trunk_height` are unaffected.
- Fixed a lateral shoot growing out of a thick woody stem starting at the diameter of that stem rather than its own. `PlantArchitecture::advanceTime()` seeded a shoot from a breaking vegetative bud with the parent phytomer's initial radius, so on the grapevine VSP trunk (`internode.radius_initial` 0.05 m) a new shoot began as a 5 cm-radius cone that tapered to 3 mm over a single internode, and because the pipe model only ever increases a radius the bulge was permanent. The new shoot's own `internode.radius_initial` is now used, clamped to the parent internode radius so a branch is never born thicker than the stem carrying it. Species whose shoot types all share a similar initial radius are essentially unaffected.
- Fixed flowers and fruit being aimed at the mirror image of their peduncle's azimuth, so that `InflorescenceParameters::pitch` no longer held the angle it is defined to hold. The rotation that turns an inflorescence prototype into the plane of the peduncle carrying it was applied with the wrong sign, which merely mirrors the fruit while the peduncle lies in the xz-plane but tips it out of that plane once the peduncle has a y-component -- so the peduncle's own elevation leaked into an angle that is measured relative to the peduncle. A rice panicle showed it most clearly: grains stood at roughly 70-80 degrees to a horizontal stretch of rachis, nearly perpendicular to it, and relaxed toward the configured 20-25 degrees only where the rachis drooped steeply. Species that set a pitch of zero are repositioned but keep the correct angle; those with a non-zero pitch (rice, maize, olive, bean, soybean, cowpea, tomato) had the angle itself wrong and are visibly changed. This is the same defect fixed for leaf blades in v1.3.84.

## Radiation

- Added `CameraProperties::exposure_target`, the target median scene luminance for `"auto"` exposure. It was previously hardcoded to 0.18, the middle-grey convention, which assumes a scene of grey-card mean reflectance; a canopy imaged from above is darker, so reproducing a real camera's output required a different value and there was no way to ask for one. Defaults to 0.18, so existing behavior is unchanged. A non-positive target is now rejected rather than blackening or inverting the image.

## LiDAR

- Fixed `LiDARcloud::getHitDataColumn()` and `LiDARcloud::getHitScanIDColumn()` computing iterator offsets through `long`, which is 32 bits on Windows against 64 bits on Linux and macOS. A point cloud with more than roughly 2.1 billion entries produced an out-of-range fill on Windows only; the offsets now use `std::ptrdiff_t`.
- `LiDARcloud::isMultiReturnData()` is now public. It reports whether the cloud contains multi-return data (any hit with `target_count` greater than 1), which selects which branch `LiDARcloud::triangulateHitPoints()` takes: multi-return data is triangulated from first returns only with an adaptive separation filter, while single-return data treats every return independently, and the two can differ substantially in reconstructed surface area. Callers assembling a cloud themselves previously had no way to query this and could only infer it from the fields they supplied.
- Added a `LiDARcloud::calculateLeafArea()` overload taking one G(theta) per grid cell, in grid-cell order, instead of a single value applied to the whole grid. This supports inverting leaf area for a canopy whose leaf-angle distribution varies in space -- typically with height -- which previously could only be done by triangulating the cloud; like the single-value overload it does not require `LiDARcloud::triangulateHitPoints()`. The vector must have one entry per grid cell and every value must be in (0,1], both of which are checked.
- Fixed `LiDARcloud::calculateLeafArea()` returning wrong leaf area for a terrain-following voxel grid, one built through the `LiDARcloud::addGrid()` overload taking per-column z offsets. Such a grid is not a regular lattice, but it could still be accepted as one by the fast voxel-traversal path, which reconstructs each cell's bounds from the grid origin and the cell's index alone and so ignored the per-column offset entirely. Beams were then attributed to the wrong voxels, with the vertically displaced ones receiving none at all and reporting empty or NaN leaf-area density. Grids carrying a column offset now take the per-cell path, which reads each cell's stored bounds; axis-regular grids are unaffected and keep the fast path.

## Project Builder

- Fixed the Windows file-open and save-as dialogs failing with "No file selected." for any file whose path exceeded 260 characters -- a OneDrive-synced Documents folder is enough to reach that -- because `GetOpenFileName` fails outright when the selection does not fit the caller's buffer. The dialogs now use a 32768-character buffer.
- Fixed the Windows file dialogs mangling paths containing non-ASCII characters, by switching from the ANSI entry points, which transcode through the process's active code page, to the wide-character ones with UTF-8 conversion.
- Fixed the Windows file dialogs leaving the process working directory wherever the user last browsed, which broke every subsequent relative asset path. `OFN_NOCHANGEDIR` is now set and the working directory is restored whether the dialog is accepted or cancelled; previously it was restored only on acceptance.

## Visualizer

- Fixed deep shadows taking on a colour cast -- typically maroon or purple -- instead of going neutrally dark. The shadow visibility term subtracted 0.35 for each of four occluded shadow-map samples from a starting value of 1.0 and was never clamped, so a fully-occluded fragment reached -0.4 and then *subtracted* the diffuse and specular terms from the ambient one. Because that subtraction is per-channel against colours that differ per channel, the channels crossed zero at different points and the darkest pixels shifted hue. Shadow visibility is now clamped so that full occlusion removes direct light rather than adding negative light.
- The `Visualizer` can now create a headless OpenGL context through EGL on Linux, binding directly to the GPU with no display server of any kind. Headless mode previously opened a hidden 1x1 GLFW window, which still requires X11 or Wayland, so `Visualizer` construction failed outright on a batch compute node and every plug-in built on it -- including `SyntheticAnnotation` -- was unusable there. EGL is tried first in headless mode and the GLFW path is used when it is unavailable, so behavior on machines that already worked is unchanged. Requires EGL at build time; without it the plug-in builds and behaves exactly as before.
- Fixed the `Visualizer` rendering an empty frame for a camera looking straight down (or straight up). The view matrix was built against a fixed +z world up vector, which is parallel to the view direction in that case, so `glm::lookAt` normalized a zero vector and every element of the matrix became NaN -- nothing rasterized, with no error reported. A nadir camera over a canopy is the standard overhead view, and it produced a blank image. Affects `Visualizer::plotUpdate()`, `Visualizer::printWindow()`, `Visualizer::getViewMatrix()` and everything built on them, including `SyntheticAnnotation`.
- `Visualizer::plotInteractive()` now raises an error when the `Visualizer` was constructed in headless mode, instead of driving a window that either was never shown or does not exist.
- Fixed rendering becoming progressively slower the longer a `Visualizer` was used, to the point that a large scene stopped completing at all. Text is drawn one texture per character, and `Visualizer::registerTextureGlyph()` did not check whether an identical character was already registered, so each rebuild of the colorbar -- which happens on every `Visualizer::plotUpdate()` -- added a texture for every letter of every tick label. The GPU texture array is sized to the number of textures, with every layer as large as the biggest texture in the scene, so each frame destroyed the array, reallocated it larger and re-uploaded every layer. On a plant scene with high-resolution leaf textures this moved hundreds of megabytes per frame and grew without bound. Textures are now deduplicated by content, so repeated rendering of an unchanged scene registers nothing new.
- `Visualizer::printWindow()` no longer re-renders the scene when the frame already on the GPU is the one it would capture. Combined with the fix above, calling `Visualizer::plotUpdate()` immediately before `printWindow()` -- a common pattern -- is now merely redundant rather than dramatically slower than calling `printWindow()` alone.
- `Visualizer::plotUpdate()` no longer rebuilds the colorbar and watermark when nothing that determines their appearance has changed, and no longer re-uploads the whole scene to the GPU on any frame that changed a single primitive. Previously the unconditional overlay rebuild dirtied geometry on every frame, which forced a full re-upload of every vertex, color and flag buffer in addition to the per-primitive update of the primitives that actually changed, so an unchanged scene uploaded itself twice per frame.
- Fixed the `Visualizer` reading past the end of its list of primitives to update when primitives had been deleted from the `Context` since the last render, and taking time quadratic in scene size to process those deletions.
- Fixed geometry rendering from stale GPU buffers after the `Visualizer` compacted its internal storage, which occurs once more than 250,000 primitives have been deleted or when `Visualizer::clearContextGeometry()` is called. Compaction renumbers every primitive's position in the buffers but did not flag them for re-upload, so primitives that had not otherwise changed were drawn using another primitive's data.
- Fixed the ACES filmic tone curve brightening the image instead of tone-mapping it, making rendered scenes washed out and lighter than the albedo they were given: a mid-grey surface rendered lighter than mid-grey. The published Narkowicz coefficients fit a pre-exposed version of the ACES response, and applying them to raw linear radiance lifts every value below roughly 0.73 rather than compressing the highlights. The documented input scaling that matches the unmodified ACES response is now applied. **Rendered images are darker and closer to their intended tones than in the previous version**; images produced with `Visualizer::disableLinearPipeline()` or `Visualizer::enableExactColorMode()` are unaffected.
- Fixed the `Visualizer` leaving texture 0 bound to the `shadowMap` and `phongMaterialTable` shader samplers, which made them incomplete on every draw call. The shadow map is allocated only on the first shadowed render and the Phong material table only while building geometry from a `Context`, so any scene that used neither -- the common case of an unshadowed render, or of geometry added directly to the visualizer -- drew with two samplers pointing at no texture. Rendering was correct, because neither sampler is read on that path, but macOS OpenGL drivers reported the invalid state once per process as `UNSUPPORTED (log once): POSSIBLE ISSUE: unit N ... is unloadable and bound to sampler type (Float)`. Both samplers are now given valid, inert contents when the visualizer is initialized: a 1x1 depth texture holding the far plane, which can never darken a fragment, and an empty material table.

## Synthetic Annotation

- `SyntheticAnnotation::render()` now computes every object's bounding box in a single pass over the rendered ID image, rather than rescanning the whole image once per object. Annotation time no longer grows with the product of object count and resolution: a 2592x2048 frame containing 15,800 labeled leaves went from over four minutes to sixteen seconds.
- Added `SyntheticAnnotation::setCameraFieldOfView()`, which sets the vertical field of view of the rasterized camera. The projection was previously pinned at the `Visualizer`'s 45 degree default, so annotations could not be made geometrically comparable to a camera specified elsewhere, such as a `RadiationModel` camera given by its horizontal field of view.
- Added `SyntheticAnnotation::enableRGBRendering()` and `SyntheticAnnotation::disableRGBRendering()`. The shaded RGB preview rasterizes the whole scene a second time and dominates the cost of `render()` on a large scene; it can now be skipped when only annotations are wanted.
- `SyntheticAnnotation` now records its internal per-primitive label ID under `syntheticannotation_labelID` rather than `object_label`. `object_label` is set as a *string* naming the organ or material by `PlantArchitecture`, `ProjectBuilder` and `Context::loadOBJ`, so annotating any scene built by those aborted with "Primitive data 'object_label' already exists with type 'string'", and the labels a scene carried were deleted when `render()` returned.
- `SyntheticAnnotation::render()` now draws its RGB pass headless, as the label pass already did. It previously required a display even when writing to a file, and took the windowed pixel readback path, which guesses whether the front or back buffer holds the current frame.

# [1.3.84] 2026-08-02

## Core

- Fixed the core build putting only the vendored zlib source directory on the include path, so that `zlib.h` resolved its `zconf.h` from the system rather than from the copy CMake generates to match the vendored library. On machines with system zlib headers installed, `global.cpp` was compiled against vendored zlib 1.3.1 declarations using a different version's configuration header and then linked against the vendored library; on machines without them (minimal containers, typical Windows setups), the build failed outright with `zconf.h: No such file or directory`. The build directory holding the generated header is now listed first, matching what the libjpeg and libpng lines already did.
- Fixed the vendored `zlib.h` including a stale checked-in `zconf.h.included` snapshot on Windows instead of the configuration header CMake generates. Windows builds bypassed the generated header entirely and so were unaffected by the include-path correction above; the vendored header now includes `zconf.h` on every platform, as upstream zlib does.
- Fixed first-party code compiling against a checked-in copy of libpng's `pnglibconf.h` while libpng's own sources used the copy generated by the build. The two configuration headers happened to agree, so the effect was latent rather than observable, but any change to libpng's generated configuration would have silently produced a single link mixing two different configurations. The generated header's directory is now on the include path and the redundant checked-in copy has been removed.
- Compound objects can now report which of their member primitives meet at each mesh vertex, via the new `Context::doesObjectHaveSharedVertexTopology()`, `Context::getObjectSharedVertexCount()`, `Context::getObjectPrimitiveSharedVertexIndices()` and `Context::getPrimitiveSharedVertexIndices()`. Two primitives meeting at a corner report the same index there, which lets a consumer average a per-face quantity onto the vertices they have in common. `Tube`, `Sphere`, `Cone`, `Tile` and `AdaptiveTile` derive this from their own lattice and `Polymesh` reports its face table, while `Box` and `Disk` report none because their faces are flat. The new `helios::VertexWeldMode` argument selects whether coincident vertices are welded everywhere (`WELD_FULL`) or only within a cross-section (`WELD_CROSS_SECTION_ONLY`), which for a swept surface keeps variation along the axis from being averaged away.
- `Context::getPolymeshObjectVolume()` now separates a mesh carrying a face table into its connected pieces and sums the volume of those that are closed, rather than refusing to compute a volume whenever any part of the mesh is open. A solid modelled alongside open decoration -- a fruit with its sepals or stalk -- now reports the volume of the solid; an error is raised only when no piece of the mesh is closed. A piece whose edges are shared by more than two facets is treated as not closed, since the divergence theorem returns a meaningless number for a self-intersecting surface.
- `Context::getPolymeshObjectVolume()` now also checks closure for a mesh that carries no face table, by matching up facets according to which of their corners coincide, and raises an error naming the number of unmatched edges. Such a mesh previously had the divergence theorem applied to it unconditionally, so an open surface returned a number that was not only meaningless but not even fixed, changing whenever the object was moved.
- Added the `HELIOS_PUSH_IGNORE_DEPRECATED` and `HELIOS_POP_IGNORE_DEPRECATED` macros to `global.h`, which suppress deprecation warnings across a region of code. These let a structure holding a deprecated member still copy it in its own assignment and duplication code without warning, so the warning stays pointed at the calling code the deprecation is aimed at.
- Added `Context::setPolymeshObjectVertices()`, which moves every shared vertex of a polymesh in a single call and pushes the new positions out to the member primitives, so that a mesh can be deformed without tearing. Transforming member primitives one at a time leaves each shared vertex wherever the last facet processed put it, and re-inverts the object transformation matrix for every facet. Texture coordinates are untouched and so is each primitive's solid fraction, which depends on the (u,v) coordinates rather than the vertex positions, so deforming a textured mesh does not re-rasterize its alpha mask. Vertex normals are not recomputed and no longer describe the deformed surface; call `Context::computePolymeshObjectVertexNormals()` if exact normals are needed.

## Radiation

- Added `RadiationModel::enableCameraFluxSmoothing()`, `RadiationModel::disableCameraFluxSmoothing()`, `RadiationModel::isCameraFluxSmoothingEnabled()` and `RadiationModel::getCameraFluxSmoothingCreaseAngle()`, which reconstruct camera images by interpolating the outgoing flux across each facet instead of holding it constant. The flux is first averaged onto the vertices neighbouring facets share, weighted by facet area, so a coarsely tessellated curved surface -- a `Tube` trunk, a low-subdivision `Sphere`, an imported mesh -- no longer renders as flat panels with a step at every facet edge. Smoothing is off by default and changes what the camera reports: a pixel carries a blend of the primitive's flux with those of its neighbours rather than the `radiation_flux_*` value of the primitive behind it. The radiation solve, the `radiation_flux_*` values themselves, and the pixel-label and depth images are unchanged. It applies to `Tube`, `Sphere`, `Cone`, `Tile`, `AdaptiveTile` and `Polymesh` objects carrying a face table; `Box`, `Disk` and primitives with no parent object are left alone. The crease angle, in degrees, is the angle between adjacent facet normals above which a `Polymesh` edge is treated as a hard edge and flux is not averaged across it.

## Plant Architecture

- Fixed the peduncle of a terminal inflorescence being sized independently of the culm it attaches to, so that the two tubes met in a visible step. The peduncle radius came from `PeduncleParameters::radius` while the internode radius came from the pipe model, which sizes each internode from the leaf area above it -- and the terminal internode carries the inflorescence rather than leaves, so it was left far thinner than the structure it supports. Sorghum rendered a 16 mm peduncle on a 6 mm culm tip and maize an 8 mm peduncle on a 15 mm culm tip, the error running in opposite directions. The peduncle is now derived from the culm-tip radius, and re-derived as the culm thickens rather than being fixed at the moment the floral bud appears. Affects terminal inflorescences on herbaceous stems (sorghum, maize, wheat, rice); a lateral peduncle, or one on a woody stem, keeps its configured radius.
- Fixed leaf expansion being measured against the shoot type's `prototype_scale` rather than against each leaf's own maximum size. `current_leaf_scale_factor` records how far a leaf has grown toward its own full size, so a leaf whose target is smaller than the species maximum -- which a phytomer creation function sets to vary leaf size by rank -- could never reach a fraction of 1 and had the shortfall applied to its size a second time: a blade set to 62% of the maximum rendered at 62% of 62%. Species whose leaves are a uniform size along the shoot are unaffected, since for them the two divisors are equal; maize's upper leaves, which do taper, were undersized and are now slightly larger.
- Sorghum leaf size now peaks a few ranks below the flag leaf and declines toward it, instead of saturating at the maximum from the fourth node upward and leaving the flag leaf fractionally the largest blade on the plant. The rank of the largest leaf follows the relation of Demarco et al. (2026), placing it three to four ranks below the flag leaf, and the flag leaf is now the smallest blade at roughly 40% of the largest by area.
- The pipe model that sets internode girth now counts the area of a terminal inflorescence alongside the leaves it supports, via the new `Phytomer::getInflorescenceArea()` and `Shoot::sumDownstreamInflorescenceArea()`. A sorghum panicle is borne above every node on the culm but contributed nothing to the calculation, so the upper culm tapered toward the leaf area of the topmost phytomer alone and finished at 6 mm below a head of roughly 1670 cm2 -- a 3.5:1 base-to-tip taper against the roughly 1.4:1 measured in the field. The culm tip is now 11.6 mm and the taper 2.0:1. Under the carbohydrate model only the rendered radius changes; the shoot's structural carbon demand stays tied to leaf area.
- Sorghum now builds the elongated internode that separates the flag leaf from the last normal leaf below it. The internode scale ramp saturated well below the top of the plant, so this internode was the same length as the eleven beneath it and the flag leaf sat among the upper canopy instead of standing clear of it. Its length is set equal to the peduncle length, matching the flag-leaf-to-panicle-base distance, which lengthens a mature culm by roughly 0.22 m.
- Fixed leaf blades being aimed at the mirror image of their petiole's azimuth. The rotation that turns a leaf prototype to face the same way as the petiole it hangs from was applied with the wrong sign, so a petiole pointing at +45 degrees received a blade pointing at -45 degrees. On an upright stem every leaf was mirrored by the same amount and the arrangement stayed symmetric, so the error was not visible; on a leaning or curving stem the blades of alternate phytomers were folded back across the stem instead of extending away from it, which made a distichous grass such as maize or sorghum read as a wedge of leaves rather than a flat fan. Affects every species, most visibly grasses, whose petiole is a short stub and whose blade is therefore the only visible part of the leaf.
- Leaves generated by `GenericLeafPrototype()` now carry an indexed face set describing their own connectivity, built from the lattice the blade is generated on and from the connectivity `Context::loadOBJ()` retained for the petiolule. Consumers that reconstruct a field across a mesh -- camera flux smoothing in the radiation model, `Context::computePolymeshObjectVertexNormals()`, shared-vertex OBJ and PLY export -- previously saw a generated leaf as a bag of loose triangles.
- Fixed generated leaves losing their petiolule. Since v1.3.83 `Context::loadOBJ()` groups what it loads into a `Polymesh` object, so the petiolule primitives already had a parent when `Context::addPolymeshObject()` assembled the leaf and were silently dropped from it. Every leaf copied to a phytomer was built without its petiolule, and the prototype's own petiolule was left behind at the origin at prototype scale as stray geometry belonging to no plant.
- Fixed the `object_label` primitive data of a petiolule being overwritten with "leaf". The label arrives from the group name in the petiolule's OBJ file, and labelling the whole leaf object afterwards erased it, so the petiolule was given the blade's colour and, downstream, the blade's optical properties rather than the petiole's.
- The `CowpeaPod` asset is now watertight: the open stem end is capped and the coincident vertices at the pod tip are welded into one. The pod body previously enclosed no volume, so `Context::getPolymeshObjectVolume()` -- which the carbohydrate model calls for each fruit -- had no volume to report for it. The sepal remains open by design.
- Leaves can now droop under their own weight as they grow, via the new `LeafPrototype::flexibility` parameter. A blade is treated as a cantilever loaded by its own weight, so it points along the shoot's growing direction while it is small and bends over as it expands, which is the behaviour of maize, sorghum and wheat blades and of most leaves generally. The parameter is dimensionless and describes how far the leaf bends once fully grown; it defaults to zero, which gives the previous rigid leaf that keeps its prototype shape at every size, so species that do not set it are unchanged. Because droop follows from the leaf's size, there is no age or time term: a leaf prevented from growing to full size also stays comparatively straight.
- Deprecated `LeafPrototype::leaf_buckle_length` and `LeafPrototype::leaf_buckle_angle`, which bent a leaf by a fixed angle at a fixed station along its length to approximate the same self-weight droop now modelled directly. Existing code continues to compile and still produces a drooping leaf: when `LeafPrototype::flexibility` is left at zero and a buckle angle was set, the pair is converted to the flexibility that reproduces the same tip droop on the fully-grown leaf, so the mature leaf is shaped much as before but now reaches that shape gradually as it expands rather than being born with it. An explicitly-set `LeafPrototype::flexibility` always takes precedence, so code that has already migrated is unaffected. Setting either parameter now raises a compiler deprecation warning naming the replacement; both will be removed in a future version. The maize, sorghum and wheat models now set `LeafPrototype::flexibility` directly.
- Added the `LeafPrototype::longitudinal_curvature_exponent` parameter, which sets how the longitudinal curvature of a generated leaf blade is distributed along its length: the deflection at a fraction `x` along the blade is `longitudinal_curvature * x^longitudinal_curvature_exponent`, so a larger exponent keeps the inner blade straight and turns the leaf over near the tip while a smaller one spreads the bending evenly. It defaults to 4, the value the blade was previously hard-coded to, so existing species are unchanged; the maize, sorghum and wheat models now use 3. The exponent also now drives the derivative that orients the wave displacement along the leaf surface, which was previously fixed at the quartic and so described the wrong surface for any other exponent.
- The sorghum model has been recalibrated against side-view imagery of young potted plants. Leaf blades now emerge directly from the culm instead of being held roughly six stem radii away on a zero-radius petiole, which made them look detached; blades leave the culm more steeply, taking their orientation from the arc of the blade rather than from a shallow attachment; the base stem is built upright, since a tilted base made the two ranks of leaves converge rather than sit opposite one another; and the blades arc over along their length rather than staying straight and turning down only at the tip, so the proportion that arc past their own apex matches the imagery. Plants are visibly different from previous versions: more upright, with leaves attached at the stem and the lower leaves arching over.
- The maize, sorghum and wheat models no longer apply a basal `petiole_roll`. The roll term decays as `exp(-70x)` along the blade, so at the value these models used it acted only on the innermost few percent of the leaf, kinking it upward just as it left the stem. Grass leaves from these three models now leave the stem smoothly.
- Added `ShootParameters::getChildShootTypeLabels()` and `ShootParameters::getChildShootTypeProbabilities()`, which read back the child shoot types set by `ShootParameters::defineChildShootTypes()`. These values were previously held in protected members readable only from within the plug-in, so a caller that reconstructs a `ShootParameters` from its individual values, such as a scripting-language binding, could not inspect a shoot type's branching. `defineChildShootTypes()` remains the only way to set them, so its validation is unchanged. Note that child shoot types referring to a shoot type that was never defined are dropped from the stored parameters when a plant is built, without renormalizing the remaining probabilities, so the values read back are not necessarily those originally supplied.
- Added the `LeafPrototype::flexibility_taper` parameter, which sets how much more compliant the leaf blade is at its tip than at its base. A blade of uniform stiffness bends hardest at its clamped base and stays nearly straight over its outer half, whereas a real grass leaf stays straight near the base and curves hardest toward the tip, because the midrib carrying the load thins several-fold along the blade. The parameter is the ratio of tip compliance to base compliance and defaults to 1, the uniform blade the deflection previously assumed, so existing species are unchanged; the maize, sorghum and wheat models now use 150. A tapered blade bends much further for a given `LeafPrototype::flexibility`, so the two must be calibrated together.
- Added the `LeafPrototype::flexibility_aging` and `LeafPrototype::flexibility_aging_max` parameters, which let a blade go on bending after it has stopped growing. Droop previously followed from the leaf's size alone, so the oldest leaves on a plant were also its straightest; the blade's compliance now follows a sigmoid in leaf age, holding its emergence value for roughly twice `flexibility_aging` days, softening over a window of similar length, and levelling off at `flexibility_aging_max` times its starting value. `flexibility_aging` is in days and defaults to zero, which disables ageing entirely and reproduces the previous size-only droop, so existing species are unchanged; the maize, sorghum and wheat models now use 11 days with a ceiling of five to six times.
- The maize, sorghum and wheat leaf shapes have been recalibrated around the new compliance taper and ageing. `LeafPrototype::flexibility` falls to 1.5-2.3 for maize, 1.2-1.8 for sorghum and 0.8-1.2 for wheat, because the taper multiplies it many times over along the blade; the longitudinal curvature exponent is 3 for all three and the baked-in longitudinal curvature narrows to -0.07 through -0.04, so a blade is now built almost straight and acquires its arc by bending rather than emerging with it; and the surface wave amplitude drops from 0.1 to 0.06 for maize and sorghum and 0.04 for wheat. Plants of all three species are visibly different from v1.3.83: a blade stays straight where it leaves the culm and turns over toward its tip, and how far it arcs depends on its age, so the oldest leaves arch right over while those still in the whorl stay nearly straight.
- Fixed `PlantArchitecture::readPlantStructureXML()` not restoring the mature leaf size, so that saving and reloading a plant repeatedly inflated it without bound. The reader left `leaf_size_max` at the species prototype default -- around 1 m against a real leaf of around 0.1 m -- and `PlantArchitecture::writePlantStructureXML()` writes each leaf's scale as the product of that value and the current growth fraction, so the second file described leaves an order of magnitude too large. The error was invisible after one save/load cycle and compounded on each one after that: a cowpea reloaded twice reported roughly eighty times its true leaf area and three times its true height. Reported with a reproducer by Heesup Yun (@heesup, GitHub #101), who also contributed the original patch.
- Fixed `PlantArchitecture::readPlantStructureXML()` not restoring the scalar peduncle parameters -- length, radius, pitch, curvature and roll -- that it had just rebuilt each peduncle's geometry from. Only the peduncle vertices were restored, so `PlantArchitecture::writePlantStructureXML()` fell back to drawing fresh random values for them and every re-export of a saved plant gave its fruit and flowers a different set of stalks.
- Fixed fruit growing by the square of their growth fraction on each save/load cycle. `PlantArchitecture::readPlantStructureXML()` created fruit geometry at the mature size already multiplied by the saved growth fraction, which recorded that product as the fruit's mature size, so the next file's `<flower_base_scale>` was too small by the fraction and reloading it applied the fraction a second time.
- Fixed `PlantArchitecture::readPlantStructureXML()` discarding the internode curvature and yaw perturbations it parsed. The perturbations were used to rebuild the internode vertices but never stored on the phytomer, so `PlantArchitecture::writePlantStructureXML()` had none to write and a saved plant's branch tortuosity was lost on the first re-export, leaving straight internodes.
- Fixed `PlantArchitecture::readPlantStructureXML()` re-drawing the number of leaflets per petiole from the shoot type's random parameter when positioning leaflets, rather than using the count in the file. A trifoliate leaf could be positioned as though it were unifoliate and vice versa, so compound leaves on a reloaded plant were placed inconsistently with the leaves that had just been built for them.
- `PlantArchitecture::readPlantStructureXML()` now clears the floral buds a phytomer inherited from its shoot type when the file records none for it, and raises an error for a `<current_fruit_scale_factor>` outside the range zero to one instead of silently collapsing the fruit. A reloaded plant previously carried prototype buds that were never in the saved plant, and re-exported them.
- `PlantArchitecture::writePlantStructureXML()` no longer writes out shoots that have been pruned. A pruned shoot keeps its slot in the plant's shoot tree so that shoot IDs stay stable, but it has no phytomers and no geometry; writing it produced an empty `<shoot>` element that the reader rebuilt as a live shoot.
- Fixed `PlantArchitecture::writePlantStructureXML()` throwing while writing a petiole carrying exactly two leaflets. The index of the lateral leaflet was computed as one less than the tip index, which is zero for two leaflets, so the leaf size array was read at index -1.
- Fixed `PlantArchitecture::pruneGroundCollisions()` leaving a plant's geometry and its structure out of step. A shoot whose stem crossed the ground plane had its internode tube deleted from the `Context` but kept all of its phytomers in the shoot tree, so leaf area, carbohydrate transfer and `PlantArchitecture::writePlantStructureXML()` went on counting organs that no longer existed; the whole shoot and its descendants are now removed together.
- The peduncle roll written to XML by `PlantArchitecture::writePlantStructureXML()` is now the value that was actually used to orient the inflorescence, rather than a fresh draw from the roll parameter taken at the moment the file was written.
- Fixed the leaves of a plant restored by `PlantArchitecture::readPlantStructureXML()` being pointed in the wrong directions. The reader carried its own copy of the rotation chain that orients a leaf on its petiole, and the copy had drifted from the one the `Phytomer` constructor uses: the azimuth of the petiole was applied with the opposite sign, mirroring every blade; the roll of a unifoliate leaf used a different formula; the curvature-aware blade-up correction was missing entirely; and the leaflets of a species whose leaflets all attach at the petiole tip were arranged as though they were spaced along it. A reloaded cowpea's blades faced an average of 56 degrees away from the grown plant's, and a reloaded sorghum's up to 141 degrees. Both paths now share `Phytomer::orientLeaf()` and `Phytomer::compoundLeafRotation()`.
- Fixed `PlantArchitecture::readPlantStructureXML()` integrating petiole curvature over the segment length of the petiole at its current size rather than at its mature size, which is what the `Phytomer` constructor uses. Every petiole that had not finished expanding was rebuilt slightly straighter than it was grown, and the leaves hanging from it inherited the error.
- `PlantArchitecture::writePlantStructureXML()` now records which of a species' interchangeable leaf prototypes each blade was copied from, in a new `<leaf_prototype>` tag, and `PlantArchitecture::readPlantStructureXML()` uses it. The prototypes are different shapes, so drawing one at random on read - which is what happened before - rebuilt the plant from a different set of blades than the one saved. Files written without the tag still load and are assigned a prototype at random, since the information is not in them.
- `PlantArchitecture::writePlantStructureXML()` now records the age of each phytomer in a new `<phytomer_age>` tag, and `PlantArchitecture::readPlantStructureXML()` restores it and re-applies the self-weight deflection to every leaf it rebuilds. The compliance of a drooping blade follows its age, and neither the age nor the deflection survived a save and reload, so a restored grass came back with rigid, undrooped leaves however flexible its species is. Files written without the tag load with phytomers at age zero, as they did before.
- Fixed `Phytomer::scaleLeafPrototypeScale()` and `Phytomer::setLeafPrototypeScale()` moving the leaf growth fraction as well as the mature leaf size. A leaf's rendered size is `leaf_size_max` times `current_leaf_scale_factor`; these functions set the first of those, but also divided or multiplied the second by the same factor, so the geometry was scaled once while the product of the two was left unchanged or scaled twice. Everything reading that product was wrong by the scale factor: `PlantArchitecture::writePlantStructureXML()` wrote a leaf scale no geometry ever had, so reloading a saved plant came back with leaves the wrong size - individual young leaves by as much as a factor of four and whole-plant leaf area by five to twelve percent - and the self-weight leaf deflection bent each blade as though it were longer than it is. Affects every species whose phytomer creation function rescales the leaf prototype, which includes maize, sorghum, wheat, rice, tomato, cherry tomato, bean and strawberry; their leaves are slightly larger than in v1.3.83, by about two to nine percent of total leaf area, and the leaf prototype scale setters no longer alter petiole curvature.
- Fixed a very flexible leaf being drawn as a sharp hinge near its base followed by a dead-straight remainder. The self-weight deflection applied through `LeafPrototype::flexibility` clamped each station's tilt just short of straight down but let the underlying bend accumulator run on past it, so every station beyond the point where the clamp first bit was pinned at the same angle and no amount of stiffness taper could relieve it. The accumulator is now clamped along with the angle, and a blade this flexible curves smoothly along its whole length.
- Midrib folding of a leaf generated by `GenericLeafPrototype()` now tapers along the blade instead of being applied uniformly, so the leaf is channelled where the midrib is a prominent keel near the base and flattens out toward the tip; a uniform fold left the blade V-shaped right to its tip, which read as a stiff gutter rather than a leaf. The taper is normalised to average one over the blade, so `LeafPrototype::midrib_fold_fraction` still means the same average fold and existing species are not flattened -- only its distribution along the leaf changes.
- Maize leaves above the ear are now stiffer than those below it, so they hold the erect attitude their insertion angle gives them instead of arcing over to the horizontal. This is the erectophile canopy commercial maize has been bred toward, roughly 20-50 degrees from vertical above the ear against 60-80 below it. `MaizePhytomerCreationFunction()` scales leaf flexibility by node rank, fading the stiffening out below the ear so the lower leaves keep the arc they should have, and the maize petiole pitch narrows from -40..-20 to -30..-16 degrees.
- The rice, sorghum and wheat models now scale leaf size and internode length along the shoot independently, and their internodes lengthen with height rather than shortening. A single ramp served both before, which either stunted the lowest leaves -- already close to full length on a real plant while the internodes carrying them are the shortest on it -- or spread the base of the stem out too far, and it bunched the upper leaves together at the apex.
- The wheat model now produces a plant of realistic height and habit. `PlantArchitecture::buildWheatPlant()` passed a literal internode length that overrode the shoot type's `internode_length_max`, leaving the plant knee-high; the culm is now built from the shoot type's value over eight nodes rather than twenty, the leaves are larger (`prototype_scale` 0.22 to 0.36) with the flag leaf shorter than those below it, the peduncle is straight rather than curved at -100 degrees/m so the ear stands upright instead of drooping, and the flag leaf is tilted 28 degrees off the culm so it swings clear of the ear rather than passing through the spike.
- Fixed `PlantArchitecture::readPlantStructureXML()` rebuilding a species' interchangeable leaf prototypes as different shapes than the plant that was saved was built from. The prototypes carry random shape parameters -- cowpea's trifoliate blade draws its longitudinal curvature from a uniform distribution over -0.3 to -0.1 -- and both the reader and the `Phytomer` constructor build the set lazily, at the first phytomer that needs it, by which point the two have drawn different amounts of randomness from the `Context`. The `<leaf_prototype>` tag added in v1.3.84 therefore restored each blade to the right index of the wrong set of shapes: a reloaded cowpea's blades faced an average of 3 degrees away from the grown plant's, and individual leaves up to 12 degrees, from the moment of germination rather than accumulating with age. The set is now built from a private random stream keyed on `LeafPrototype::unique_prototype_identifier`, which does not depend on how much randomness has been drawn before it, and the mean discrepancy falls to 0.4 degrees. Leaf shapes differ from v1.3.84 for every species that defines more than one unique leaf prototype, because they are now drawn from a different stream.
- `AsparagusLeafPrototype()` now draws a cladode's curvature and roll from the leaf prototype's own random number generator rather than directly from the `Context`, so that it follows the private prototype stream above and a reloaded asparagus is rebuilt from the cladodes it was saved with. Asparagus cladode shapes differ from v1.3.84.
- Added `LeafPrototype::setRandomGenerator()` and `LeafPrototype::getRandomGenerator()`, which redirect every random shape parameter of a leaf prototype at a given generator and report the one in use, and `RandomParameter_float::setRandomGenerator()`, which does the same for a single parameter. A custom leaf prototype function should draw from `LeafPrototype::getRandomGenerator()` rather than from the `Context` if its blades are to survive a save and reload.

## LiDAR

- Fixed `LiDARcloud::gapfillMisses()` never returning for a scan acquired top-down (zenith angle decreasing over the course of a sweep). The edge-extrapolation step used the signed average change in zenith angle, whose sign only records the sweep direction, so on such a scan the extrapolation walked away from the angular bound it tests against and, once the step fell below the floating-point resolution of the accumulated angle, looped forever. The magnitude is now used, and a zero step is guarded in both the upward and downward extrapolation.
- Misses synthesized by the row/column gap-filling path now carry a `timestamp` reconstructed from their scan-grid cell. Multi-return returns are grouped into per-pulse beams by shared timestamp, and that grouping falls back to treating every return as its own beam if any point in the scan lacks the field, so gap-filling a multi-return cloud through this path previously collapsed the beam structure and made `LiDARcloud::calculateLeafArea()` compute transmission per return rather than per pulse, reporting an incorrect leaf area with no error raised.
- `LiDARcloud::gapfillMisses()` is substantially faster and uses far less memory when gap-filling a scan whose declared grid is much finer than its returns populate. Synthesized misses are now written directly into pre-sized columnar storage instead of being appended one at a time through a per-point `std::map`, grid occupancy is tracked in a bitset rather than a `std::set` of index pairs, and the fill loop runs in parallel over scan rows. On a 600 x 4000 raster filling 2.35 million misses this reduced the resident cost from 321 to about 168 bytes per synthesized miss and the call from 1.11 s to roughly 0.16 s. Filled points, their hit data, and the order they are added are unchanged.
- `LiDARcloud::calculateHitGridCell()` now rejects a hit lying outside the bounding box of every grid cell before testing the cells individually. Points far outside the voxel grid -- in particular the misses `gapfillMisses()` places at 20 km -- previously ran the full per-cell containment loop only to be assigned no cell. On a gap-filled cloud with a small grid this was measured about 19x faster, and the saving grows with the number of grid cells.
- The scan-grid row and column indices are no longer stored on each hit point. They were written by every hit-creation path and read by none, costing eight bytes on every point in the cloud plus a direction-to-row/column conversion per hit. The `row`/`column` hit data written by the ASCII importer and by `LiDARcloud::gapfillMisses()` is unaffected, as is the `LiDARcloud::addHitPoint()` overload that takes a row/column pair.
- Misses synthesized by the row/column gap-filling path are no longer stored as individual hit points. Because such a miss is fully determined by its scan-grid cell, the per-row angular model fitted during gap-filling and the scan origin, the whole population is now held as one bit per grid cell plus that model and reconstructed on demand. This is a persistent saving rather than a transient one -- it is the size of the cloud after `LiDARcloud::gapfillMisses()` returns -- and it scales with the declared grid rather than with the number of misses. On a 600 x 4000 raster filling 2.35 million misses the resident cost fell from 321 to about 14 bytes per miss and the call from 1.11 s to about 0.06 s. The misses remain visible through `LiDARcloud::getHitCount()` and every index-based accessor, and are collapsed into ordinary hit points automatically before any operation that renumbers the hit index space (adding or deleting a hit point, writing hit data or a grid cell), or on demand via the new `LiDARcloud::materializeMisses()`. `LiDARcloud::getVirtualMissCount()` and `LiDARcloud::hasVirtualMisses()` report how many are currently held this way. The timestamp-based gap-filling path is unchanged.
- Added `LiDARcloud::gapfillMissesCount()`, which gap-fills a scan (or every scan) and returns only the number of points added. The existing overloads return the position of every filled point, which for a fine scan grid is a large allocation a caller that only needs the count does not want.
- Added `LiDARcloud::reserveHitPoints()`, and the ASCII scan loader now counts a file's data lines and reserves before reading it. Growing the hit-point array and its scalar-data columns by repeated insertion reallocates each of them geometrically, and both the old and new buffers are live during every reallocation; for a cloud of tens of millions of returns that transient is gigabytes on top of the steady-state cost. On Windows it is charged against the system commit limit at allocation time, so a scan that fits comfortably once loaded could still fail while loading. Measured on 1.2 million returns, reserving cut allocated memory from 190 MB to 72 MB.
- Hit points now store their beam direction as three floats rather than a `helios::SphericalCoord`. That type carries its elevation and zenith as const-reference members aliasing its own private fields, so it occupies 40 bytes to hold four floats, 16 of which are pointers into the object itself. The stored value and everything derived from it are unchanged; `HitPoint` shrinks from 80 to 44 bytes, which for a 45-million-return scan is about 1.6 GB.
- A point cloud that would grow past a configurable limit now fails with a message naming the projected point count, the limit, and both in megabytes, rather than throwing from inside the allocator where neither the scan responsible nor the memory it needed is visible. The limit defaults to 100 million stored points (`LiDARcloud::DEFAULT_MAX_HIT_POINTS`) and is changed with `LiDARcloud::setMaxHitPoints()`; it exists to catch a mis-specified scan grid, not to constrain a machine that has the memory. Gap-filled misses held in virtualized form are exempt, since they cost about a bit per grid cell rather than a point each, but materializing them is checked. Added `LiDARcloud::estimateHitPointMemory()`, which reports the resident cost of a given number of points for the cloud's current set of scalar-data labels.
- The leaf-area inversion no longer keeps every beam path length through every voxel. It previously collected one value per beam-voxel intersection, which grows without bound with scan size -- about 0.5 GB for a 45-million-return scan. Because the inversion solves a mean of exponentials over those path lengths, which depends only on their distribution, a voxel's samples are now collapsed into a fixed-size histogram once it accumulates more than a thousand of them; a voxel crossed by a hundred thousand beams costs the same as one crossed by a few thousand. Measured against exact accumulation on a multi-return scan at four grid resolutions, recovered leaf-area density differs by at most 2e-6 relative, roughly four orders of magnitude inside the solver's own convergence tolerance, and G(theta) is unchanged. `LiDARcloud::setExactPathLengths()` restores exact accumulation.
- Grouping returns into per-pulse beams no longer sorts a scan that is already in acquisition order. Every return of a pulse carries that pulse's time, so a cloud straight from a scanner or a LAS/LAZ file already has its pulses contiguous and grouping is a single pass over it; the sort is still used for a cloud whose order has been disturbed, and is now stable so both paths order returns identically within a beam. Note that a gap-filled cloud is not in acquisition order, because `LiDARcloud::gapfillMisses()` appends synthesized misses grouped by sweep column.
- `LiDARcloud::calculateLeafArea()` now raises an error when more returns share a timestamp than the pulse's `target_count` says it produced, instead of treating them as one beam. Returns are grouped into beams by shared timestamp, so timestamps that were rounded or truncated on export -- or synthesized per sweep rather than per pulse -- merge unrelated pulses into a single beam whose transmittance, and therefore the leaf area derived from it, is meaningless. The message names the timestamp, the group size, and the declared return count.
- `LiDARcloud::gapfillMisses()` now reconstructs the directions of missing scan-grid cells from a scan-wide angular model rather than a per-row one. It previously fitted a median zenith and a Theil-Sen azimuth line for each row -- some 7,500 coefficients for a 2,500-row scan -- and interpolated the parameters of any row too sparse to fit from its neighbours. Measured against the scanner's own row/column indices on four scans from two instruments (RIEGL VZ-600i at 7200x2501 and VZ-2000i at 4500x2512, 36 million returns in total), the four-coefficient model reconstructs beam directions to 0.014-0.020 degrees mean error against 0.029-0.090 for the per-row fit, and its worst case is 0.07 degrees against 1.80. The per-row fit's tail came from rows with too few returns of their own -- 12% of rows on one scan -- which a model fitted across the whole grid does not have. Added `LiDARcloud::getScanGridDirection()`, which returns the reconstructed direction of a scan-grid cell.
- `LiDARcloud::gapfillMisses()` now raises an error when a scan's returns do not form a consistent angular raster about the stated scan origin, instead of silently reconstructing miss directions from a wrong one. Beam directions are computed as position minus origin, so an origin that is off by d displaces a return at range R by about d/R radians -- an error that grows for near returns and that no angular model can absorb. The check is the residual of the scan-grid fit and costs nothing extra; on a real scan it was 0.0002 rad with the correct origin against 0.10 rad with the origin one metre out.
- The `gapfillMisses_code` value 4 ("extrapolated row") is retired. Every gap-filled cell is now reconstructed from the same scan-wide model, so a row with no returns of its own is no longer a distinct case; those points are reported as 1 (gapfilled) like any other.
- Fixed `LiDARcloud::coordinateShift()` and `LiDARcloud::coordinateRotation()` leaving gap-filled miss points behind. A miss synthesized by `LiDARcloud::gapfillMisses()` has its position reconstructed from the scan origin recorded when it was created, and that record was not transformed along with the scan and its stored points, so the misses stayed where they were while the rest of the cloud moved. Registering scans into a common frame after gap-filling therefore placed every synthesized miss incorrectly, and because misses are what the leaf-area inversion counts as transmitted beams, the resulting leaf area was wrong with no error raised.
- Reading a whole gap-filled point cloud through the per-hit accessors is much faster, and `LiDARcloud::calculateLeafArea()` no longer does it the slow way. A gap-filled miss is stored implicitly, and recovering one by index requires locating it within its scan row, so a loop calling `LiDARcloud::getHitXYZ()` over every point paid that cost tens of millions of times. Added `LiDARcloud::getHitXYZColumn()` and `LiDARcloud::getHitScanIDColumn()`, which read the whole cloud in one pass, and the leaf-area inversion now uses them: measured over 576,000 gap-filled misses, its gather step went from 0.32 s to 0.008 s.

## Synthetic Annotation

- `SyntheticAnnotation::addSkyDome()` now accepts an empty filename, which removes the sky dome and leaves the flat colour set by `SyntheticAnnotation::setBackgroundColor()` showing. The sky dome is drawn over the background colour, so a caller that set a colour in order to match a photographed backdrop previously never saw it.

## Parameter Optimization

- Removed two include directories for the bundled NLopt that pointed at a path which is never created: `nlopt.hpp` is generated into the root of NLopt's build directory, not into `src/api` beneath it. The header was already being found through the `nlopt` target's own interface, so builds were unaffected, but the stale paths would have masked the real lookup had the plugin ever been switched to link NLopt by file path.

# [1.3.83] 2026-08-27

## Core

- `Polymesh` compound objects now store an indexed face set (deduplicated vertices, faces, optional per-vertex normals and texture coordinates) with a bidirectional mapping between member primitive UUIDs and faces. New accessors `getPolymeshObjectVertices()`, `getPolymeshObjectFaces()`, `getPolymeshObjectVertexNormals()`, `getPolymeshObjectVertexUV()`, `getPolymeshObjectVertexCount()`, `getPolymeshObjectFaceCount()`, `getPolymeshObjectFaceIndexForPrimitive()` and `getPolymeshObjectPrimitiveUUIDForFace()` expose it, and `setPolymeshObjectTopology()` attaches a face set to a mesh built programmatically.
- `Context::loadOBJ()` now reads `vn` vertex normal records, which were previously parsed as unrecognized lines and silently discarded. Normals are attached to the mesh and reported as `NORMAL_SOURCE_AUTHORED` by `getPolymeshObjectVertexNormalSource()`; Helios never synthesizes normals implicitly, and `computePolymeshObjectVertexNormals()` must be called explicitly to generate them.
- `Context::loadOBJ()` face parsing now handles all four OBJ vertex reference forms (`v`, `v/vt`, `v//vn`, `v/vt/vn`) and negative (relative) indices. Previously a negative index was silently dropped from the face, producing a malformed shorter face, and a third index field could not be read at all.
- `Context::loadPLY()` now reads `nx`, `ny` and `nz` vertex properties as per-vertex normals, which were previously discarded, and applies the same up-axis permutation used for vertex coordinates.
- `Context::loadOBJ()` and `Context::loadPLY()` now group the triangles they create into a `Polymesh` object that retains the connectivity of the source file. The returned UUID vector is unchanged; the object ID is obtained with `getPrimitiveParentObjectID()`.
- `Context::writeOBJ()` now writes geometry belonging to a `Polymesh` against the mesh's shared vertices, emitting each vertex once and referencing it by index from every face that uses it, rather than three independent vertices per triangle. With `write_normals=true` it likewise writes one true per-vertex normal per shared vertex instead of one flattened face normal per primitive, so a smooth mesh survives a load-write-load round trip instead of degrading to a faceted one. Output for geometry that is not part of a `Polymesh` with retained connectivity is unchanged.
- Deleting a primitive belonging to a `Polymesh` now repairs the mesh topology: the corresponding face is removed, vertices left unreferenced are dropped, and remaining faces are reindexed. Note that repairing a hole makes area-weighted vertex normals adjacent to the new boundary subtly incorrect.
- `Context::getPolymeshObjectVolume()` now verifies that a mesh carrying a face table is closed before applying the divergence theorem, and raises an error identifying the number of boundary edges instead of returning a meaningless number for an open surface. Meshes without a face table retain the previous behavior.
- Added `Context::computePolymeshObjectVertexNormals()`, which computes per-vertex normals by area-weighted averaging and splits vertices across edges exceeding a given crease angle so that hard edges stay hard.
- Added the topological queries `isPolymeshObjectClosed()`, `getPolymeshObjectBoundaryEdges()`, `getPolymeshObjectConnectedComponents()` and `getPolymeshObjectSurfaceArea()`.
- `Context::copyObject()` now carries `Polymesh` mesh topology to the copy, remapping the face table onto the copied primitives.
- `Polymesh` objects are now deformable: their individual member primitives can be translated, rotated and scaled, which other compound object types still refuse because doing so would violate the shape that defines them (a tile would no longer be planar, a tube no longer coherent). New virtual `CompoundObject::isDeformable()` reports which types allow this. Transforming a member primitive of a mesh that carries an indexed face set also updates the mesh vertices that facet references, so the stored topology continues to describe the geometry; neighbouring primitives sharing those vertices are not rewritten, so transform them too if the rendered geometry must follow. Vertex normals computed before the deformation are left unchanged and `computePolymeshObjectVertexNormals()` should be called again if exact normals are needed.
- `Context::writePLY()` now writes geometry belonging to a `Polymesh` against the mesh's shared vertices instead of three independent vertices per triangle, and emits `nx`, `ny` and `nz` vertex properties when every vertex in the file carries a normal. Previously a closed solid written to PLY reloaded as a triangle soup whose every edge was a boundary edge, so its volume could not be computed. Output for geometry that is not part of a `Polymesh` with retained connectivity is unchanged.
- `Context::deletePrimitive()` given a vector of UUIDs now detaches the primitives from their parent objects as a single batch rather than one at a time. Deleting all 500,000 primitives of a large mesh takes roughly half as long as before, and an object that maintains per-primitive bookkeeping now repairs it once for the batch instead of once per primitive.
- `Context::addPolymeshObject()` now returns the existing object when every supplied UUID already belongs to the same polymesh, rather than warning and attempting to build an object from an empty primitive list. It now also raises an error when all supplied primitives belong to other objects, a case that previously read past the end of an empty vector.
- `Context::appendTubeSegment()` now inserts the new segment's triangles into the tube's existing radial ordering rather than adding them to the end of the object's primitive list. The tube's geometry is rebuilt by assigning vertices to primitives by position, so appending previously left each primitive holding another primitive's share of the surface: the shape remained correct, but per-primitive properties did not follow it, and a tube whose nodes had different colors came out with those colors on the wrong segments.
- `Context::getConeObjectNodeRadii()` and `Context::getConeObjectNodeRadius()` now apply the object's transformation, so they describe the cone as it is currently transformed rather than as it was constructed. Scaling a cone with `Context::scaleObject()` previously left them reporting the original radii, which also made `Context::getConeObjectVolume()` combine un-scaled radii with a scaled length. `Context::scaleConeObjectGirth()` is unaffected.
- `Context::writeXML()` now records the nodes and radii of `Tube` and `Cone` objects in the object's local coordinate frame, matching how `Context::loadXML()` consumes them. They were previously written with the object transformation already applied, and since loading rebuilds the object from those values and then applies the transformation matrix recorded alongside them, a transformed tube or cone came back with the transformation applied twice: a uniformly doubled tube reloaded at four times its original size. Objects that were never transformed are unaffected, as are the other object types, which record their shape entirely in the transformation matrix.
- `Sphere`, `Tube` and `Cone` objects can now report the true surface normal of the curved shape they approximate at each vertex of their member primitives, via the new `Context::getObjectPrimitiveVertexNormals()` and `Context::doesObjectHaveAnalyticVertexNormals()`. Normals are evaluated from each shape's own definition rather than stored, so they account for taper and remain correct after the object is transformed or its nodes and radii are changed. Object types built from flat faces, such as a tile or box, report that they have no analytic normals.
- Fixed `Context::loadXML()` corrupting compound object ownership when object IDs recorded in the file collide with object IDs already assigned earlier in the same load. The `<sphere>`, `<tube>`, `<box>`, `<disk>` and `<cone>` blocks reassigned the file's object ID before using it to look up which primitives belong to that object, so an object could claim a different object's primitives and the rightful owner was left empty and destroyed. Reloading a scene written by `Context::writeXML()` reported "primitives were not added to polymesh object because they already belong to another object" warnings and produced a Context missing objects; an 11-plant maize canopy of 561 objects reloaded as 396.
- `Context::loadXML()` now fails fast when two object blocks in a file claim the same object ID, naming the duplicated ID. Both blocks were previously handed the same primitives, and reparenting them to the second object left the first empty and destroyed it, so the file loaded without complaint but produced a Context short one object. This is reachable by concatenating the bodies of two `Context::writeXML()` outputs to merge two scenes, since each numbers its objects from 1.
- Fixed object member primitive data being restored onto the wrong sub-primitives by `Context::loadXML()`. `Context::writeXML()` records each value's position within the object in the `<data>` element's `label` attribute and omits sub-primitives that do not carry the label, but the reader ignored that index and consumed the values in order, so data set on only some sub-primitives was shifted onto the first N of them -- overwriting values the per-primitive blocks had already restored correctly. `Context::writeXML()` also wrote an object's data from its full member list even when only some of those primitives were being written, which shifted every later index and recorded values for primitives absent from the file; it now writes only the members present. An object with a hidden sub-primitive, or written through the UUID-subset overload of `Context::writeXML()`, previously reloaded with shifted data and an `osubpdata_length_mismatch` warning.
- `Context::writeXML()` and `Context::loadXML()` now round-trip `Polymesh` mesh topology and the object's transformation matrix. The `<polymesh>` block previously carried neither, so a mesh that had retained its connectivity came back as a triangle soup: `getPolymeshObjectFaceCount()` returned 0, `getPolymeshObjectFaceIndexForPrimitive()` threw, a closed solid was no longer closed so its volume could not be computed, and `Context::writePLY()`/`Context::writeOBJ()` fell back to independent per-triangle vertices. Vertices, faces, per-vertex normals and their provenance, and texture coordinates are all preserved. Topology is written only when the file contains every primitive the face set refers to, so a partial write reloads as an unconnected mesh rather than one referring to absent primitives.
- Fixed `helios::parse_uint()` being unable to parse the upper half of the `uint` range. It converted through `std::stoi`, which cannot represent a value above `INT_MAX` and threw `std::out_of_range`; because only `std::invalid_argument` was caught, that escaped to the caller as a raw STL exception rather than a failed parse. A `uint` primitive, object or global data value above 2147483647 written by `Context::writeXML()` therefore could not be read back by `Context::loadXML()`, which terminated with `stoi: out of range` naming no file, block or label. `helios::parse_int()`, `helios::parse_float()` and `helios::parse_double()` shared the uncaught-`std::out_of_range` half of the bug and now report an out-of-range value as a failed parse.
- `Context::loadXML()` now fails fast when a primitive names an object ID that no object block in the file declares, naming the ID. Such primitives were added to the Context but omitted from the vector of UUIDs the function returns, and were left with no parent object, so a truncated or hand-edited file produced geometry that rendered and ray-traced but that the caller had no handle on.
- Fixed `Context::loadXML()` recoloring geometry loaded from an earlier file when reading the legacy v2 material format. A v2 `<material id="N">` was mapped onto the Context-global label `__auto_material_N`, but the numeric ID is scoped to the file and every v2 file numbers its materials from 1, so loading a second one found the label already taken and mutated the existing material in place. Colliding legacy IDs are now given a distinct material, as `Context::loadOBJ()` already does for colliding `.mtl` names.
- Fixed `Context::renamePrimitiveData()` and `Context::duplicatePrimitiveData()` leaving the new label unregistered in the Context-wide primitive data type registry. The data was set on the primitive, but the label-only `Context::getPrimitiveDataType()` reported that it did not exist, which broke every caller that resolves a type by label -- `Context::writeXML()` among them, so writing a Context in which an object member's data had been renamed failed with "Primitive data ... does not exist".
- Fixed `Context::copyPrimitive()` giving the copy the source primitive's parent object ID without adding it to that object. The copy claimed a membership the object did not list, so the object neither wrote nor deleted it: deleting the object left the copy behind naming an object that no longer existed, and `Context::writeXML()` then terminated with an uncaught `std::out_of_range`. A copy is now a standalone primitive with no parent object; `Context::copyObject()` is unaffected, as it assigns the parent of each copy itself.
- `Context::writeXML()` now raises a descriptive error when a primitive being written names a parent object that does not exist in the Context, instead of terminating with an uncaught `std::out_of_range` from an unchecked map lookup.

## Radiation

- `RadiationModel::writeImageSegmentationMasks()` now fails fast when the camera's pixel-to-primitive map refers to primitives that no longer exist, instead of writing annotations against it. The map holds Context UUIDs and is published as global data, which `Context::writeXML()` stores verbatim while `Context::loadXML()` assigns every primitive a fresh UUID, so a map arriving with a reloaded scene describes different primitives than the ones rendered and silently mislabeled the output. Re-run the radiation model for the camera after reloading a scene.
- Fixed the Vulkan compute backend delivering zero flux from every radiation source after the first. The shaders declared the source position and source rotation arrays as `vec3 positions[]` / `vec3 rotations[]`, which std430 gives a 16-byte stride, while the host uploads tightly-packed 12-byte `helios::vec3`; element 0 read correctly and every later element read the wrong 12 bytes, with the last reading past the end of the allocation. A scene with two collimated sources absorbed exactly the flux of the first, and the second contributed nothing. Affects any Vulkan-backend scene with more than one source.
- Fixed the Vulkan compute backend sampling the diffuse sky around the wrong peak direction for every radiation band after the first, caused by the same std430 stride mismatch on the per-band `diffuse_peak_dir` array. With a directional sky model (`setDiffuseRadiationExtinctionCoeff()`) and three bands, the absorbed flux in bands 1 and 2 was in error by 21% and 27% respectively. Isotropic-sky runs are unaffected, since the peak direction is not read.
- Non-finite results are no longer returned silently. `VulkanComputeBackend` now checks the radiation, scatter and camera pixel buffers as they are read back and raises `helios_runtime_error` naming the backend, the buffer, the offending primitive and band, and which launch produced it. The previous check tested `radiation_in[0] < 0.0f`, which cannot detect NaN, so a failed trace propagated through the scattering iterations into every camera pixel and surfaced only as a uniformly black image.
- `RadiationCamera::applyCameraExposure()` now rejects non-finite pixel data with an explicit error instead of scaling the whole image by a non-finite gain. Auto-exposure divides its target by `std::max(<statistic>, 1e-6f)`, and `std::max(NaN, 1e-6f)` returns NaN, so one bad pixel turned the entire frame of every band black; sorting a range containing NaN was also undefined behavior.
- Fixed the Vulkan compute backend dropping geometry from the acceleration structure when a BVH leaf held more than 255 primitives. `CWBVH_Node::child_prim_count` was 8 bits, and `recursiveBuild()` creates a leaf of unbounded size whenever it reaches `MAX_DEPTH`, which dense overlapping geometry does: a 300-primitive leaf was traversed as 44 primitives and a 256-primitive leaf as none at all. The count is now 16 bits, occupying the bytes of the former `child_prim_type` array, which nothing read.
- Fixed the Vulkan traversal shader silently discarding BVH nodes when its fixed traversal stack was exhausted, which made geometry invisible to the trace and read as a light leak. The stack is now sized for the deepest tree the builder can emit, and `BVHBuilder::convertToCWBVH()` verifies that bound on the host and raises an error rather than leaving the shader to drop nodes.
- The Vulkan compute backend now raises an error when the scene contains voxel primitives instead of tracing as though they were not there. Its software BVH intersects only patches, tiles and triangles, so voxels occupied acceleration-structure leaves that no ray could hit and neither intercepted nor absorbed radiation. Voxel ray tracing remains available on the OptiX backends.
- Degenerate primitives no longer produce non-finite intersection results on the Vulkan backend. The ray-patch and periodic-boundary face tests normalized the surface normal before testing for degeneracy, so a zero-area primitive produced a NaN normal that then slipped past the parallel-ray guard (`abs(NaN) < eps` is false); the ray-triangle test normalized an unguarded cross product. Guards were also added for the source-distance divisions in the direct shader, the Blinn-Phong half-vector in the camera shader, the circumsolar-width division in the Prague sky model, and `atan(0,0)`, which GLSL leaves undefined and which arises for every perfectly horizontal primitive.
- Fixed textured triangles with no texture coordinates sampling a single texel of their transparency mask on the Vulkan backend, which made the whole triangle either fully solid or fully invisible depending on that one texel. Such triangles now use the default triangle UV mapping, matching how the patch path already treats missing UVs. The ray-origin and ray-hit mask lookups also now share one implementation; they previously rounded differently and disagreed by one texel on each axis.
- The Vulkan compute backend now validates transparency mask and UV data on upload (mask dimensions, mask indices in range, sufficient UV data) and initializes its placeholder texture buffers, which were left holding uninitialized device memory. It also raises an error when a device memory mapping fails or when the device does not support the compute-stage subgroup operations the ray-generation shaders require, rather than continuing with a null pointer, stale results, or unsupported shader capabilities.
- Fixed the Vulkan compute backend building camera images from band-weighted scattered radiance instead of camera-weighted radiance. A camera integrates a surface's scattered radiance against its own spectral response, which is a different integral over wavelength than the band weighting that drives the scattering iterations, so the backend maintains a parallel `rho_cam`/`tau_cam` material set and a parallel pair of camera scatter buffers. The Vulkan backend uploaded neither and aliased `scatter_buff_top_cam` onto `scatter_buff_top`, which is exact only when every camera spectral response is uniform. On a scene combining a spectral surface reflectivity, spectral sources and per-band camera responses, the rendered image was in error by 60-75% per band and the foliage colour ratios by 18-24%; with fewer than all three of those present the aliasing is exact, which is why it went unnoticed. The direct and diffuse shaders now accumulate camera-weighted scatter alongside the band-weighted scatter, against `rho_cam`/`tau_cam` uploaded as material-set bindings 14 and 15.
- Fixed the Vulkan compute backend applying the first radiation source's reflectivity and transmissivity to every source. Radiative properties are per source -- a surface's reflectivity is integrated against each source's own spectrum -- but the direct-ray shader indexed the material buffers as `[primitive][band]`, omitting the leading source dimension that the host writes and that the OptiX backends read. Two sources whose spectra gave reflectivities of 0.12 and 0.20 on the same surface deposited identical flux; the correct ratio is `(1 - rho_1)/(1 - rho_0)`. Only the direct pass is affected: the diffuse and scattering passes carry no source of their own and correctly read source 0.

## Project Builder

- Fixed `ProjectBuilder::ground_objID` being read before it was ever assigned. `BuildGeometry()` is a free function and had no way to report the ground object it created back to the `ProjectBuilder`, so `updateGround()` tested an indeterminate value with `doesObjectExist()` and passed it to `deleteObject()`, which could delete an unrelated object that happened to share the value. The ground object ID is now handed back through global data, as its primitives already were.

## Visualizer

- Rendering now uses a physically-based linear-light pipeline by default: albedo is decoded from sRGB to linear light before shading, and the shaded radiance is tone-mapped through an ACES filmic curve and re-encoded to sRGB. Previously all lighting arithmetic was performed directly on non-linear sRGB values, producing mid-tones that were too dark and abrupt shadow terminators, while bright surfaces clipped flat against the 8-bit framebuffer instead of rolling off. **Rendered images therefore differ from previous versions.** The previous behavior is available with the new `Visualizer::disableLinearPipeline()`, and `Visualizer::enableLinearPipeline()` restores the default. The pipeline is automatically disabled by `Visualizer::enableExactColorMode()`, whose framebuffer carries data rather than an image, and restored by `Visualizer::disableExactColorMode()`.
- Added `Visualizer::setExposure()` and `Visualizer::getExposure()`, controlling the linear exposure multiplier applied before tone mapping. A non-positive exposure now raises an error rather than producing a black or sign-flipped image.
- The shading model for Context primitives now includes a Blinn-Phong specular highlight, which was previously absent entirely despite the model being described as Phong. Its strength and tightness are controlled with the new `Visualizer::setPhongMaterial()` and the `Visualizer::PhongMaterial` struct, which also expose the ambient and diffuse reflectance weights. Surfaces without a highlight can be recovered by setting `specular` to zero.
- Ambient light is now modeled hemispherically, blending a sky color from above with a ground-bounce color from below according to surface orientation, rather than applying a single constant ambient term to every surface regardless of which way it faces. The two colors are set with the new `Visualizer::setAmbientColors()`. Surfaces facing away from the light source are shaded slightly differently than before as a result.
- A single-sided primitive viewed from the side its normal points away from now picks up ambient light from the side being viewed, rather than rendering black. Direct illumination is unaffected by camera position: the diffuse and specular terms and the shadow-map lookup all use the true surface normal, so a leaf turned away from the sun receives no direct light no matter where it is viewed from, while the same leaf viewed from its lit side is fully illuminated.
- Surfaces are now shaded with smooth, interpolated per-vertex normals rather than a single flat normal per face, removing the faceted appearance of tessellated curved geometry such as stems, trunks and fruit. `Visualizer::disableSmoothShading()` selects flat shading and `Visualizer::enableSmoothShading()` restores the default. Only geometry that supplies distinct vertex normals is affected: primitives added without them carry the face normal replicated across their vertices and are unchanged, so patches, triangles and voxels added directly to the Context render exactly as before.
- Vertex normals retained by a `Polymesh` object are now used by the Visualizer, so a mesh loaded from an OBJ or PLY file that supplies them is rendered smooth rather than faceted.
- `Sphere`, `Tube` and `Cone` objects are now rendered smooth rather than faceted, using the analytic surface normal of the shape each one approximates. Stems, branches, trunks and fruit built from these object types previously read as a series of flat panels regardless of how finely they were tessellated. Objects whose faces are genuinely flat, such as a tile or box, are unaffected and render exactly as before.
- Headless rendering is now anti-aliased. Geometry is rendered into a multisampled framebuffer and resolved before readback, using the sample count given to the `Visualizer` constructor; previously the offscreen framebuffer used in headless mode was single-sampled, so every saved image had hard, aliased edges while the equivalent windowed render did not. The requested sample count is clamped to the driver maximum, and `Visualizer::isHeadlessMultisamplingActive()` reports whether multisampled attachments were obtained. Note that macOS drives OpenGL through a translation layer that accepts the attachments but does not rasterize into them, so headless anti-aliasing has no effect there.
- `GL_MULTISAMPLE` is now enabled when a positive anti-aliasing sample count is requested. It was only ever disabled, never enabled, which had no visible effect in windowed mode because the window's own framebuffer is multisampled, but left rendering into any framebuffer created by the Visualizer unantialiased.
- Phong material parameters can now be set per Context material group, rather than only for the whole scene, by attaching `phong_ambient`, `phong_diffuse`, `phong_specular` or `phong_shininess` material data with `Context::setMaterialData()`. Each parameter falls back individually to the value set by `Visualizer::setPhongMaterial()`, so a material can override only its specular lobe, and a material specifying none of them renders exactly as before. Parameters are resolved once per material rather than once per primitive.
- Rendering a scene no longer rebuilds and re-uploads every primitive on every frame. Context dirty flags are only cleared by `Context::markGeometryClean()`, which is the user's call to make once every plug-in has processed a change, so `plotUpdate()`, `plotInteractive()` and `printWindow()` previously treated the entire scene as changed on every call and re-sent it to the GPU one primitive at a time. The cost of a frame is now proportional to what actually changed rather than to the size of the scene: rendering and annotating a 900,000-primitive scene went from roughly 90 seconds to 15. Rendered images and annotations are unchanged.

## Plant Architecture

- Petioles are now built as a single `Tube` compound object, matching internodes and peduncles, rather than as a chain of independent `Cone` objects. Each cone previously chose its own azimuthal orientation, so adjacent segments of a multi-segment petiole met with their vertex rings out of phase and left a visible crease at every joint; the tube's surface is continuous. `Phytomer::petiole_objIDs` is correspondingly now a `std::vector<uint>` holding one object ID per petiole instead of a `std::vector<std::vector<uint>>` of per-segment IDs, with `Phytomer::no_petiole_objID` marking a petiole that has no geometry. Plants whose petioles use a single length segment are visually unchanged.

## Solar Position

- Cloud calibration no longer destroys the PAR/NIR partitioning of the solar flux. `SolarPosition::getSolarFluxPAR()` and `getSolarFluxNIR()` each derived the cloud attenuation factor from their own band, which cancelled algebraically and made both return the same value, equal to the measured horizontal flux divided by the cosine of the solar zenith angle. With calibration enabled the two bands were therefore identical, each was inflated to the full broadband flux, and they summed to twice the value returned by `getSolarFlux()`, so a two-band radiation simulation driven from them received double the intended shortwave energy. The factor is now computed once from the all-wave flux and applied to both bands, preserving their clear-sky ratio. `getDiffuseFraction()` was likewise computing the diffuse fraction from a PAR-only horizontal flux, which biased it upward and could saturate it at 1.
- The diffuse fraction returned by `SolarPosition::getDiffuseFraction()` under cloud calibration is now estimated from the clearness index using the correlation of Erbs et al. (1982). The previous expression reduced to `2 - R_meas/R_clear`, which exceeds 1 whenever the measured flux falls below the clear-sky prediction, so it clamped to a fully-diffuse sky for every real cloud condition and reported overcast conditions for light haze; it varied only when the measurement exceeded the clear-sky value. The diffuse fraction now increases monotonically with cloud thickness.
- Cloud calibration now also applies to the spectral model, i.e. to `SolarPosition::calculateDirectSolarSpectrum()`, `calculateDiffuseSolarSpectrum()` and `calculateGlobalSolarSpectrum()`, which previously ignored `enableCloudCalibration()` entirely and silently returned clear-sky spectra. The modeled spectrum is normalized to the measured broadband flux and corrected for the preferential transmission of short wavelengths through cloud, following Bird, Riordan & Myers (1987); no modification is applied when the modeled and measured broadband fluxes agree to within 5%. The modeled photosynthetically active fraction of the irradiance in the model's 300-2600 nm window consequently rises from about 0.45 under clear sky to about 0.51 under heavy overcast. See the plug-in documentation for the method and its limitations.

# [1.3.82] 2026-08-23

## Core
- Added `annotation_io.h`, a set of utilities for writing machine-learning image annotations in the standard YOLO and COCO formats. These operate on plain binary masks and bounding boxes rather than on any particular camera or renderer, so any plug-in that can produce a per-pixel object label can write annotations in the same formats. The radiation and synthetic annotation plug-ins now share this implementation.
- The `nlohmann/json` header is now bundled with the core library at `core/lib/json/` and is on the include path of every plug-in, rather than being private to the radiation plug-in. Code that includes `json.hpp` is unaffected.
- Fixed `loadXML()` throwing "ERROR (Context::addVoxel): Voxel has size of zero." on any file containing a `<voxel>` element. The loader constructed the placeholder voxel with a size of zero before applying its transformation matrix, so a scene containing voxels could be written by `writeXML()` but never read back. Voxel center and size now survive the round-trip.
- Removed the declaration of `point_distance()` from `global.h`. It was declared but never defined anywhere in the library, so any user who called it got a link error rather than a distance.

## Radiation
- Removed the deprecated overloads of `writeImageBoundingBoxes()` and `writeImageBoundingBoxes_ObjectData()` that took `(..., imagefile_base, image_path, append_label_file, frame)`. They silently captured calls written against the current `(..., image_file, classes_txt_file, image_path)` signature whenever the trailing arguments were string literals, because their by-value `uint` class-ID parameter was a better match than the current overloads' `const uint &`. The class name file was then treated as the output directory and the call failed with "Expected a directory path but got a file path for argument 'image_path'", with no deprecation warning to indicate what had happened.
- Fixed the first two values of each bounding-box annotation written by `writeImageBoundingBoxes()` being formatted differently from the last two, because the fixed-precision format was applied partway through the output expression. The centre coordinates could be written in scientific notation while the width and height were not.
- The COCO and YOLO writing, connected-component labeling and boundary tracing now come from the shared core annotation utilities rather than being private to `RadiationModel`. Output is unchanged.
- Fixed `writeImageSegmentationMasks()` and `writeImageSegmentationMasks_ObjectData()` writing at most one annotation per label value, silently omitting every other separate region carrying that value. Any object split into more than one visible region — most commonly by an occluder in front of it, such as a leaf behind a stem — had all but one of its pieces dropped from the COCO file with no warning or error, so the output looked complete while objects plainly visible in the image were missing. Files regenerated with this version will contain more annotations than before wherever this occurred.
- Fixed connected components in the segmentation mask writers being found with 4-connectivity while their boundaries were traced with 8-connectivity. A diagonally-connected region was therefore split into one component per pixel, which combined with the above to drop it from the output entirely.
- `createWithBackend()`, `exportColorCorrectionMatrixXML()` and `loadColorCorrectionMatrixXML()` are now private. All three were public solely so the test suite could reach them — the first is documented as "INTERNAL TEST-ONLY … not for production use", and the latter two are implementation details of `autoCalibrateCameraImage()` that were marked "public for testing" — so none had any user-facing meaning. The tests reach them through a `RadiationModelTestHelper` friend class defined solely in the plug-in's `selfTest.cpp`, so nothing test-related is exposed to library users.

## LiDAR
- Removed the public `forceBruteForceLeafArea()`. It existed only so the self-tests could A/B the brute-force leaf-area path against the fast DDA path, has no effect on results, and was documented as "not needed in normal use"; the tests now set the underlying private flag through a `LiDARTestHelper` friend class defined in the plug-in's `selfTest.cpp`.

## Visualizer
- Fixed the interactive display functions returning immediately after the first one was used. Closing the window with its close button latches GLFW's should-close flag, which nothing ever cleared, so a program calling `displayImage()`, `displayImageWithBoundingBoxes()` and `displayImageWithSegmentationMasks()` in sequence blocked on the first and then flashed the remaining images past in a single frame each. Dismissing the window with the escape key did not have this effect, so the behavior depended on how the window was closed.
- Added `enableExactColorMode()` and `disableExactColorMode()`, which control whether primitive colors are reproduced exactly in the rendered image. The fragment shader multiplies vertex-interpolated colors by 1.5 to brighten ordinary renders, and did so unconditionally -- including under `LIGHTING_NONE` -- so a color set with `Context::setPrimitiveColor()` never matched the color read back with `getWindowPixelsRGB()`, and any channel above 170 saturated to 255. This only matters when the rendered image is used to carry data rather than to be looked at; the default behavior is unchanged.
- Fixed `clearGeometry()` leaving the GPU-side geometry buffers untouched. Clearing all geometry marks no individual primitive as dirty, and the buffer upload is skipped when nothing is dirty, so the previously uploaded geometry was retained and continued to be rendered.
- Added `displayImageWithSegmentationMasks()`, which displays an image with the segmentation masks from a COCO JSON annotation file overlaid, each drawn as a translucent filled polygon with a solid outline and its class name on a filled chip. This is the format written by `RadiationModel::writeImageSegmentationMasks()`; class names are read from the file's own `categories` array, so no separate class name file is needed, and masks are colored per annotation rather than per class so that touching objects of the same class stay distinguishable. The fill opacity and the class labels can each be turned off with optional arguments, and the fill is computed by an even-odd scanline fill so that it is correct for the self-intersecting contours the writer produces wherever a mask narrows to a one-pixel neck. The new `readSegmentationMaskFile()` exposes the parsing on its own.
- Added `displayImageWithBoundingBoxes()`, which displays an image with the bounding boxes from a YOLO-format annotation file overlaid as colored outlines, each labeled with its class name on a filled chip inside the box's top-left corner. Class names are read from a file in either the `<class_ID> <class_name>` form written by `RadiationModel::writeImageBoundingBoxes()` or the standard one-name-per-line Ultralytics form; when no class file is given, `classes.txt` beside the annotation file is used if present, and boxes are otherwise labeled with their numeric class ID. The new `readBoundingBoxFile()` and `readBoundingBoxClassNames()` expose the parsing on its own.
- Added `getTextboxSize()`, which returns the extent a string would occupy if rendered by `addTextboxByCenter()`, in window-normalized units. `addTextboxByCenter()` centers text and discarded the width it computed internally, so there was previously no way to align text by any edge.
- Fixed `displayImage()` and `clearGeometry()` throwing `std::out_of_range` when called after anything had already been plotted. Both clear all geometry but left the visualizer's cached identifiers for the watermark, background rectangle, background sky, coordinate axes, navigation gizmo and colorbar pointing at geometry that no longer existed; deleting by one of those afterwards looked up a map key that had been erased. The sequence `plotUpdate(); displayImage(file);` aborted instead of displaying the image.
- Corrected the documentation of `COORDINATES_WINDOW_NORMALIZED`, which stated that an object at z=0.5 would be in front of an object at z=0. Smaller z is nearer the viewer, as the plug-in documentation already stated.
- `createShadowFramebuffer()`, `setupOffscreenFramebuffer()`, `cleanupOffscreenFramebuffer()` and `renderToOffscreenBuffer()` are now private. They are internal framebuffer lifecycle machinery driven by headless/offscreen rendering, with no user-facing meaning; the first three had no caller outside the plug-in at all, and the tests reach the last through the existing `VisualizerTestHelper` friend class.
- Fixed `Visualizer` construction changing the working directory of the host process on macOS. `Visualizer::initialize()` calls `glfwInit()`, whose `GLFW_COCOA_CHDIR_RESOURCES` init hint defaults to enabled and moves the process to the `Contents/Resources` directory of the host application's bundle; the hint is now disabled beforehand. A bare Helios executable has no bundle and was unaffected, but a `.app`-packaged host — most commonly a macOS framework-build Python interpreter, whose real executable lives inside `Python.app` — had its working directory silently relocated, after which construction failed with `ERROR (Context::readJPEG): File plugins/visualizer/textures/gradient_background.jpg could not be opened` for a file that exists and is readable, and every subsequent relative path in the host application resolved against the wrong directory.
- The six remaining visualizer textures loaded by a path relative to the process working directory — the gradient and transparent backgrounds used by `setBackgroundGradient()`, `setBackgroundTransparent()` and `printWindow()`, and the three navigation gizmo bubbles — now resolve through `helios::resolvePluginAsset()`, as the shaders, fonts, skydome and watermark already did. Any host that had changed the working directory before using the visualizer, for any reason, previously failed to load them.

## Plant Architecture
- Fixed `pruneBranch()` failing partway through when pruning a whole branch system. Pruning a shoot also empties every shoot descending from it, so a loop over shoot IDs reaches those descendants again later; `pruneBranch()` rejected them with `Node index 0 is out of range for shoot N`, aborting the loop and leaving the plant half-pruned. Pruning a shoot that has already been pruned away is now a no-op, while a node index that is genuinely out of range on a live shoot is still an error.
- Fixed `advanceTime()` segfaulting on a plant containing a pruned branch when internode context geometry was disabled with `disableInternodeContextBuild()`. A pruned shoot's apical meristem was killed only as a side effect of deleting its internode tube object, so with no tube objects to delete the emptied shoot was still treated as growable and `advanceTime()` dereferenced its (now non-existent) last phytomer. `pruneBranch()` now terminates the apical bud of any shoot it empties.
- Fixed `getShootTaper()` segfaulting when called on a pruned shoot, which has no internode geometry to read a radius from. It now throws an error naming the shoot and pointing at the new `isShootPruned()`.
- Fixed `Shoot::sumShootLeafArea()` and `Shoot::sumChildVolume()` throwing `Start node index out of range` for a pruned shoot, which has no nodes for index 0 to be in range of. Both now return zero. This also affected live shoots: because a pruned shoot was left in its parent's child list, summing the leaf area of an ancestor descended into the pruned shoot and threw, so the leaf area of any branch containing a pruned shoot could not be obtained at all.
- A shoot pruned away by `pruneBranch()` is now unlinked from its parent's child list and its deleted internode tube object ID is reset to the sentinel, matching `pruneGroundCollisions()`. Previously the shoot remained reachable as a child of a live shoot despite having no phytomers or geometry, so recursive traversals of the plant structure descended into it, and it retained the object ID of a tube object that had been deleted from the Context.
- Added `PlantArchitecture::isShootPruned()` and `Shoot::isPruned()`, which report whether a shoot has been pruned away entirely. A pruned shoot keeps its slot in the plant's shoot tree so that shoot IDs are not renumbered by a prune, so its ID stays valid and is still returned by `getAllShootIDs()` even though the shoot no longer forms part of the plant; there was previously no way to tell the two apart.
- Added `setPlantMaxAge()` and `getPlantMaxAge()` to set and query the age at which a plant stops growing. `PlantInstance::max_age` defaults to 999 days and every library builder overrides it, but a plant assembled through the manual API (`addPlantInstance()` with `addBaseStemShoot()`/`appendShoot()`/`addChildShoot()`) kept the default and so silently stopped growing after roughly 1000 days, with no message and no public way to raise the limit.
- Maize ear position is now defined relative to the tassel rather than at fixed node indices, and a maize plant now bears one ear by default instead of three. `MaizePhytomerCreationFunction()` placed ears at absolute nodes 9-11, which only approximated the biology at the default `max_nodes` of 17; raising `max_nodes` left the ears stranded low in the canopy, so a taller plant produced fewer ears than a shorter one. The ear now forms at `max_nodes - 6` (node 14 of the new 20-node default, node 19 of 25), matching the observation that ear meristems form at every node except the upper six to eight and only the uppermost develops. A maize plant now bears 8 fruit objects and 2 peduncles where it previously bore 10 and 4.
- Maize main-stem node count raised from 17 to 20 and the phyllochron from 2 to 3 days per node. Corn Belt grain hybrids carry 19-21 main-stem leaves (range 16-23) and add a leaf collar roughly every 3 days over most of vegetative development; the previous values produced a 17-leaf plant that finished growing about twice as fast as a field crop. Tasseling now occurs near 60 days after emergence rather than 32, within the reported 54-63 day range. A default maize plant is correspondingly taller and takes longer to reach its final size, so simulations that advanced maize by a fixed number of days may now see a less mature plant than before.
- Maize `time_to_fruit_maturity` raised from 10 to 58 days. Grain fill from silking to physiological maturity takes 55-65 days in the field, so ears previously reached full size roughly five times too quickly. This value is the divisor controlling how fast the ear scales up, and it also sets the sink duration seen by the carbohydrate and nitrogen models.
- Fixed the maize mainstem ignoring `ShootParameters::internode_length_max`. `buildMaizePlant()` passed a hardcoded 0.08 m to `addBaseStemShoot()`, which takes precedence over the value stored on the shoot type, so the 0.22 m set in `initializeMaizeShoots()` was never used and editing it had no effect on the plant. The builder now forwards the shoot-type value, as the bougainvillea and capsicum builders already did. A default maize plant is now about 2.2 m tall rather than 1.4 m, within the 2-3 m range of a field hybrid.
- Sorghum phyllochron raised from 2 to 3.5 days per node and `time_to_fruit_maturity` from 15 to 35 days. A grain sorghum plant reaches half-bloom about 60 days after emergence and fills grain over roughly 35 days (Vanderlip, Kansas State S-3; Gerik et al., Texas A&M B-6137); the previous values completed the plant by day 30 and filled grain in 15. The main-stem node count of 16 is unchanged, being already within the 15-19 leaf range spanned by early to late maturity classes, as is plant height, which was already correct for a dwarfed grain hybrid.
- Fixed the sorghum mainstem ignoring `ShootParameters::internode_length_max`, the same defect as maize: `buildSorghumPlant()` passed a hardcoded 0.06 m to `addBaseStemShoot()` in preference to the stored value. The builder now forwards the shoot-type value. Note the stored value was simultaneously corrected from 0.26 m to the 0.06 m that was actually in force, so sorghum geometry is unchanged by this fix; the previously inert 0.26 m would have produced a roughly 5.5 m plant, far outside the 0.6-1.5 m range of a grain hybrid.
- Corrected the plant phenology table in the Plant Architecture documentation, which had the `time_to_fruit_maturity` values for "rice" and "sorghum" transposed (listing 15 and 10 where the library uses 10 and 15).
- `writePlantStructureXML()` now writes the plant's maximum age as a `<max_age>` tag and `readPlantStructureXML()` restores it. It was previously not persisted, so any plant written and read back silently reverted to the default of 999 days regardless of the value its builder or `setPlantMaxAge()` had set. The tag is optional on read, so files written by earlier versions still load.
- Fixed `duplicatePlantInstance()` producing a plant that differed from the one it copied. It rebuilt the shoot structure but carried over only the shoot-parameter snapshot, so the duplicate silently fell back to the `PlantInstance` defaults for everything not derivable from that structure: a copy of an apple tree reported its name as "custom", took a 999-day maximum age instead of 1460, and lost its phenological thresholds, epicormic-shoot probability, and carbohydrate and nitrogen parameters — so it entered dormancy, flowered and fruited on a different schedule from the original. All of these are now copied.
- Fixed `duplicatePlantInstance()` attaching child shoots at the wrong node. It passed the node at which the *parent* shoot joins the grandparent where the attachment node of the shoot being copied was required, so on any plant whose branches leave the trunk at different heights every branch was relocated onto a single wrong node and the copy's architecture did not match the original's.
- Fixed `duplicatePlantInstance()` returning a dormant copy of an actively-growing plant. Shoots are constructed dormant, and the duplicate's dormancy was never reconciled with its source, so the copy stalled until its dormancy broke while the plant it was copied from kept growing. Dormancy state and time since dormancy are now matched to the source.
- `duplicatePlantInstance()` now translates per-plant attraction points onto the duplicate's base position. They are absolute world coordinates, so the trellis of a trained plant (for example the apple fruiting wall) was previously not carried over at all; copying them unchanged would instead have steered the duplicate's growth toward the original plant's trellis.
- Removed `setPlantAge()`. Its body was commented out, so it silently did nothing when called, and it was documented as "Don't use this". `getPlantAge()` is unaffected.
- Fixed `disablePlantPhenology()` corrupting fruit geometry without bound. It set `dd_to_fruit_maturity` to `-1`, matching the flower and fruit-set stages beside it, but that field is not a "skip this stage" sentinel — it is used only as a divisor during fruit growth, so the scale factor became `0.25 - 0.75 * time_counter` and went negative within the first day. A debug build then aborted on the assertion in `Phytomer::setInflorescenceScaleFraction()`, while a release build mirror-scaled the fruit by a negative factor and compounded the error on every subsequent step: a sorghum panicle reached roughly 550 m², against a mature size of 0.16 m², after 100 days. It is now `1e6`, matching the `PlantInstance` default, so fruit simply never matures. The fruit-growth block in `advanceTime()` is additionally guarded against a non-positive `dd_to_fruit_maturity`, which `setPlantPhenologicalThresholds()` accepts and `readPlantStructureXML()` restores without validation. Only plants with a fruiting bud were affected, which requires a model defining a fruit prototype.
- Added `ShootParameters::inheritCustomFunctionsFrom()`, which copies the five user-defined function pointers held in a shoot type's phytomer parameters (the phytomer creation and callback hooks, and the leaf, flower, and fruit prototype functions) from another `ShootParameters`. `defineShootType()` and `updateCurrentShootParameters()` replace a shoot type entry in its entirety, which is harmless when the structure was copied but strips the species' customizations when it was reconstructed from plain values, as a scripting-language binding that serializes the parameters must do. For maize, committing such a reconstruction previously produced a tassel at nearly every node and no ears.
- Corrected the documentation example for modifying the parameters of all shoot types, which assigned the result of `getCurrentShootParameters(shoot_type_label)` to a `std::map` and so did not compile. It now calls the no-argument overload that returns the map.
- Fixed `ShootParameters::operator=` not copying `elongation_rate_max`. It was the only member missing from the assignment operator, so assigning a `ShootParameters` silently reset the shoot's maximum elongation rate to the default of 0.2, discarding the value set by the library or the user. Every library model sets a different value, so any path that assigned a `ShootParameters` — including reading a shoot type with `getCurrentShootParameters()` and writing it back with `updateCurrentShootParameters()` — lost it and the plant grew at the wrong rate.
- `defineShootType()` and `updateCurrentShootParameters()` now store the shoot-level parameter values they are given instead of re-drawing the random ones. `ShootParameters::operator=` resampled every distributed shoot-level parameter, while defining a shoot type under a label that did not yet exist did not, so the same input produced different stored values depending only on whether the label already existed, and reading a shoot type and writing it straight back silently perturbed parameters the caller never edited. Per-shoot variation is unaffected, as it comes from the growth engine resampling when each shoot is created. The phytomer parameters nested inside `ShootParameters` still resample on assignment, which is what varies phytomers along a shoot.

## LeafOptics
- `PROSPECT()` now validates its inputs, matching `getLeafSpectra()`. It is a spectrum-computing entry point in its own right but bypassed `validateProperties()` entirely, so calling it directly with a structure parameter of `numberlayers = 0` divided by zero when computing the mean absorption coefficient, and negative constituent contents contributed negative absorption — both returning non-finite or unphysical spectra with no diagnostic instead of the documented runtime error.

## Energy Balance
- Fixed primitive data `surface_humidity` being applied to the air vapor pressure instead of the surface vapor pressure in the latent heat flux. The term was computed as `e_s(T_s) - e_s(T_a)*h*f_s` rather than `e_s(T_s)*f_s - e_s(T_a)*h`, so lowering `surface_humidity` below 1 to represent a drying surface increased evaporation instead of suppressing it, and could flip the sign of `latent_flux`. Results are unchanged at the default `surface_humidity` of 1, which is why this went unnoticed; any simulation that set it below 1 had incorrect latent and sensible fluxes and surface temperatures. Both the CPU and GPU paths were affected.
- Fixed the reported `latent_flux` primitive data omitting `surface_humidity` entirely, so the value written out disagreed with the flux the energy balance actually solved whenever `surface_humidity` was not 1.

## Synthetic Annotation
- `render()` now writes bounding boxes in the YOLO annotation format, as a single file per view named after the rendered image, with every class in the one file and a `classes.txt` beside it. This replaces the previous `rectangular_labels_<label>.txt` files, which held one label per file in a format no training pipeline reads.
- `render()` now writes instance segmentation masks as a COCO JSON file per view (`instances.json`). This replaces the previous per-object `instance_segmentation_<label>_<object>.txt` pixel grids.
- Both new outputs are in the formats read by `Visualizer::displayImageWithBoundingBoxes()` and `Visualizer::displayImageWithSegmentationMasks()`, so annotations can be displayed over the rendered image directly, and match what the radiation plug-in writes for its cameras.
- The instance masks now describe each object's **visible** extent rather than its full un-occluded extent, which is the convention the COCO format uses. As a result the masks no longer require a separate rendering pass per object: rendering a scene with many labeled objects is substantially faster, and the cost no longer grows with the number of objects.
- Fixed the plug-in failing to configure unless the visualizer plug-in also happened to be listed in the project's `PLUGINS`. It declared a build dependency on `visualizer` without causing it to be loaded, so building with only `syntheticannotation` selected aborted at the CMake configure step with "The dependency target visualizer of target syntheticannotation does not exist". The visualizer is now loaded automatically when it is not already present.
- Fixed the `object_detection`, `semantic_segmentation` and `instance_segmentation` flags read from a loaded XML file being inverted in `render()`. The values were tested with `std::string::compare()` as though it returned a boolean, and it returns 0 on a match, so specifying "enabled" turned the output off and "disabled" turned it on. An unrecognized value is now a runtime error rather than being silently ignored.
- Fixed `render()` writing every object of a label group to the same instance segmentation file. The output filename omitted the object counter, so the field width intended for it padded the ".txt" extension instead and each object overwrote its predecessor, leaving only the last object of each label on disk.
- Fixed the label ID codes recovered from the rendered image being wrong, which made every annotation the plug-in produced meaningless. IDs are encoded as RGB colors and decoded back from the rendered pixels, but the visualizer brightened those colors by a factor of 1.5, so an object labeled 1 was recovered as 2 and IDs whose color channels exceeded 170 saturated and became indistinguishable from one another. `render()` now renders the ID pass with `Visualizer::enableExactColorMode()`. The semantic segmentation mask was the most visible symptom: no decoded ID ever matched a label group, so the mask came out uniformly blank.
- Fixed each per-object instance segmentation mask containing the *previous* object rather than its own. The ID pass was rendered to a window, and the windowed pixel readback picks between the front and back buffer by sampling nine pixels and taking whichever has more non-black content; against the white background used for the ID pass both score identically and the stale buffer wins. The ID pass now renders headless, to an offscreen framebuffer that is read back directly.
- Implemented `labelUnlabeledPrimitives()`, which was an empty stub that silently did nothing. Every primitive not already labeled is now assigned the given label as its own object, so primitives the user expected to be annotated are no longer omitted from the output.
- Implemented `addSkyDome()`, which was an empty stub. The sky dome texture used as the background of the RGB rendering is now configurable rather than hardcoded, and a path that does not exist is a runtime error rather than being silently ignored.
- Added `setMinimumLabelPixels()` to set how many pixels an object must cover to be written to the annotations, replacing a hardcoded value of 10 that could not be changed. Values below 3 are rejected, since an object covering fewer pixels has no traceable outline and would be dropped from the segmentation masks without a diagnostic.
- Added `disableMessages()` and `enableMessages()`. The plug-in printed progress messages unconditionally with no way to silence them, including two debug lines that printed a label name for every label on every view.
- Fixed `ID_mapping.txt` being written as a zero-byte file, which left the integer object IDs appearing in `pixelID_combined.txt` and the instance masks impossible to trace back to a label. It now contains one row per object giving its object ID, label, and class index. A `classes.txt` listing class names in class-index order is also written.
- Fixed the bounding-box annotations recording a class index of 0 for every object regardless of its label, which made the output unusable for training a multi-class detector. Each label now writes its own class index.
- Fixed `render()` leaving the Context modified when it threw. Primitive colors are overwritten with label ID codes during rendering and were only restored at the end of the function, so an error partway through left the caller's entire scene colored in ID codes. Colors are now restored on every exit path, and the internal `object_label` primitive data the plug-in adds is removed rather than left behind.
- Removed a hardcoded 5-second delay per camera view in `render()`. Rendering six views took 39 seconds, of which 30 were spent sleeping; the same run now takes 8 seconds and produces byte-identical images.
- Fixed the bounding-box annotations measuring `y_center` from the bottom of the image. The YOLO format requires the origin at the top-left, so every box was vertically mirrored with respect to the rendered image it describes; an object in the upper half of the frame was annotated as being in the lower half. `getGroupRectangularBBox()` now reports the box in top-down image coordinates.
- Fixed `pixelID_combined.txt` being written vertically mirrored relative to `RGB_rendering.jpeg` and the segmentation masks, so that a pixel at a given row in one file did not correspond to the same row in the others.
- Fixed the instance segmentation masks, where the bounding box on the first line was measured bottom-up while the mask below it was written top-down, so the two did not describe the same rows of the image.
- Fixed the first two values of each bounding-box annotation being written in a different numeric format from the last two, because the fixed-precision format was applied partway through the output expression.
- The header of `semantic_segmentation_ID_mapping.txt` is now `label class_ID`, matching the order of the columns beneath it. It previously read `Element Label`, which named the columns in the opposite order to the data.
- Fixed the pixel indexing used to write the semantic and instance segmentation masks in `render()`. The offset was computed such that the first row read addressed a full row past the end of the pixel buffer while the last row was never read at all, so the written masks were shifted by one row and their first row was filled from out-of-bounds memory.

# [1.3.81] 2026-08-13

## Visualizer
- Fixed text rendering grainy and blocky on high-DPI (Retina) displays, most visibly in the colorbar title and tick labels. Glyphs were rasterized at `fontsize` pixels and converted to normalized coordinates using the window dimensions, but every `glViewport()` call site renders into the framebuffer — twice the window size per axis on such a display, so a 12-pixel glyph bitmap was stretched over roughly 24 physical pixels. Glyphs are now rasterized at `fontsize * getDPIScale()` and measured against the framebuffer dimensions; their on-screen size is unchanged.
- Fixed `windowResizeCallback()` corrupting the stored framebuffer size on every resize. On seeing the framebuffer and window sizes differ it called `glfwSetWindowSize()` to force them equal — a no-op, since their ratio is the monitor's content scale — and then assigned the window size as though that had worked, halving the recorded framebuffer size per axis. Because the viewport is set from those members, the scene had been rendering into a quarter of the drawable area after any resize. The size is now queried and trusted, guarded against the zero size a minimized window reports, which also removes a race with `framebufferResizeCallback()`.
- Fixed the glyph fragment shader discarding the antialiasing FreeType had already computed. It applied `smoothstep()` with an `fwidth()`-derived width to what is an 8-bit coverage mask rather than a signed distance field, which under `GL_NEAREST` degenerates into a hard binary threshold, and it premultiplied the color by an alpha the blend function applies again, darkening glyph edges. Coverage is now used directly as alpha. Glyphs are additionally drawn through a sampler object applying `GL_LINEAR` and carry a one-texel transparent border; image textures keep `GL_NEAREST`, which their alpha-mask cutouts require.
- Fixed the watermark rendering with jagged edges, both around its outer border and along the black-on-white boundary inside it. The cause was an alpha test rather than filtering: `Helios_watermark.png` contains no fully opaque pixels — 72% of it sits at exactly `alpha=128`, half of one 8-bit step above the `textureFlag==1` shader branch's 0.5 discard threshold — so every antialiased edge pixel fell below it and was discarded outright. A new `textureFlag==4` blends the texture's alpha rather than testing it, selected by a new private `addAlphaBlendedRectangleByCenter()`, and the watermark is drawn after the opaque batch with depth writes disabled and with linear filtering. The alpha test on `textureFlag==1` is unchanged: it is what turns a leaf or bark texture's alpha channel into a cutout, and blending it would give every leaf a translucent fringe.
- Texture array layers are now cleared to fully transparent when allocated. A texture smaller than its layer left the remainder undefined, which nearest-neighbour sampling never reads but a linear filter does; this is what allows linear filtering to be enabled for any texture in the array at all.
- Reduced the visualizer's texture memory by roughly 24x. Every layer of the shared texture array was allocated at the hardcoded 2048x2048 `maximum_texture_size` regardless of contents, and because `addTextboxByCenter()` registers one texture per letter, a 7x9-texel glyph received a 16 MB RGBA8 layer — a colorbar with a title and tick labels cost on the order of 480 MB of VRAM, reallocated from scratch on every refresh. `maximum_texture_size` is a clamp applied to oversized images as they load, not a statement of what must be allocated; layers are now sized to the largest texture actually present, and the shader's UV rescale factors are computed against the size actually allocated. The standing `\todo` to bake a whole string into one texture remains the right long-term fix.
- Fixed three defects in `addTextboxByCenter()`: text was measured for centering by summing `bitmap.width` while the layout pass advanced by `advance.x`, so every string was centered slightly off; the subscript/superscript baseline shift scaled the glyph's ascent rather than translating it and was expressed as a fraction of the window rather than of the em size, so it changed with both window size and DPI scale; and the scaled bearings omitted the sub/superscript scale factor. `getTextureResolution()` now raises `helios_runtime_error()` for an unknown texture ID rather than falling through an empty branch to a bare `std::out_of_range`.
- Fixed a heap-buffer-overflow that made the visualizer self-test crash intermittently on macOS, in roughly 40% of full-suite runs. `getWindowPixelsRGB(uint*)` writes one entry per framebuffer subpixel, but three sites in the test suite sized their buffer from the window dimensions passed to the `Visualizer` constructor; on a high-DPI display that is a quarter of what is needed, and the resulting 1.4 MB overwrite corrupted the Objective-C class hash table, so the process died later inside an unrelated test. No production code was affected — every non-test caller already sizes from `getFramebufferSize()` — and it was invisible in CI because headless mode makes the two sizes equal. The docstring, which stated the required size as "3*width*height" without saying which width, now says explicitly that the dimensions come from `getFramebufferSize()`, and a new `getWindowPixelsRGB(std::vector<uint>&, uint&, uint&)` overload sizes the buffer for the caller.
- Fixed three colorbar range defects: an explicit `setColorbarRange(0, 0)` was treated as "no range was set" and silently replaced by the data's own range, since intent was inferred from `colorbar_min == 0 && colorbar_max == 0` rather than tracked in a flag; the auto-range scan's empty-data guard tested its `FLT_MAX`/`lowest()` sentinels with `std::isinf()`, which is never true, so a scan matching no data published the inverted range `[FLT_MAX, -FLT_MAX]` into tick generation and the value-to-position mapping; and `addColorbarByCenter()` recorded only the upper of the two tick marks it draws per interior tick, so colorbar geometry accumulated on every refresh for the lifetime of the visualizer.
- Fixed an auto-ranged colorbar frequently rendering with only a single tick label, leaving no sense of scale. `generateNiceTicks()` deliberately extends the tick range outward past the data and guarantees at least two ticks, but `addColorbarByCenter()` then deleted every tick outside `[cmin, cmax]` — exactly the endpoints just added — with nothing rechecking the count. Ticks are now confined to the colorbar range as they are generated, by the new `generateColorbarTicks()`, which steps to progressively finer nice spacings until at least two multiples fall inside the range and falls back to the range endpoints where no nice grid fits. `max_ticks` was also computed from `colorbar_size.y`, the bar's thickness, rather than `size.x`, along which the labels are laid out, so it never adapted to the bar's width and sat at its floor of 3 — the target at which the collapse fires most often.
- `tick_spacing` is now the spacing actually used to generate the ticks, reported through an out-parameter, rather than being re-derived from the surviving ticks, where zero or one left it silently at its default of `1.0`. `formatTickLabel()` chose decimal places from the spacing alone, which made labels state values different from the ticks they marked — a tick of `2.5` printed as `"2"` at a spacing of 1.0 — so precision is now increased until the label round-trips to the tick value, and a spacing of zero no longer reaches `std::log10()` and casts an infinity to `int`.
- `setColorbarTicks()` now warns when it widens the colorbar range. The behavior is documented and intended, but it moves the colormap limits as well as the labels, so a caller who set an explicit range and then supplied a tick slightly outside it had their range rewritten with no diagnostic; calling `setColorbarRange()` afterwards restores an explicit range. Separately, `setColorbarRange()` gated its own validation on the messaging flag — the guard read `message_flag && cmin > cmax` — so with messages disabled, the default, an inverted range was silently accepted and stored. The range is now always rejected and only the warning depends on `message_flag`.
- `niceNumber()`, `formatTickLabel()` and `generateNiceTicks()` are now private, along with the new `generateColorbarTicks()`. They were public members of `Visualizer` but undocumented internal helpers with no user-facing meaning that nothing outside `addColorbarByCenter()` called; the unit tests reach them through a `VisualizerTestHelper` friend class defined solely in the plug-in's `selfTest.cpp`, so nothing test-related is exposed to library users.
- Fixed `plotOnce()` crashing with SIGSEGV on a freshly constructed `Visualizer`, in both windowed and headless mode, with no geometry required to reproduce. It was the only render entry point that never uploaded the CPU-side geometry before drawing — it called `transferBufferData()` only after rendering, inside a nested branch — so with the default gradient background that `initialize()` installs, `render()` issued a `glMultiDrawArrays()` against the zero-byte vertex buffers left by `glGenBuffers()`. Any caller that added geometry and then called `plotOnce()` without an intervening `plotUpdate()` hit the same fault; the `setBackgroundColor()` workaround being used downstream worked only by removing the offending rectangle. `plotOnce()` now transfers pending geometry first, while still not re-walking the Context, since it is the cheap re-render path.
- `plotOnce()` also now branches on headless mode as `plotUpdate()` does. It bound the default framebuffer rather than `offscreenFramebufferID` and unconditionally overwrote `Wframebuffer`/`Hframebuffer` from `glfwGetFramebufferSize()`, which in headless mode queries the 1x1 dummy window backing the offscreen context and thereby corrupted every subsequent `getWindowPixelsRGB()`, `printWindow()` and depth-buffer call.
- `transferBufferData()` now checks for texture-array recovery before its early return. The `texArray == 0` repair path sat after the return taken whenever no geometry was dirty, making it unreachable in the one situation it exists for; the expensive per-buffer and per-UUID geometry uploads are still skipped as before.

## Context
- Added adaptive-resolution tile objects, via a new `addAdaptiveTileObject()` with the same four overloads as `addTileObject()` (plain, color, texture, texture with repeat count), a new `OBJECT_TYPE_ADAPTIVE_TILE`, and an `AdaptiveTile` compound object class. Sub-patches are generated by recursive quadtree subdivision so that they are finest at a user-specified target point and grow progressively coarser away from it. This addresses the tradeoff a ground plane forces today: resolving the shadows an object casts requires centimeter-scale sub-patches, but the rest of the domain only needs to occlude the horizon, so a uniform tile must either run the fine resolution out to the domain edge or be hand-nested from several tiles of differing resolution. Refinement is specified through the new `AdaptiveTileRefinement` struct — target point, minimum and maximum sub-patch size, and a transition exponent — rather than a subdivision count. Every field documents its own default and useful range, since the transition exponent in particular has no intuitive units and changes only the sub-patch count, not the achieved resolution; it defaults to 0.35, which suits a typical ground plane.
- Fixed `setTileObjectSubdivisionCount()` silently resetting a tile object's texture repeat to 1x1, so that a ground tile built with `texture_repeat = (5,5)` rendered as a single stretched copy of the image after any subdivision change. `regenerateTileObjectSubpatches()` rebuilds the sub-patches by creating a canonical unit-tile template and copying its primitives, and it built that template with the five-argument `addTileObject()` overload, which delegates with a repeat of 1x1. The repeat could not be forwarded because nothing retained it: `Tile` stored only the subdivision count, and `texture_repeat` was consumed by `addTileObject()` and discarded. A `texture_repeat` member has been added to `Tile` and is now threaded through the constructor, both `addTileObject()` overloads, `copyObject()` and the XML reader/writer.
- Tile objects now write an optional `<texture_repeat>` element to XML. Without it the fix would be half a fix: sub-patch texture coordinates already round-tripped, so a reloaded scene rendered correctly, but the reader recreated the tile with an implicit 1x1 repeat and the defect returned in full on the next subdivision change. The element is emitted only for textured tiles whose repeat is not 1x1, so files containing no tiled textures are unchanged, and its absence is treated as the 1x1 default without a warning — every file written before it existed lacks it. Older builds ignore it, since the tile reader queries named children rather than validating against a schema.
- Removed the OBJ performance benchmarks from the core self-tests. `Test_OBJ.h` asserted throughput floors on OBJ loading and writing — `triangles_per_second > 1000`, `prims_per_sec > 100`, a 10-second wall-clock cap and five others — which measure the speed of whatever machine runs the suite rather than the correctness of the code. The loading floor was failing on a developer machine at 243 triangles/second under full-suite load while passing at 964 in isolation, against a threshold of 1000: a real failure signal for a defect that does not exist. Two whole test cases ("OBJ File I/O - Performance Benchmarking" and "OBJ WriteOBJ - Performance Benchmarking Suite") were purely timing assertions and are gone; the correctness checks they carried duplicate the loading tests already present. The one subcase worth keeping from the second, which validates written file size rather than speed, is retained under the renamed "OBJ WriteOBJ - Output Size Validation". The timing assertion inside "OBJ WriteOBJ - Stress Testing and Edge Cases" was removed while keeping the case, which still verifies that a 10,000-primitive write succeeds. A stray timing measurement in "Load complex large model" that was recorded and then never asserted on, along with the now-unused `<chrono>` include, are also gone. Benchmarking belongs in `benchmarks/`, and the file header now says so to keep the pattern from returning.

## Plant Architecture
- Fixed `advanceTime()` destroying every leaf and petiole on a manually-built plant. `PlantInstance` declared all six phenological thresholds with a default of `0`, so for any plant that never had `setPlantPhenologicalThresholds()` called on it the dormancy check in `advanceTime()` read `time_since_dormancy > 0` — satisfied on the very first timestep, and on every step after, since the branch resets `time_since_dormancy` to `0`. Each firing called `Shoot::makeDormant()`, which removes every leaf and marks all non-dormant buds `BUD_DEAD`; because `breakDormancy()` only revives buds that are not `BUD_DEAD`, the plant was permanently defoliated and sterilized rather than merely losing a season's growth. The plant shrank instead of growing, with no error or warning. `disablePlantPhenology()` has always used `dd_to_dormancy = 1e6` rather than `0`, which is good evidence `0` was never intended as a "no dormancy" sentinel.
- The defaults now encode "no phenology scheduled", mirroring `disablePlantPhenology()`: `dd_to_dormancy = 1e6`, the flower and fruit-set stages `-1` (the plug-in's existing "skip this stage" sentinel, tested with `>= 0.f`), and `dd_to_dormancy_break` unchanged at `0` so a shoot restored in a dormant state can still break dormancy. `dd_to_fruit_maturity` is deliberately `1e6` rather than `-1`: unlike the other stages it is used as a divisor during fruit growth, and `appendPhytomerToShoot()` can set a bud `BUD_FRUITING` from shoot structure alone without consulting `dd_to_fruit_set`, so a negative value would reach that divisor and trip the assertion in `Phytomer::setInflorescenceScaleFraction()`. The dormancy check itself is additionally guarded so that a non-positive dormancy period cannot trigger a cycle, which makes the failure unreachable even if the defaults are bypassed.
- Phenological thresholds are now written to and read from the plant structure XML. They are not derivable from the shoot structure and `readPlantStructureXML()` never set them, so a restored plant silently fell back to the defaults and hit the identical defect — a gap the test suite had documented in a comment but left unfixed. The new tags are optional on read, so XML files written before they existed still load and now grow correctly rather than defoliating.
- Corrected 28 `setPlantPhenologicalThresholds()` call sites in the plant library that passed a literal `false` into the eighth parameter, `float max_leaf_lifespan`, rather than the ninth, `bool is_evergreen`. This was harmless only by accident — `false` converts to `0.0f`, which the function remaps to `1e6`, exactly the value the parameter defaults to — but it read as a defect to anyone auditing the file. The two correct call sites (olive, the only evergreen, and cherry tomato) are unchanged.

## Parameter Optimization
- CMA-ES and Bayesian Optimization now reject INTEGER and CATEGORICAL parameters instead of silently returning a meaningless result. Both are continuous optimizers with no representation for integer rounding or category lookup — neither function referenced `ParameterType`, `.type` or `categories` anywhere in its body — so they treated every parameter as a real number bounded by `min`/`max`. The `validateContinuousParameters()` guard that enforces the FLOAT-only requirement already existed and was already applied to L-BFGS, Adam, BOBYQA and SLSQP; it was simply never called from these two. The documentation has been unambiguous throughout that discrete types are GA-only.

# [1.3.80] 2026-08-06

## Visualizer
- Fixed shadows being silently absent from every headless render. `initialize()` created the shadow-map framebuffer and its depth texture inside an `if (!headless)` guard, so in headless mode `framebufferID` and `depthTexture` both stayed 0 — but the shadow pass in `plotUpdate()` is gated only on the lighting model, never on `headless`. With `LIGHTING_PHONG_SHADOWED` it therefore bound framebuffer 0, rendering the shadow depth pass into the default framebuffer with an 8192x8192 viewport, and bound texture 0 as the shadow map. Sampling an unbound texture returns 0.0, and the depth comparison in `primaryShader.frag` is `0.0 < proj.z`, which holds for essentially all geometry — so all four Poisson taps reported "occluded" and the entire scene rendered at the fully-shadowed brightness rather than merely losing its shadows. This is the other half of the v1.3.73 fix: zero-initializing those handles stopped the macOS crash from binding a stale GL name, but never made headless mode create the framebuffer. Reported with a reproducer by Heesup Yun (@heesup, GitHub #100), who also contributed the original patch.
- The shadow-map framebuffer is now created lazily, on the first render that actually uses shadowed lighting, in both windowed and headless modes. Creating it unconditionally at initialization would have imposed the 8192x8192 depth texture — 256 MB — on every `Visualizer` instance, including the many that never enable shadows. Its size is now also clamped to `GL_MAX_TEXTURE_SIZE`; nothing previously validated `shadow_buffer_size` against the driver limit, even though `initialize()` already anticipates contexts reporting a maximum texture size below 1024.
- The destructor released the shadow framebuffer and depth texture only in its windowed branch, so once headless mode could allocate them they would have leaked on every instance. Both are now released regardless of mode, guarded on being non-zero so the lazy path is safe.
- The initial light direction is now sent to the shader in headless mode as well. It was set only when `!headless`, and the only other unconditional call site sits inside `render()` behind a `line_count > 0` check that a scene made of patches never satisfies. Because `Shader::initialize()` seeds the uniform with `(0,0,1)`, this did not blank the lighting outright — instead a headless `Visualizer` that never called `setLightDirection()` silently rendered with a directly-overhead light while a windowed one used the intended `(1,1,1)`, so the two modes shaded the same scene differently. Relatedly, `setLightDirection()` stored the normalized direction but forwarded the caller's raw vector to the shader, scaling the diffuse term by its magnitude; it now forwards the normalized vector.
- `updateDepthBuffer()` no longer renders into the shadow-map framebuffer. It reused that framebuffer and re-specified the shared depth texture at the window resolution, so any shadowed render following a `plotDepthMap()` call set an 8192x8192 shadow viewport against a texture the size of the window. It now owns a separate framebuffer and texture, checks them for completeness, reads back without selecting a front/back buffer (framebuffer objects have no such concept), and restores the default framebuffer binding when done.
- Added regression tests covering all of the above. None existed: `LIGHTING_PHONG_SHADOWED` appeared in the test suite only inside `CHECK_NOTHROW` setter calls, so no test had ever rendered a shadow. The new tests measure the ratio of a region's brightness rendered without versus with an occluder above it. That contrast metric is deliberate rather than an absolute darkness threshold — because the broken code rendered the whole scene uniformly dark, a test asserting "the shadowed region is dark" would have passed against the bug. The ratio is 3.60 with a working shadow map and exactly 1.00 without one, since the two renders come out byte-identical.
- Documentation: the headless section promised "identical visual output to windowed mode" and support for all visual effects, which was untrue for shadows for as long as headless mode has existed; it now states shadow support explicitly with a version note. The macOS `"using zero texture because texture unloadable"` warning was documented as harmless and safe to ignore — in headless mode with shadowed lighting it was in fact this bug reporting itself, and the note now says so.

## Leaf Optics
- Fixed the elementary-layer transmittance returning 0 instead of 1 when the absorption coefficient `k` is exactly zero, which produced NaN reflectance and transmittance across large parts of the spectrum. The reference PROSPECT implementation initializes `tau` to 1 and overwrites it only where `k > 0`, since zero absorption means the layer transmits everything; `transmittance()` instead guarded on `k < 0` and let `k == 0` fall past both polynomial branches to the final `return 0.0`. With `tau = 0` the internal transmissivity `t` is exactly zero, so the Stokes solution's `b = (1-r²+t²+D)/(2t)` divided by zero and every downstream quantity became NaN. This is reachable with documented inputs: the protein absorption spectrum is identically zero over 400–1432 nm and PROSPECT-PRO mode forces `drymass` to zero, so a PROSPECT-PRO leaf specified with no water absorbs nothing at 652 of the 2101 wavelengths. The NaN spectra were written to global data and consumed by the radiation plug-in with no diagnostic. Every existing spectrum test kept `watermass` and `drymass` non-zero — including the "Zero Values" test, which zeroes only the four pigments — so `k` never reached zero, and no test asserted finiteness.
- Fixed `transmittance()` dropping the boundary values of its approximation intervals. The two exponential-integral polynomial branches were guarded by independent range tests (`k > 0 && k < 4` and `k > 4 && k < 85`) rather than being chained, so `k` exactly equal to 4 matched neither and returned 0 — a jump from ≈0.0055 to 0 at a single point, where the two approximations otherwise agree to four decimal places. The interval tests are now chained so every non-negative `k` is covered. The `k >= 85` case still returns 0, which is correct rather than accidental: `exp(-85)` underflows to zero in double precision, so the layer is fully absorbing to within machine precision.
- Fixed the zero-absorption branch of the Stokes N-layer solution testing `r + t > 1` where the reference tests `r + t >= 1`. That branch exists to catch the degenerate non-absorbing case in which `D = sqrt((1+r+t)(1+r-t)(1-r+t)(1-r-t))` collapses to zero; at `r + t == 1` exactly the factor `(1-r-t)` vanishes, so the analytic solution above is degenerate and the boundary must be included. This matters in combination with the fix above, which makes the non-absorbing limit reachable.
- `getLeafSpectra()` and `PROSPECT()` now overwrite their output vectors instead of appending to them. Both took the spectra as `[out]` parameters but only ever called `push_back`, so calling either twice with the same vectors produced a 4202-element result while the conversion loop kept indexing the first 2101 entries — silently returning the first call's spectrum from the second call. The existing repeated-call test passed only because it used four separate fresh vectors and never exercised reuse.
- PROSPECT inputs are now validated rather than used as given. The structure parameter `numberlayers` (N) counts the elementary layers making up the leaf and must be at least 1: `N < 1` makes the Stokes exponent `N-1` negative, which inverts the layer stack and can drive the zero-absorption denominator `t + (1-t)(N-1)` through zero and change its sign, while `N = 0` divides by zero when computing the per-layer absorption coefficient. Negative constituent contents, which would contribute negative absorption, are likewise rejected. Both errors name the offending parameter, its value, and how to correct it.
- Documentation: the instructions for extending the species library pointed at `getPropertiesFromLibrary()` and described an if-else chain, but species are registered in `initializeSpeciesLibrary()` in a `std::map` keyed by lower-case name; the section now shows a correct worked example and notes the lower-casing requirement. The species table was also missing `common_bean` and `cowpea`, which have been in the library but undocumented and therefore undiscoverable for a user reading only the documentation. Added a section documenting the new input validation, and a note that a leaf with no dry matter at all warns rather than erroring.

## Radiation
- Fixed camera images reading a factor of two too high by double-counting the emitted flux already held in the host camera-scatter accumulator. The device camera-scatter buffers are write-only `atomicFloatAdd` targets that nothing reads back during a launch, so they must be zero going into each launch for the post-launch download to yield only that launch's own contribution — but `runBand()` uploaded the host accumulator into them instead, so the download returned base + new and the base was added on top of itself. Cameras are now zeroed rather than seeded before the emission launch (what the cameras actually read is `radiation_out`, uploaded from the same host accumulator further down, which is unaffected). On the OptiX8 backend the first `runBand()` of an emission-only scene was accidentally correct, because with no sources the earlier zeroing call is skipped and the upload is guarded on device pointers that nothing had allocated yet, so only the second and later renders doubled; on OptiX 6.5 the buffers are allocated eagerly and every render doubled. Zeroing here also allocates the buffers, removing that first-call/later-call asymmetry.
- `uploadCameraScatterBuffers()` has been removed from the `RayTracingBackend` interface and from the OptiX 6.5, OptiX8 and Vulkan implementations. Seeding the device camera-scatter buffers from the host accumulator was the double-counting described above, and now that `runBand()` zeroes them instead the method has no callers; leaving it on the interface would have obliged every future backend to implement an upload path that must never be used, and made it available to be called again by mistake.
- Fixed the OptiX 6.5 backend tracing a second render of the same camera on top of the previous image, doubling it again on every repeat `runBand()`. `radiation_in_camera_RTbuffer` accumulates across the tiles of one camera launch, so `launchCameraRays()` zeroes it only when the camera ID or launch band count changes; nothing ever reset that latch between runs, so an unchanged camera matched the existing ID and skipped the zero. `zeroRadiationBuffers()` now resets `current_camera_launch_id` at the start of every `runBand()`, which is what the OptiX8 backend already did and the OptiX 6.5 path never had.
- Added a camera self-test that compares a pixel value against a quantity known independently of Helios, which is what let both defects above survive from v1.3.64: every pre-existing camera test asserts only on the shape of the output (pixel data exists, has the right size, printed no error), so a camera rendering the correct image multiplied by a constant passed all of them. A single isolated blackbody patch with no other geometry and no sources has no inter-primitive scattering, so a pinhole camera with manual exposure — which bypasses the auto-exposure gain — must read exactly the Stefan-Boltzmann radiance `sigma*T^4/pi`. The same camera is rendered three times and every run is checked against the analytic value rather than against run 1, so neither a backend that doubles on repeat renders nor one that doubles on every render can pass.

## Weber-Penn Tree
- The `getTrunkUUIDs()`, `getBranchUUIDs()`, `getLeafUUIDs()`, and `getAllUUIDs()` getters now prune UUIDs of primitives that have since been deleted from the Context before returning, via `cleanDeletedUUIDs()`. The plug-in caches the UUIDs it creates at build time and never learned about deletions made directly through the Context, so deleting tree geometry left the getters handing back dangling UUIDs — and since `getAllUUIDs()` is typically passed straight to another plug-in, that surfaced as a `does not exist in the Context` error from a call site far from the deletion.
- A `<LeafAngleDist>` tag whose probability density does not integrate to 1 is now rejected with an error from `loadXML()` instead of being discarded in favor of the default leaf placement. The old behavior printed a warning and then built the tree anyway with branch-relative leaf orientations, so a user who mistyped or forgot to normalize their distribution got a tree that silently ignored it. The error message reports what the given values integrate to, what they must sum to for the number of inclination classes provided, and the factor to divide by to normalize them. The (commented-out) almond distribution shipped in `WeberPennTreeLibrary.xml` integrated to 0.9982 and has been renormalized so that it no longer trips the check if uncommented.
- Fixed first-level branches being attached at the wrong length whenever exactly one branch is placed per trunk segment (i.e. `nBranches[1]` equal to `nCurveRes[0]`). The offset of each branch along the trunk divided by `stems_per_segment-1`, which is a division by zero in that case; the resulting infinity made the position ratio passed down into `recursiveBranch()` negative infinity, which was then clamped to 0, so every branch was built at the length the shape function gives at the very base of the crown rather than at its true height. No NaN ever reached the geometry, which is why the tree still looked plausible. The divisor is now `stems_per_segment`, matching the fraction already used to place the branch's attachment point on the trunk.
- Tree parameters are now validated wherever they enter the plug-in — both when a library is read by `loadXML()` and when `setTreeParameters()` is called — instead of being used as given. The geometry routines index the per-level parameter arrays by recursion level and divide by several of the parameters, so an out-of-range set produced a division by zero, a bare `std::out_of_range` from deep inside the recursion, or a silently empty or degenerate tree with no diagnostic at all: `nCurveRes` of 0 built a tree with no primitives, and `Levels` of 4 indexed one past the fixed four-entry arrays and built a tree with no leaves. The check requires `Levels` between 1 and 3, every per-level array to hold at least `Levels+1` entries, `nCurveRes` of at least 1 and non-negative `nBranches` at every level, positive `Scale`, `nLength[0]`, `LeafScale` and `LeafScaleX`, and `BaseSize` in [0,1), and it names the offending parameter and its value. `setTreeParameters()` validates before storing, so a rejected set does not overwrite the library entry. Relatedly, `recursiveBranch()` no longer silently remaps a recursion level that is past the end of the parameter arrays onto `Levels-1`, and `getAllUUIDs()` now bounds-checks the trunk and branch containers it indexes rather than only the leaf container.

## Photosynthesis
- The empirical model now applies the temperature response function `f_T` that its documentation has always specified. `evaluateEmpiricalModel()` computed the light response `f_L` and the CO<sub>2</sub> response `f_C` but never evaluated `f_T` at all, so assimilation was `Asat*fL*fC - Rd` and the only temperature dependence in the model came through the respiration term. The `Tmin`, `Topt`, `Tref` and `q` coefficients of `EmpiricalModelCoefficients` were therefore settable, serialized to material data, and completely inert — a leaf at 5 °C and a leaf at 45 °C returned the same gross assimilation rate. `f_T` is clamped to zero at or below `Tmin` and above the upper temperature at which its second factor changes sign, so it never goes negative, and coefficients that make the reference denominator zero (`Tref <= Tmin`, or `(1+q)*Topt - Tmin - q*Tref == 0`) are now rejected with an error rather than producing an infinite or NaN assimilation rate. That coefficient check is made before the `TL <= Tmin` early return rather than after it: the coefficients are a property of the set and not of the current leaf temperature, so validating afterwards skipped the check entirely on every timestep where the leaf sat at or below `Tmin` and returned a well-formed `A = -Rd`, hiding an invalid configuration for part of a diurnal or seasonal run and surfacing it only once the leaf warmed up.
- `setModelCoefficients()` now serializes the TPU and light-response-curvature `theta` temperature responses to material data, and `getCoefficientsForPrimitive_Farquhar()` reconstructs them. Both were omitted from the material round-trip, so a material saved with TPU limitation enabled or with a non-rectangular-hyperbola light response came back with those parameters reset to the struct defaults, silently changing the modeled rates. The `TPU_flag` restore was also moved to after the `setTPU()` call, since `setTPU()` enables the flag as a side effect and would otherwise overwrite a deserialized value of 0. Both new label groups are optional on read, so materials written by earlier versions still load (with the struct defaults for these two parameters).
- The Farquhar species library values for Almond, Walnut and Pistachio now match the parameters published in the plug-in documentation, and Prune's `Rd25` was corrected from 1.56 to 1.65. The shipped values had diverged substantially from the documented table — Almond, for instance, used `Vcmax25` = 105.9 against a documented 72.6 — so `getFarquharCoefficientsFromLibrary()` returned a different parameter set than the one a user reading the documentation expected. The three re-fitted species now use the peaked temperature response with TPU limitation as documented. A self-test checks every library species against the documented table so the two cannot drift apart again.
- A four-argument peaked temperature response constructed with `dHd <= dHa` is now rejected with an error. The peaked Arrhenius form evaluates `ln(dHd/dHa - 1)`, which is undefined in that case, so the response returned NaN and propagated it into `net_photosynthesis` with no diagnostic. The three-argument setters are unaffected, as they default `dHd` to `10*dHa`.
- Calling `setVcmax()`, `setJmax()`, `setRd()` or `setQuantumEfficiency_alpha()` now resets the corresponding deprecated public scalar field (`Vcmax`, `Jmax`, `Rd`, `alpha`) to its `-1` sentinel. Those fields are still honored when assigned directly, and a value greater than zero selects the legacy non-peaked Arrhenius path in preference to the temperature-response object — so a struct that had one assigned directly and was then updated through the setter kept using the stale legacy value, and the two representations disagreed about which number the model actually used. The setter is now always authoritative.

## Stomatal Conductance
- The Bailey (`BB`) model is now coupled to the boundary layer in the same way as the other models. It previously used the air-to-cavity vapor pressure deficit directly instead of solving the water vapor flux balance at the leaf surface for `Ds`, so it was the only model in the plug-in that did not respond to the boundary-layer conductance at all. It also never applied the soil moisture factor `beta`, making it the only model that ignored `beta_soil` primitive data. `run()` now solves for the surface vapor pressure with `fzero()` as the BMF model does, and the guard-cell relation — which is implicit in `gs` but linear in it — is solved in closed form by the new `evaluate_BBconductance()` rather than by a second nested iteration. The model theory and the newly required `xylem_water_potential` and `radiation_flux_PAR` primitive data are now documented.
- Non-physical inputs to `run()` now raise an error instead of being silently clipped or propagated. A negative boundary-layer conductance was clipped to zero with a warning, which then divided by zero in the surface CO<sub>2</sub> balance; it is now rejected, as are a non-positive ambient CO<sub>2</sub> concentration, a surface CO<sub>2</sub> concentration that evaluates non-positive (which flips the sign of `gs` in all three `A`-based models, and happens when the assimilation rate is too large to be supplied through the given boundary-layer conductance), and `Cs <= Gamma` in the Ball-Berry-Leuning model, which sits on that model's pole. Note that a negative `A` from dark respiration legitimately gives `Cs > Ca` and remains valid.
- A boundary-layer conductance of exactly zero — which the BLConductance plug-in produces for zero wind speed or a zero-size primitive — is now handled as the physical limit it represents rather than dividing by zero: no vapor or CO<sub>2</sub> can be exchanged with the air outside the boundary layer, so the steady-state conductance is taken to be zero and a warning is issued.
- `setDynamicTimeConstants()` now rejects a time constant that is zero, negative or non-finite. `tau` appears in the denominator of the forward Euler update, so zero gave a non-finite conductance and a negative value inverted the relaxation so that stomata diverged away from the steady-state value.
- Added a deleted `run(std::initializer_list<uint>)` overload so that `run({UUID})` fails to compile rather than converting the braced integer to a float and being silently interpreted as `run(dt)` — a timestep — instead of as a single-primitive UUID list.
- `optionalOutputPrimitiveData()` no longer appends a duplicate entry when called twice with the same label, and the Ball-Berry-Leuning missing-`Gamma_CO2` warning now reports the count of primitives missing Gamma rather than the count missing `net_photosynthesis`.

## Parameter Optimization
- An exception thrown by a user's objective, gradient or constraint function during an L-BFGS, BOBYQA or SLSQP run is no longer discarded. All three algorithms ended their catch chains with `catch (const std::exception &e)`, which folded the error into a `result_message` string that is only ever printed inside an `if (print_progress)` block — and `print_progress` defaults to `false`. Execution then fell through to build a `Result` from `optimal_params` and `optimal_value`, which were seeded with the initial parameters and `0.0`, so a failed optimization returned a fitness of exactly zero: for a minimization, the one value most likely to be read as perfect convergence. An objective that failed on bad input, a failed sub-simulation or an unopenable file therefore produced silently wrong scientific output with no indication anything had gone wrong. This was specific to the three NLopt-backed algorithms; Adam, GA and CMA-ES have no catch blocks and always propagated.
- NLopt's own configuration and internal failures are now converted to `helios_runtime_error` instead of escaping as whatever the library happened to throw. `nlopt-in.hpp`'s `mythrow()` maps `NLOPT_INVALID_ARGS` to `std::invalid_argument` and `NLOPT_OUT_OF_MEMORY` to `std::bad_alloc`, and the `nlopt::opt` constructor throws `std::bad_alloc` directly — so a genuine failure could surface as a `std::logic_error`, which slips past a caller catching `std::runtime_error` as the rest of Helios does, carrying a message that names NLopt rather than anything the caller can act on. This affected not just `optimize()` but every setup call, all of which sat outside the try block: the constructor, the bound and tolerance setters, and SLSQP's constraint registration. Exceptions originating in user code are deliberately not translated, since those are captured in the callbacks and rethrown verbatim.
- SLSQP now validates its constraints up front rather than letting malformed ones reach NLopt. `Constraint` is an aggregate whose fields the user assigns directly, and none of them were checked anywhere in the plug-in. A negative `tolerance` was caught only by NLopt, as `std::invalid_argument`, reported far from the offending field and identifying no constraint index. A NaN `tolerance` was not caught at all — NLopt tests only `tol < 0`, and a NaN comparison is false — so the optimization ran to completion against a corrupt feasibility test and returned a plausible-looking result. An unset `function` or `gradient`, which is simply a default-constructed `Constraint` that the user forgot to finish populating, raised `std::bad_function_call` from inside a callback; like `std::invalid_argument`, that derives from `std::exception` but not `std::runtime_error`, so it escaped a caller following the convention used everywhere else in Helios. All four are now rejected before the optimizer is configured, naming the constraint's index. A tolerance of exactly zero remains valid and means exact satisfaction.
- The `catch (const GradientValidationError &)` clauses in `runLBFGS()` and `runSLSQP()` were dead code for the case they appeared to handle — a validation error raised inside a callback was swallowed by NLopt's `catch (...)` long before reaching them, which is why the eager pre-validation before the optimization loop exists. They have been removed; the eager check still covers the missing-gradient-key case. A `nlopt::forced_stop` handler was added to BOBYQA and SLSQP, not as a user-facing cancellation feature (nothing in the plug-in calls `force_stop()`) but as the path by which an exception captured from user code now surfaces.
- Existing tests could not catch any of this: every assertion in the suite used an objective that always succeeds, so no test ever entered the swallowing branch. Five new regression tests cover an objective that throws under each of the three algorithms, plus a gradient and a constraint function that throw, and each asserts on the propagated message rather than only its type — an assertion on type alone would also pass against the weaker fix that lets NLopt's own generic error escape. The gradient test deliberately succeeds on its first call, because L-BFGS evaluates the gradient once before entering the optimization loop and a gradient that always threw would propagate even on the unfixed code, proving nothing.
- Added the CMake option `HELIOS_NLOPT_LUKSAN` (default `ON`, so no existing build changes) to exclude NLopt's LGPL-2.1 Luksan solvers. NLopt is otherwise MIT, and per its own `COPYING` the compiled library carries the conjunction of its components' licenses, so a default build is effectively LGPL; `src/algs/luksan/COPYRIGHT` additionally carries an ACM notice restricting redistribution of some subroutines. Building with `-DHELIOS_NLOPT_LUKSAN=OFF` compiles none of those sources — verified empirically, with 104 Luksan symbols in the default `libnlopt.a` and none in the MIT build — at the cost of L-BFGS, which is implemented entirely by that code. BOBYQA (MIT), SLSQP (BSD-3) and the four algorithms needing no NLopt are unaffected.
- L-BFGS availability is now a distinct compile-time flag, `HELIOS_HAVE_LBFGS`, since `HELIOS_HAVE_NLOPT` no longer implies it. Selecting L-BFGS without it raises an error naming the CMake option and suggesting Adam or BOBYQA, rather than reaching NLopt's dispatcher, which prints to stdout and returns `NLOPT_INVALID_ARGS` — a diagnostic that surfaced far from its cause and, before the exception fix above, was itself swallowed into the same silent zero-fitness result. Whether a *system-installed* NLopt includes the Luksan solvers cannot be detected, since the flag is private to NLopt's build and `nlopt.h` declares `NLOPT_LD_LBFGS` unconditionally regardless of what was compiled; the build assumes they are present, which is correct for every mainstream distribution, and `HELIOS_SYSTEM_NLOPT_HAS_LUKSAN=OFF` asserts otherwise.
- The no-NLopt fallbacks in `runLBFGS()`, `runBOBYQA()` and `runSLSQP()` now raise an error instead of writing to `std::cerr` and returning the objective evaluated at the initial point. That fabricated result was the same class of defect as the swallowed exceptions — a caller could not distinguish it from a converged optimization — and `std::cerr` is invisible under a test harness or a redirected log.

# [1.3.79] 2026-07-29

## Core
- Fixed `getObjectBoundingBox()` returning a degenerate box for an object made of a single primitive. The loop seeded `min_corner`/`max_corner` from the first primitive's `vertices.front()` and then `continue`d to the next primitive, so the remaining vertices of that first primitive were never compared against the seed — a one-patch tile object reported `min == max ==` its first vertex, and in the multi-object overload the first object's unique extremes were dropped (only the *first* primitive of the *first* object was affected, since the `p == 0 && o == 0` guard could match only once). The seed no longer skips its own primitive, primitives with no vertices are stepped over, and a call covering no primitives at all now fails fast rather than returning the caller's untouched output corners as if they were a valid box. The two pre-existing bounding-box self-tests could not detect this because both used a box object, whose six faces cover each other's extremes; verified by new single-primitive-object, first-object-in-list, and empty-request self-tests that fail on the unfixed code.
- Added `gpuRequiredByEnvironment()` and `requireGPUOrFail()`, the mirror image of the `HELIOS_NO_GPU` veto: setting `HELIOS_REQUIRE_GPU` makes a test that would skip for lack of a GPU fail instead. Because every GPU test skips gracefully when no device is found, a CI runner whose driver has died reports a green build having tested nothing at all — which is what happened to the Linux EC2 GPU runner starting in 1.3.78. A kernel upgrade from 6.14 to 6.17 left the NVIDIA DKMS module built only for the old kernel (`modprobe nvidia` reporting no such module, and driver 575.57.08 failing to rebuild against 6.17 on a removed DMA-BUF helper), so `nvidia-smi` could not reach the driver. The CUDA *toolkit* was untouched and still compiled, so the build succeeded while all 100 radiation GPU tests and the collision-detection GPU-path assertion silently skipped, and the job reported success. `requireGPUOrFail()` is inert unless the variable is set, so developer machines and the non-GPU CI runners keep skipping exactly as before, and it names the specific test that would have skipped rather than only reporting that some GPU was missing. Setting both `HELIOS_REQUIRE_GPU` and `HELIOS_NO_GPU` is contradictory (the veto guarantees the demanded GPU can never be found) and is reported as such rather than letting one silently win. Unlike the veto, which the backend probes consult on hot paths and therefore cache, this reads the environment on every call: it is invoked at most once per test case, where the cost is irrelevant and a live read keeps both branches reachable within a single test binary. Verified by new self-tests covering the unset, explicit `"0"`, set, and arbitrary-value cases, the caller's context string appearing in the failure, and the both-variables-set contradiction.
- `Location` now validates its fields, which `Date` and `Time` in the same header have always done and `Location` alone did not. Latitude must lie in [-90,90], longitude in [-180,180], the UTC offset in [-14,+12], and the altitude must be finite; every check is written in negated form so a NaN is rejected rather than passing as "not out of range". The UTC offset range is asymmetric because Helios counts the offset positive moving West, which inverts the real-world span of UTC-12 through UTC+14 (Kiribati keeps the latter) to +12 through -14. Validation lives in a new public `Location::validate()` called from both parameterized constructors, so `make_Location()` inherits it through the constructor rather than duplicating the checks as `make_Date()` does. `Context::setLocation()` calls `validate()` again on the way in, which is not redundant: `Location`'s fields are public, so a caller can hold a valid `Location`, assign nonsense to one member, and hand it straight back — which is precisely what the ISO-8601 branch of `loadTabularTimeseriesData()` does with `UTC_offset`, using a value read out of an external file that no constructor can intercept. A rejected `setLocation()` leaves the Context's location unchanged. Note that these constructors throw `std::runtime_error` directly rather than calling `helios_runtime_error()`: `helios_vector_types.h` is included by `global.h` before that function is declared, so it is not visible, and every other validating type in the header (`Date`, `Time`, `int2`, `vec3`, `RGBcolor`, ...) throws directly for the same reason. Verified by new self-tests covering each range boundary as valid, each field just outside its range as invalid, NaN and infinity in every field, the default constructor satisfying its own invariant, the offending value and field name appearing in the message, and the mutate-then-`setLocation()` path including the no-change-on-rejection guarantee — all 18 assertions fail without the validation.

## Radiation
- Fixed `runBand()` tracing against stale geometry when primitives were added to or deleted from the Context after a previous run, so calling `updateGeometry()` is no longer required at all in the common case. The `isgeometryinitialized` flag latched `true` on the first build and was never reset, so subsequent runs skipped the rebuild and the acceleration structure still held only the original primitives: newly added primitives silently received 0.0 flux on the Vulkan backend (whose `buildAccelerationStructure()` is a no-op), or the launch tripped the OptiX8 "No acceleration structure" guard when the first build covered an empty Context. The flag was also left uninitialized in the constructor, so it could read as `true` on a fresh model and suppress the initial build entirely. `runBand()` now calls the new `needsGeometryRebuild()`, which rebuilds when geometry has never been built or when the Context primitive count differs from the count recorded at the last build; the flag is initialized to `false`. A build made through the `updateGeometry(UUIDs)` overload that covers fewer primitives than the Context holds is latched as an explicit user-specified subset and is never auto-rebuilt, since rebuilding from the full Context would silently discard the requested subset (verified by new self-tests for the flag default, geometry auto-initialization without an explicit `updateGeometry()` call, tracing of a patch added after a first `runBand()`, and non-rebuild of an explicit subset). The OptiX8 backend's "No acceleration structure" errors now reference `updateGeometry()` rather than the internal `buildAccelerationStructure()`. Corrected the documentation's claim that the geometry is rebuilt whenever primitives are added or deleted: because the check compares primitive counts, it cannot see an in-place modification of existing primitives, nor a deletion and addition of equal numbers between runs, and `updateGeometry()` remains required in those cases.
- Fixed a SIGSEGV during `RadiationModel` construction on macOS runners where MoltenVK loads but cannot execute compute, and fixed the spurious "No compatible GPU backend found" that preceded it. Two independent defects: (1) `VulkanDevice::createInstance()` requested `VK_KHR_portability_enumeration` and set `VK_INSTANCE_CREATE_ENUMERATE_PORTABILITY_BIT_KHR` unconditionally under `__APPLE__` without ever querying `vkEnumerateInstanceExtensionProperties`, relying on the driver to reject an unsupported name. That extension is implemented by the *Vulkan loader*, not by MoltenVK — so whenever the build links `libMoltenVK.dylib` directly (which `plugins/radiation/CMakeLists.txt` does when no loader is found), every `vkCreateInstance()` call failed with `VK_ERROR_EXTENSION_NOT_PRESENT` and a perfectly usable driver was reported as absent. Instance extensions and layers are now enumerated first and only requested when supported: behind the loader the portability extension is still requested (MoltenVK's portability-subset device is hidden without it), and when linked directly it is skipped, which makes the instance create succeed and enumerate the physical device. The same query now gates the validation layer and `VK_EXT_debug_utils`, replacing the create-then-retry-without-validation dance, and the instance handle is explicitly reset to `VK_NULL_HANDLE` on failure so a driver that writes a non-null handle into a failed create cannot lead the destructor into `vkDestroyInstance()` on a handle that was never created. Enumeration alone is not sufficient, because the loader and the ICD can disagree about which instance extensions exist and the disagreement is only observable by trying: the macOS loader advertises `VK_KHR_portability_enumeration` (it implements the extension itself) but MoltenVK rejects the name once it is forwarded to the driver. Since every extension requested for headless compute is optional, a create that fails with `VK_ERROR_EXTENSION_NOT_PRESENT` or `VK_ERROR_LAYER_NOT_PRESENT` is now retried once with no optional extensions or layers at all rather than reporting a usable driver as missing; if that retry also fails, the error names both result codes so neither failure is swallowed. (2) `RayTracingBackend::create("auto")` re-probed on every call and each probe ran a full `vkCreateInstance`/`vkDestroyInstance` cycle (plus a logical device and a compute dispatch when the instance was created), so every `RadiationModel` construction and every GPU availability check churned the driver — the same failure mode the test suite's shared-device singleton already worked around for NVIDIA loaders, which start returning `VK_ERROR_INCOMPATIBLE_DRIVER` after roughly 25 cycles. `OptiX8Backend::probe()`, `OptiX6Backend::probe()`, and `VulkanComputeBackend::probe()` now compute their result once per process and cache it, so a process performs at most one driver initialization; the accepted trade-off is that a transient failure is latched until the process restarts. A new `VulkanDevice::getInitializationAttemptCount()` diagnostic makes the churn observable, and a new self-test asserts that 25 consecutive probes produce at most one initialization — it fails on the unfixed code, which records 27. Two further self-tests cover the acceptance path: 25 consecutive `RadiationModel` constructions against an unusable driver must produce 25 clean `helios_runtime_error` throws and no crash, and the same loop must hold in a forked child (the macOS harness forks per test, and Metal is not fork-safe — with the probe cached the child answers from inherited state without re-entering the driver). Verified against a genuinely broken driver by running the suite with the Vulkan ICD forced absent.
- Made `HELIOS_NO_GPU` a real veto across the whole radiation backend layer rather than a `RadiationModel::isGPUBackendAvailable()`-only flag. Every backend `probe()` now consults the new `gpuBackendsDisabledByEnvironment()`, so setting the variable makes a GPU-equipped machine behave exactly like one with no compatible hardware: `probeAnyGPUBackend()` returns false and `RayTracingBackend::create("auto")` throws with a message naming the environment variable instead of listing driver troubleshooting steps that do not apply. Previously the variable suppressed the availability *query* while `create("auto")` still probed and happily built a backend, so the reported availability could diverge from the path actually taken; `isGPUBackendAvailable()` now simply forwards to `probeAnyGPUBackend()` so there is a single source of truth. Explicitly requesting a backend by name (e.g. `create("vulkan_compute")`) still bypasses the veto.
- Fixed `writeCameraImage()` and `autoCalibrateCameraImage()` throwing a raw `std::out_of_range` ("invalid map<K, T> key") for a camera that exists but has never been rendered. Both guarded on `band_labels`, which is populated when the camera is *created* by `addRadiationCamera()`, and then indexed `pixel_data`, which is populated only when the camera is *rendered* by `runBand()` — so a camera added after the last `runBand()` call, or whose bands were never dispatched, passed the guard with no image data behind it. Both now check `pixel_data` itself and report which camera and band needs a `runBand()` call, `writeCameraImage()` by skipping the write as it already does for a missing camera or band and `autoCalibrateCameraImage()` by failing fast as it already does for a missing band. `writeNormCameraImage()`, which had no camera-existence check at all, now performs the same check as its siblings rather than letting `cameras.at()` throw. Separately, `updateCameraParameters()` left the per-pixel buffers (`pixel_data`, `pixel_label_UUID`, `pixel_depth`, and the corresponding camera global data) at their previous size when the resolution changed, while every reader indexes them using the camera's *current* resolution — so a resolution change followed by an image write read past the end of the buffer; the stale render is now discarded on a resolution change (leaving the camera reporting as not-yet-rendered, which callers already handle) and `writeCameraImage()` additionally rejects pixel data whose size does not match the current resolution. Non-resolution parameter changes still leave an existing render intact. Verified by new self-tests for the unrendered-camera, never-dispatched-band, nonexistent-camera, resolution-change-discards, and non-resolution-change-preserves cases, all of which fail on the unfixed code.
- Fixed `RadiationModelTestHelper::isGPUAvailable()` reporting no GPU whenever the shared Vulkan test device failed to initialize, even on builds where an OptiX backend is also compiled in and `createWithSharedDevice()` would return an OptiX model without ever touching the shared Vulkan device. On such a build — the configuration the Linux EC2 GPU runner uses — a broken Vulkan installation alone was enough to skip every radiation GPU test on a machine with a perfectly healthy NVIDIA GPU. The Vulkan health check is now applied only on builds where `createWithSharedDevice()` actually hands out a Vulkan backend, mirroring that function's own backend selection, which restores the behavior the docstring always claimed ("always true for OptiX, Vulkan-dependent otherwise").
- Every self-test that constructs a `RadiationModel` is now declared `GPU_TEST_CASE`, including those whose subject is entirely CPU-side (the `isgeometryinitialized` default, and the unrendered-camera and nonexistent-camera guards in `writeCameraImage()`/`writeNormCameraImage()`): reaching the behavior under test needs no ray tracing, but the constructor calls `RayTracingBackend::create("auto")`, which throws `No compatible GPU backend found` on any runner without a usable device, so a plain `DOCTEST_TEST_CASE` passes on a GPU-equipped development machine and fails at construction — before a single assertion runs — on the non-GPU runners. The camera tests build through `RadiationModelTestHelper::createWithSharedDevice()` rather than the plain constructor, matching the dominant pattern in the file and avoiding the per-model Vulkan device churn the shared-device singleton exists to prevent. The `GPU_TEST_CASE` skip path now calls `helios::requireGPUOrFail()` first, so the skip becomes a failure on a runner dedicated to GPU coverage.
- Fixed `updateGeometry()` throwing `ERROR (OptiX8Backend::buildAccelerationStructure): No geometry uploaded. Call updateGeometry() first.` on the OptiX8 backend whenever it was called while the Context held no primitives. `buildAccelerationStructure()` rejected a zero primitive count, but `updateGeometry()` is its only caller, so the advice to call `updateGeometry()` was emitted from inside the very function it was asking for. The guard was also the only one of its kind: `OptiX6Backend::buildAccelerationStructure()` sets primitive counts of zero without complaint, `VulkanComputeBackend::buildAccelerationStructure()` is a no-op, and `buildGAS()` — the function immediately below the guard — already resets `gas_handle` to 0 and returns early for zero primitives, so the empty build was supported everywhere except at the point that refused to attempt it. Removing the check restores cross-backend parity and makes the sequence introduced with `needsGeometryRebuild()` work on OptiX8: build over an empty Context, add primitives, then call `runBand()`, which notices the changed Context primitive count and rebuilds before tracing. Nothing is silently permitted as a result — the four launch entry points (`launchDirectRays()`, `launchDiffuseRays()`, `launchCameraRays()`, `launchPixelLabelRays()`) each already refuse a `gas_handle` of 0 with a message that correctly tells the caller to add geometry and then call `updateGeometry()`, which is the point at which tracing against an empty scene actually becomes an error. This was caught by the existing "RadiationModel Multi-Band Stale Backend Geometry" self-test on a CUDA runner; that test cannot fail on the Vulkan backend, where the rejected call is a no-op, which is why it went unnoticed on non-CUDA development machines.
- Fixed the EXIF `OffsetTime` tag being written as a silently truncated string when the Context's UTC offset falls outside the range of real time zones, which also produced a `-Wformat-truncation` warning on the Linux GCC build. `formatStandardOffset()` formatted the sign, hours, and minutes into a `char[8]` with `snprintf()` — exactly the size of `+HH:MM` and its terminator, correct for every real offset, but `Location::UTC_offset` is a plain `float` that nothing validates, so an offset of, say, 100 hours was truncated into `-100:0` and embedded in the image as if it were a valid tag. GCC flagged the call because value-range propagation can bound the hour field only by `INT_MAX`, making the warning a true report of the malformed-input case rather than a false positive. The offset is now validated against `[-14,+12]` in Helios's +West convention (i.e. UTC-12 through UTC+14, covering every zone in use), and an out-of-range or NaN value fails fast naming the offending value and `Context::setLocation()` instead of writing a corrupt tag; the formatting itself moved to `std::ostringstream`, matching the neighboring `formatExifDateTime()` and removing the fixed buffer the warning was about. Verified by a new self-test asserting that a fractional zone East of UTC (Helios -5.75, i.e. UTC+5:45) reaches the JPEG as `+05:45`. With `Location` validation now in place (see Core, above), a malformed offset can no longer reach the radiation plugin at all, so the check in `formatStandardOffset()` is retained only as a backstop against a future path that sets the Context's location without passing through `Location`'s constructors or `Context::setLocation()`; its regression coverage lives in the core `Location` tests rather than here, since the throw is no longer reachable through `writeCameraImage()`.

## Plant Architecture
- Fixed `advanceTime()` throwing `ERROR (Tube::setTubeRadii): Number of radii in input vector must match number of tube nodes.` on any plant restored with `readPlantStructureXML()`, which made the save/reload/continue-growing workflow impossible. `Shoot::shoot_internode_vertices`/`shoot_internode_radii` store one inner vector per phytomer under a vertex-sharing convention set by the `Phytomer` constructor: the first phytomer on a shoot holds all `Ndiv+1` nodes, while every later phytomer omits its node 0 because that node is the previous phytomer's last node, so a shoot of `P` phytomers flattens to exactly `(Ndiv+1) + (P-1)*Ndiv` nodes — the node count of the internode `Tube` that `Shoot::updateShootNodes()` pushes the flattened arrays into. The XML writer already honored this convention, but the reader reconstructed `Ndiv+1` vertices for *every* phytomer and seeded each one with the previous phytomer's last vertex, duplicating each shared node; both flattened arrays came out `P-1` entries too long while the `Tube` (built through the normal growth API during the restore) had the correct count, so the next `setTubeRadii()` failed the size check. The reader now mirrors the constructor's convention and drops the leading shared node for phytomers after the first. This also closes two latent defects on the same data: `Phytomer::setInternodeLengthScaleFraction()` differenced the duplicated node against its own twin and divided by the resulting zero-magnitude axis, writing NaN into every downstream vertex of the shoot (reachable as soon as a restored plant is elongated with a scale factor below 1), and `Phytomer::getInternodeNodePositions()` prepended a second copy of the shared node, giving a zero-length leading segment that makes `interpolateTube()` return NaN at fraction 0. `readPlantStructureXML()` additionally now applies the saved `<internode_length_segments>` (to the plant's shoot-type snapshot as well as the local parameters, since `addBaseStemShoot()`/`addChildShoot()` re-read the snapshot and ignore caller-modified parameters) and the saved `<internode_length_max>`, both of which were parsed and discarded, and calls `updateShootNodes()` once per restored plant so the Context tube geometry reflects the reconstructed geometry rather than the library-parameter geometry the constructor built — previously a restored plant rendered the wrong shape until the first `advanceTime()`. The dead backward-compatibility branch that assigned `<internode_vertices>`/`<internode_radii>` was removed (unreachable, since the segment count defaults to 1 and those tags are no longer written) along with their now-unused parsing, and a zero `<internode_length_segments>` now fails fast instead of dividing by zero. Verified by a new self-test that round-trips a bean plant and asserts, before growth, that each shoot's flattened node/radius counts equal its `Tube` node count, that no phytomer's first node duplicates the previous phytomer's last, and that the Context tube nodes match the reconstructed vertices; the test fails on the unfixed code. Note that phenological thresholds remain absent from the XML schema, so a restored plant keeps the `PlantInstance` defaults where `dd_to_dormancy_break + dd_to_dormancy == 0`, which satisfies the dormancy check on the first `advanceTime()` step and drops the plant's leaves — a separate pre-existing gap.
- Fixed `pruneGroundCollisions()` leaving a freed object ID in `Shoot::internode_tube_objID`. When a shoot's internode geometry dipped below the plane set by `enableGroundClipping()`, the tube object was deleted from the Context but the field kept the now-dangling ID, so anything reading it directly addressed a deleted object (a clean `helios_runtime_error` in a debug build, but an opaque `std::out_of_range` from `std::map::at` in a release build, which is the default). The ID is now reset to the sentinel — exposed as the named constant `Shoot::no_internode_tube_objID` rather than a bare `4294967294` literal — immediately after the delete, so the dangling ID never exists in the first place; the existing `doesObjectExist()` guards in `getShootInternodeObjectIDs()`, `getPlantInternodeObjectIDs()`, and `getAllPlantObjectIDs()` are retained as a backstop (verified by a new self-test that drives a plant into ground clipping and asserts every shoot either has a live tube object or holds the sentinel, which fails on the unfixed code). The other organ getters (leaves, petioles, peduncles, flowers, fruit) were audited and need no such guard: those ID containers are cleared in lockstep with the geometry deletion (`Phytomer::removeLeaf()` clears `leaf_objIDs` and `leaf_bases`; `setFloralBudState()` resizes the inflorescence and peduncle vectors), which a second new self-test pins in place.
- Made the leaf object-ID/attachment-base pairing in `setPlantLeafAngleDistribution()` structurally safe. The implementation zipped the results of two independent traversals, `getPlantLeafObjectIDs()` and `getPlantLeafBases()`, index-for-index and rotated each leaf about `bases[i]` — an invariant guarded only by an `assert` that compiles out in release builds. Had either getter ever started filtering its output, every leaf after the first dropped one would have been silently rotated about a different leaf's base point rather than failing loudly. Both are now gathered in a single traversal by the new private `getPlantLeafObjectIDsAndBases()`, so the two can never desynchronize; the public getters are unchanged. Also guarded an unchecked `leaf_bases.front()` in `getPlantLeafBases()` that was undefined behavior for a phytomer whose leaves had been removed.
- Fixed `Phytomer::build_context_geometry_petiole` and `build_context_geometry_peduncle` never being assigned. The `Phytomer` constructor and `updateInflorescence()` declared locals that shadowed the members of the same name, so the locals governed whether geometry was *built* while the permanently-`true` members governed whether it was *deleted* and *transformed* — meaning `disablePetioleContextBuild()`/`disablePeduncleContextBuild()` were not honored on those paths. The members are now assigned directly. Currently self-cancelling (a disabled build leaves the ID vectors empty, so the deletes were no-ops), but it would have become a live dangling-ID bug the moment either path started doing real work.
- Corrected the function name in three error messages that reported `getPlantInflorescenceObjectIDs`, a function that does not exist: `getPlantFlowerObjectIDs()`, `getPlantFruitObjectIDs()`, and `updateShootFruitCounts()`.

## Collision Detection
- The CPU/GPU equivalence test's GPU-path assertion, which skips when no usable CUDA device is present at runtime and lets the comparison run CPU-vs-CPU, now calls `helios::requireGPUOrFail()` first so that skip is a failure on a runner dedicated to GPU coverage.

## Project Builder
- `SKIP_IF_NO_GPU()` now calls `helios::requireGPUOrFail()` before skipping, for the same reason.

## Build System
- Added `run_tests.sh --nogpu` and `--requiregpu`, which export `HELIOS_NO_GPU=1` and `HELIOS_REQUIRE_GPU=1` respectively, so a GPU-equipped development machine can reproduce the non-GPU CI runners exactly, or a GPU-dedicated runner can be made to fail rather than skip. `--nogpu` was documented in `CLAUDE.md` in three places but had never been implemented — the script rejected it as an unknown option — so the one prescribed way to catch an unguarded GPU test locally did not exist; it is only faithful because this release makes `HELIOS_NO_GPU` a veto across the whole backend layer (previously the variable suppressed the availability query while `create("auto")` still built a backend). The two flags are mutually exclusive and the script rejects the combination rather than letting one win. `.gitignore` now covers `utilities/.scratch/`, the prescribed location for throwaway `--project-dir` debug builds.
- Added `utilities/lint_gpu_tests.sh`, which detects test cases that construct a `RadiationModel` without being declared `GPU_TEST_CASE`, and runs in the Linux workflow before the build so this class of failure is reported in seconds instead of after the full build-and-test cycle. Detection covers subclass probes that derive from `RadiationModel` to reach a protected member and so never name the type in a declaration of their own. A test that must genuinely run without a GPU — one asserting that construction against a broken driver throws cleanly, or reporting which backends are compiled in — is exempted with a `GPU-LINT-OK: <reason>` comment in its body; the three such tests are annotated.
- The Linux and Windows GPU workflows now verify the GPU before building (`nvidia-smi`, failing with an explanation that the CUDA toolkit can still compile in this state) and run the suite with `--requiregpu`. The first check catches a dead driver in seconds; the second catches a healthy driver that Helios still cannot use, which no hardware probe would reveal.

# [1.3.78] 2026-07-26

## Core
- Fixed three `writeXML()`/`loadXML()` corruptions of primitive/global data. `writeDataToXMLstream()` wrote `HELIOS_TYPE_INT4` data inside a `<data_int3>` opening tag closed by `</data_int4>`, producing malformed XML that failed to reload; the tag is now `<data_int4>`. The per-object primitive-data writer in `writeXML()` emitted the elements of array-valued and multi-component data (`float`/`double`/`uint`/`int`/`vec2`–`vec4`/`int2`–`int4`/`string`) with no delimiter between consecutive values, silently concatenating them into unparseable numbers on reload; a trailing space now separates every element. And reloading a file whose `<polymesh>` object ID was already present in the target Context remapped `objID` to a fresh Context ID *before* using it to key `object_prim_UUIDs`, throwing `std::out_of_range`; the remap is removed (the Context object ID is assigned by `addPolymeshObject()`), and a `<polymesh>` block referencing no primitives now fails fast with a clear error instead (verified by new int4/vector-data and polymesh-reload round-trip self-tests).
- Fixed `CompoundObject::rotate()` rotating objects about the z-axis in the opposite direction to `rotatePrimitive()` and to the `vec3`-axis `rotateObject()` overload: the "z" branch alone negated the rotation angle. The negation is removed so all three rotation paths share one handedness (verified by a new z-axis rotation-consistency self-test); callers that were compensating for the flipped azimuth should be corrected.
- Fixed non-z-axis rotations being silently applied to voxels despite the "Voxels can only be rotated about the z-axis" warning. The three string/`vec3`-axis batch `rotatePrimitive()` overloads warned but fell through and applied the transform anyway (a missing `continue`), and `Voxel::rotate()` ignored the requested axis entirely and always rotated about z; both now skip the rotation for a non-z axis (and `Voxel::rotate()` fails fast on an axis string other than x/y/z), while z-axis rotations are still applied (verified by a new voxel rotation-restriction self-test).
- Fixed the color overloads of `addDisk()`/`addDiskObject()` leaving the first triangle of each outer disk ring (`Ndivs.y >= 2`) at the world origin. Each ring iteration adds two triangles but only the last was rotated/translated into place; the transform is now applied to every triangle added in the iteration (verified by a new multi-ring disk self-test).
- Fixed `getDomainBoundingBox()` (over an explicit UUID list) failing to expand the upper bound of an axis when the same vertex set a new lower bound, because the min and max tests were chained with `else if`; they are now independent `if`s.
- Fixed `addTimeseriesData()` terminating with an "unknown reason" runtime error when inserting a point at a date/time already present in the series. The duplicate check was buried in the interior-insertion loop (which never runs for a duplicate matching the first/last point) and used `continue` in a context that fell through to the error path; it now checks the whole sorted series up front and warns-and-skips the duplicate.
- Fixed several `Context` data operations mishandling non-`float` types: `aggregatePrimitiveDataProduct()` had the initialize-vs-accumulate branches inverted for every type except `float` (so `double`/`int`/`uint`/`vec2`–`vec4`/`int2`–`int4` products were formed from a zero/garbage seed or overwritten to the last value); the all-primitives `duplicatePrimitiveData()` overload was missing the `INT4` branch (registering the copied label's type without copying its value, and now failing fast on any other unsupported type); and `calculatePrimitiveDataAreaWeightedMean()` counted a NaN-area primitive into the running sums (contradicting its own "excluded from calculations" warning) and left the output unassigned when a NaN was seen — the NaN primitive is now `continue`d over and the warning decoupled from the empty-set case (verified by new non-float-product, `int4`-duplicate, and NaN-area self-tests).
- Fixed textured primitives written with the v3 `<material>` XML format losing their texture `(u,v)` coordinates across a `writeXML()`/`loadXML()` round-trip. The material-format read branches in `loadXML()` create the patch/triangle without UVs, so the UVs parsed from the file were dropped on load; `loadXML()` now re-applies them with `setTextureUV()` after the primitive is created. Also made `writeXML()` emit primitives in ascending UUID order (rather than the nondeterministic order of the underlying `unordered_map`) so the output is deterministic and a compound object's sub-primitives — created with contiguous ascending UUIDs — keep their relative order (e.g. the row-major layout of tile sub-patches) across a round-trip; `CompoundObject::deleteChildPrimitive()` was correspondingly changed from swap-and-pop to an order-preserving `erase()` so a deletion leaves the remaining sub-primitive UUIDs sorted (the linear `find()` it already performs makes this no more than the existing O(n), verified by new texture-UV-preservation and post-deletion sub-primitive-ordering round-trip self-tests).

## Collision Detection
- Fixed `buildBVH()` over a caller-specified UUID subset silently widening back to all Context geometry on the next automatic rebuild. Because this plugin never clears the Context dirty flags, every primitive outside the requested subset stayed flagged dirty; `ensureBVHCurrent()` read that as "geometry changed" and rebuilt over `context->getAllUUIDs()`, so a ray could return a primitive the caller had explicitly excluded. The build now records whether it was restricted and which primitives that subset deliberately left out (`bvh_geometry_restricted`/`bvh_excluded_geometry`), and an automatic rebuild carries the exclusion set forward — still absorbing primitives added to the Context afterward, still dropping deleted ones, but never resurrecting an excluded primitive; `markBVHDirty()` clears the restriction so a subsequent unrestricted `rebuildBVH()` rebuilds over everything, and `isBVHValid()` no longer counts a deliberately-excluded primitive's absence as staleness (verified by new restricted-survives-rebuild and unrestricted-absorbs-new-geometry self-tests).
- Fixed the BVH failing to rebuild when an existing primitive was moved, rotated, or scaled in place. Such a primitive keeps its UUID and its stale build-time entry in `primitive_aabbs_cache`, so `buildBVH()`'s cache-refresh test (which consulted only the never-populated `dirty_primitive_cache`) reused the old bounding box and the BVH kept bounding the geometry's former position; `isBVHValid()` likewise compared only UUID sets and reported a moved-geometry BVH as valid. `buildBVH()` now also refreshes any cache entry the Context reports dirty via `getDirtyUUIDs()`, and `isBVHValid()` compares each cached build-time AABB against the primitive's current bounding box so an in-place move is detected directly (verified by a new moved-geometry-reported-stale self-test).
- Fixed `CollisionDetection` being implicitly copyable despite owning eleven raw CUDA device pointers that its destructor frees. The class declared no copy or move operations, so the compiler-generated ones did a memberwise pointer copy: copy-construction left two objects holding the same device pointers with `gpu_memory_allocated` true, so the second destructor double-freed them, while copy-assignment overwrote the target's live pointers and cleared its allocation flag, orphaning those device buffers behind `freeGPUMemory()`'s `if (!gpu_memory_allocated) return;` early exit. All four operations are now explicitly `= delete`d, so a copy is a compile-time error rather than a runtime double-free — hold instances by pointer or reference, as the LiDAR and plant architecture plugins already do (verified by a new non-copyable-device-ownership self-test).
- Fixed the voxel ray-path-length GPU fallback leaving the resident scene buffers allocated for the object's remaining lifetime. On `calculateVoxelRayPathLengths_GPU()` failure the fallback cleared `gpu_acceleration_enabled` directly instead of calling `disableGPUAcceleration()`, so the device-side BVH, geometry, mask, and UV buffers were never released, and the now-false flag also wedged `transferBVHToGPU()` into its early return so GPU residency could never be restored. The fallback now routes through `disableGPUAcceleration()`, which owns both halves of that transition.
- Made `optimizeLayout()` fail fast via `helios_runtime_error()` instead of printing a warning and returning `0`. The function is unimplemented, and its documented return value is the post-optimization collision count, so a `0` return was indistinguishable from a genuine "optimization eliminated every collision" — and was silenced entirely by `disableMessages()`; it now throws a message directing callers to `findCollisions()` in the meantime (verified by a new fail-fast self-test). Also removed dead unused ray-tracing helpers (`countRayIntersections()`, `findNearestRayIntersection()`, and the never-called SIMD ray-AABB/BVH-traversal paths).

## Radiation
- Fixed two-sided emitting primitives double-counting their top face's scattered-direct energy onto their bottom face. In `runBand()` the two-sided branch deposited `flux_bottom += flux_top`, but `flux_top` already accumulates the top face's scattered direct radiation in addition to its emission, so the bottom face re-emitted the top face's reflected/scattered energy into the scene, violating energy conservation. The bottom face now emits only its own emission term (`flux_bottom += out_top`), matching the SIF branch above and the camera-scatter accumulator below (verified by a new self-test that a black sensor fully shadowed beneath a two-sided reflecting patch reads a source-independent flux — it jumped ~10x with the source on under the bug, and is now source-independent).
- Fixed the direct source-flux upload skipping the auto-generated SIF excitation bands when a regular band is dispatched with a SIF camera registered. The fill loop iterated `b < label.size()` but wrote into a per-source flux array sized and indexed by `Nbands_launch` (the full alphabetically-ordered launch set, into which `runBand()` piggybacks the `_SIF_exc_*` excitation bands); when `Nbands_launch > label.size()` the trailing excitation-band slots were left at zero, uploading zero direct flux for every excitation band, giving zero APAR and zero fluorescence. The loop now iterates the full `Nbands_launch` (verified by a new self-test that runs a regular band before the SIF bands and confirms the sensor receives nonzero SIF flux in both channels).
- Fixed the Vulkan BVH traversal shader silently pruning subtrees a ray actually passes through when the ray is axis-aligned. The slab test precomputed `1.0/ray_dir`, which is `±inf` for a zero direction component; when the ray origin lies exactly on a slab plane the `(plane − origin) * inf` term becomes `0*inf = NaN` and the `t_near <= t_far` comparison evaluates false, dropping the node — common with axis-aligned geometry (flat ground at z=0, horizontal leaves). A new `safe_inv_dir()` substitutes a large finite reciprocal for near-zero direction components (so `0*large = 0` keeps the term finite), applied in both `traverse_bvh()` and `traverse_cwbvh()`, mirroring the CUDA backend's `safeRayInvDir()` fix.
- Fixed the Vulkan radiation backend aborting a large scene with `VK_ERROR_DEVICE_LOST` on macOS/Metal, where the GPU execution watchdog kills a single command buffer that covers every primitive in one `vkCmdDispatch` (most exposed on diffuse launches, which trace `rays_per_primitive` hemisphere rays for every primitive). `launchDirectRays()` and `launchDiffuseRays()` now split the launch into batches of primitives sized by a fixed `max_rays_per_launch` ray budget (via the new `primitivesPerLaunchBatch()`), recording and submitting one command buffer per batch — mirroring the OptiX 6 backend's batching. The batching is numerically transparent (results accumulate into the same buffers via atomic adds and both ray-generation shaders already resolve their primitive from `launch_offset + batch index`); the budget is chosen to keep typical scenes in a low-batch regime (each batch adds ~0.6 ms of fixed record/submit/fence-wait overhead) while staying far below any launch size observed to trigger device loss (verified by a new self-test that a uniformly-lit tile of many patches receives uniform flux, so no batch is skipped or double-counted).
- Added a terrain-following overload `LiDARcloud::addGrid(center, size, ndiv, rotation, column_z_offsets)` that shifts each vertical voxel column in z by a per-`(x,y)`-column offset (row-major as `[j*ndiv.x + i]`, one value per column) so a grid can track an external terrain surface such as a DEM. The offset is applied as a pure vertical shift to the stored un-rotated lattice center (rotation is applied downstream) and is also recorded on each cell as its `ground_height`; the offsets vector is validated to have length `ndiv.x*ndiv.y` and fails fast otherwise. The original four-argument `addGrid()` now delegates to this overload with an empty offsets vector, which is byte-for-byte identical to the axis-regular grid built previously.
- Guarded the OpenMP thread-introspection calls (`omp_get_max_threads()`/`omp_get_thread_num()`) in the `syntheticScan()` hit-data-label collection with `#ifdef _OPENMP` so the plugin compiles when built without OpenMP (the parallel label-union step falls back to a single thread-local set), rather than failing to compile on the missing intrinsics.
- Made `LiDARcloud::getCellCenter()` and `getCellRotation()` report values in the public world frame and unit convention, rather than the internal lattice frame they previously leaked. For a grid created with a non-zero azimuthal rotation, `getCellCenter()` previously returned the raw un-rotated lattice center stored in `GridCell.center`, which did not lie in the same rotated world frame as the hit points, scan origins, and grid bounding box; it now rotates that center about the grid anchor (about +z) so the returned coordinate matches every other exposed coordinate (the un-rotated grid keeps a fast path). `getCellRotation()` now returns the rotation in degrees — matching the degrees expected by `addGrid()` — instead of the radians it was previously stored and returned in. The un-rotated lattice center and the radian rotation remain a load-bearing internal convention: the many hot paths that build an axis-aligned cell AABB and inverse-rotate the query point (`getContainingGridCell()`, `getGridBoundingBox()`, `calculateHitGridCell()`, `calculateLeafArea_inner()`, `calculateSyntheticLeafArea()`, `backfillLeavesAlphaMask()`) were repointed to two new private getters, `getCellCenterUnrotated()` and `getCellRotationRadians()`, so they read the stored values directly and are unaffected by the public-getter change. The grid wireframe (`addGridWireFrametoVisualizer()`) was also rewritten to rotate the eight box corners about the anchor so it lines up with the rotated voxels (verified by new rotated-grid center, anchor round-trip, degrees round-trip, wireframe-corner, and LAD rotation-invariance self-tests). Also corrected a copy-paste function name in `getCellSize()`'s out-of-range error message (it reported `getCellCenter`).
- Fixed `LiDARcloud::getGridBoundingBox()` returning an under-sized bounding box for an azimuthally-rotated grid. It rotated only the cell box's min and max corners and min/maxed over those two points, but rotating an axis-aligned box's two extreme corners does not bound the rotated box — for a 0.6 m cell at 30 degrees the chosen diagonal maps onto the y-extremes, leaving the reported x-extent 3.7x too small (and min/max swap outright past 90 degrees). Because `syntheticScan()` derives its ray cull from this box when `scan_grid_only` is set, the missing extent silently discarded most of the beams approaching a rotated voxel along the clipped axis, biasing the transmission ratio, path-length samples, and `Gtheta` that feed the LAD inversion. All eight corners are now rotated and enclosed, matching `addGridWireFrametoVisualizer()` (whose comment already incorrectly claimed the two agreed). Also corrected the strict guard in the LAD rotation-invariance self-test, whose voxel was a 0.6 m sub-volume of the 1 m leaf cube rather than the enclosure its own comment claimed, so it was measuring sub-volume sampling noise on top of the real defect; at the enclosing 1.5 x 1.5 x 1.2 m it now reports a rotation-invariant LAD and fails by 10x the tolerance if the eight-corner enclosure is reverted.
- Recorded per-band thermal-emission state so downstream plug-ins can identify which band governs longwave emission. `runBand()` now writes global data `emission_enabled_<band>` (`uint`, 1/0) for every radiation band from that band's `emissionFlag`, which the energy balance model reads to select the emitting band's emissivity.

## Energy Balance
- Fixed the surface-energy-balance solver writing an uninitialized temperature back to the primitive when the user-supplied initial `temperature` equaled the solver's hardcoded second initial guess of 400 K. The secant method seeds two initial guesses (`To[p]` and 400 K); when they coincide the two residuals are identical, the degenerate-case branch is taken on the first iteration, and the (previously uninitialized on both the CPU and GPU paths) result variable is written out as the surface temperature. The second guess is now offset when it collides with the first, and the result variable is initialized to the current best guess (verified by a new self-test that an initial temperature of 400 K yields the finite radiative-equilibrium temperature). Also replaced the NaN-only (`T != T`) writeback guard with an `std::isfinite()` check so an infinite result is likewise reset to the default temperature.
- Fixed the moisture-conductance term evaluating `0/0` (NaN latent flux) when the boundary-layer conductance `gH` is zero (e.g. zero wind) with a non-zero stomatal conductance and a stomatal sidedness of 0 or 1, which makes one denominator of the series-conductance expression vanish. The previous guard only zeroed the conductance when both `gH` and `gS` were zero; it now short-circuits to zero whenever either is zero (a zero boundary-layer or stomatal conductance means no vapor pathway) before evaluating the expression, on both the CPU and GPU paths (verified by a new self-test that `gH = 0` with a non-zero `gS` gives a finite, zero latent flux).
- Fixed thermal emission using an ambiguous or wrong emissivity when the energy balance ran over multiple radiation bands. The prior code overwrote a single per-primitive emissivity once per band, so the last band's `emissivity_<band>` silently won regardless of which band actually emits. It now uses the emissivity of the single band for which emission is enabled (read from the `emission_enabled_<band>` global data written by the RadiationModel), warning and using the first emission-enabled band if more than one emits; when no emission information is available (fluxes set manually without running the RadiationModel) it falls back to the first band that defines an emissivity, warning if more than one does (verified by new single-band, multiple-emission-band, and manual-flux fallback self-tests).

# [1.3.77] 2026-06-24

## Core
- Fixed `setTileObjectSubdivisionCount()` flipping or mis-rotating a tile object when changing its subdivision count. Both overloads reconstructed the tile's pose from its normal via `cart2sphere()` and replayed it as elevation/azimuth rotations — a lossy round-trip that discarded any in-plane rotation and, for a horizontal (ground) tile, produced `elevation=90°` and tilted the regenerated tile to vertical. The regeneration was unified into a new private `regenerateTileObjectSubpatches()` that builds the new sub-patches in canonical unit-tile space and maps them through the tile's existing transformation matrix, so position, size, orientation (including in-plane rotation) and color/texture are preserved exactly, with the textured and non-textured paths now sharing one code path (the prior duplicate per-texture template machinery removed) and the subdivision count read back from the template in case it is down-corrected for a low-resolution texture. The `float area_ratio` overload now fails fast via `helios_runtime_error()` when given a ratio below 1 (it is the ratio of whole-tile area to sub-patch area and so cannot be less than 1) instead of producing a degenerate subdivision (verified by new flat-tile and arbitrary-orientation preservation, area-ratio, and fail-fast self-tests).
- Fixed `setTileObjectSubdivisionCount()` silently discarding per-sub-patch primitive data when changing a tile object's subdivision count. The regeneration built the new sub-patches as blank copies of a fresh template, so any data set on individual sub-patches via `setPrimitiveData()` (e.g. the radiation colorboard's per-patch `reflectivity_spectrum`/`twosided_flag`, or LiDAR per-primitive fields) was lost. `regenerateTileObjectSubpatches()` now transfers per-sub-patch primitive data from old to new sub-patches: because the subdivision count may change, each new sub-patch inherits all data from the old sub-patch whose grid cell contains the new sub-patch's center (an exact index-for-index copy when the count is unchanged), computed from the canonical-space template patch centers without inverting the transform. A fast path skips the transfer entirely when no old sub-patch carries any data, so uniform/no-data tiles are unchanged in cost and behavior (verified by new 1:1, refine, coarsen, and multi-type primitive-data preservation self-tests).

## Collision Detection
- Sped up the CPU BVH ray-tracing path that backs the LiDAR synthetic scan by ~15x on a multi-return scan (12.7s → 0.86s at 100 rays/pulse on a deterministic homogeneous canopy) with a bit-identical point cloud (position and intensity checksums match). The longest-axis median BVH split was replaced with a binned-SAH build (leaf cap 8, depth backstop 64, previously depth 6/10 with 100/500-primitive leaves) — result-neutral on closest hit but the single biggest contributor; the per-primitive `unordered_map::find` was removed from the innermost traversal loop via a dense, BVH-leaf-ordered primitive cache (`primitive_cache_dense`, indexed directly by leaf slot, carrying each entry's UUID, and kept in lockstep with the UUID-keyed cache by `ensurePrimitiveCacheCurrent()`/`rebuildDensePrimitiveCache()`); `castRaySoATraversal` gained a fixed-size traversal stack (no per-ray heap allocation) with near-child-first ordering; and a new coherent packet path (`castRaysSoA_packets()`/`castPacketSoATraversal()`) traverses a pulse's contiguous sub-rays against one shared BVH stack with a per-leaf active-ray mask (each leaf primitive fetched once and tested only against rays whose AABB reaches the node — only ~1/3 of a pulse's sub-rays reach a given leaf) and near-first child ordering, amortizing node/primitive fetches for ~1.4x over per-ray (bit-identical results). The finer SAH leaves surfaced a latent `0*inf=NaN` slab-test bug for axis-aligned rays lying exactly on an AABB face (spuriously rejecting the box), now fixed with explicit parallel-axis handling in `aabbIntersectSoA` (scalar and SSE) and `aabbEntryDistanceSoA` (verified by a new packet-vs-per-ray equivalence self-test).
- Fixed two GPU ray-tracing correctness regressions exposed by the deeper SAH BVH trees (the GPU synthetic-scan path delegates to these kernels): the per-thread BVH traversal stack was moved to thread-local memory at capacity 128 (`BVH_TRAVERSAL_STACK_CAPACITY`) — the previous 32-deep block-shared stack silently dropped children on the deeper trees, missing or mis-reporting hits — with a device overflow flag now raised atomically and checked host-side after each launch (`rayPrimitiveBVHKernel`/`bvhTraversalKernel`) so a deeper-than-expected tree fails fast via `helios_runtime_error()` instead of silently dropping primitives; and `safeRayInvDir()` now takes a sign-preserving reciprocal that fixes the same `0*inf=NaN` hazard for axis-aligned rays in `warpRayAABBIntersect`/`rayVoxelIntersect`.
- Added GPU texture-transparency sampling to the ray-tracing kernel so a ray striking the transparent background of a textured primitive (e.g. a leaf-patch PNG with an alpha channel) is rejected and traversal continues to the geometry behind it, matching the CPU `isHitTexelOpaque()` path; previously the GPU kernel did purely geometric intersection and registered such hits as solid, diverging from the CPU path and corrupting the LiDAR GPU synthetic scan. A per-scene texture-transparency Structure-of-Arrays (masks de-duplicated by texture file, plus per-primitive mask/UV indices) is emitted by `buildGPUGeometrySoA()` and uploaded alongside the resident geometry by `transferBVHToGPU()` — the mask pixel data is skipped entirely on scenes with no transparency — and sampled on the device by new `isHitOpaqueGPU()`/`sampleMaskOpaqueGPU()` helpers that reproduce `isHitTexelOpaque()` exactly (patch basis projection, triangle barycentric, UV wrap, Y-flip, clamp), verified by a 1.05M-ray CPU-vs-GPU parity test over a wall of transparent leaf patches (0 mismatches, with 40% of rays correctly passing through to a backstop).
- Added a `CollisionDetection::isGPUAvailable()` static query that reports whether a usable GPU is actually present, complementing the existing `isGPUAccelerationEnabled()` toggle-state getter (the plugin previously exposed no way to distinguish "compiled without CUDA" from "CUDA compiled but no device found"). Mirroring the radiation plugin's `isGPUBackendAvailable()`, it returns true only when the plugin was built with CUDA support, `cudaGetDeviceCount()` finds at least one device, and the `HELIOS_NO_GPU` environment variable is unset; the result is cached after the first probe. The plugin now also actually honors `HELIOS_NO_GPU` (previously only the radiation plugin did): the constructor default, `enableGPUAcceleration()`, `allocateGPUMemory()`, and `calculateVoxelRayPathLengths_GPU()` were all routed through `isGPUAvailable()` so the env-var veto and hardware presence gate the real execution path through a single source of truth — the reported availability therefore can never diverge from the path actually taken (setting `HELIOS_NO_GPU=1` makes `enableGPUAcceleration()` a no-op and forces the CPU path). The query reports GPU capability/permission; whether a given call uses the GPU additionally depends on the existing batch-size/scene-complexity thresholds in `shouldUseGPU()` (verified by a new self-test covering determinism and the post-enable `isGPUAccelerationEnabled() == isGPUAvailable()` invariant).

## LiDAR
- Redefined the synthetic-scan `deviation` hit field as a physically-meaningful, dimensionless pulse-shape deviation metric analogous to the RIEGL "pulse shape deviation" confidence value (small for a clean single-surface return, large for a broadened/sloped/mixed return). It was previously the absolute difference between a return's range and the unweighted mean range of all of a pulse's returns — a quantity with no physical meaning that was identically zero for the common single-return case. It is now computed per return from that return's `echo_width` (the pulse-width-convolved range spread, `echo_width = sqrt(range_resolution² + var)`) as the excess broadening beyond the transmit pulse, `sqrt(echo_width² − range_resolution²)`, normalized by `range_resolution` to make it dimensionless; misses, clean returns, and the degenerate no-pulse-width case report 0 (verified by a new self-test that a flat perpendicular wall yields ~0 deviation while a steeply tilted wall whose footprint samples a range interval yields a meaningfully larger value).
- Reworked the synthetic-scan beam-footprint sampler from "draw sub-rays uniformly over a disk, then re-weight each by a Gaussian envelope" to importance-sampling the Gaussian directly, and made the default detection threshold a non-zero noise floor. Each sub-ray's radial offset is now drawn FROM the Gaussian irradiance profile \f$I(r)\sim\exp(-2(r/r_0)^2)\f$ via its Rayleigh inverse-CDF — the profile lives in the sample density, so every sub-ray carries unit weight (`subray_weight` stays 1, retained only as a hook for future non-Gaussian profiles) and the beam wings are sampled in proportion to their energy instead of being wasted on near-zero-weight outer rays or hard-truncated at the \f$1/e^2\f$ radius. Coverage is kept even and stripe-free with stratification: linear radial strata + golden-angle azimuth for the divergence cone, a base-2 van der Corput radial sequence + golden-angle azimuth for the exit aperture (the two independent radial dimensions use different sequences so the joint footprint develops no diagonal artifact), with per-beam Cranley-Patterson rotations so the pattern decorrelates pulse-to-pulse. The radial CDF is truncated at the detectability radius (where the irradiance falls below the detection threshold, or the negligible outer 0.1% — ~1.86 \f$r_0\f$ — when no threshold is set), removing the old hard \f$3 r_0\f$ clamp and its tail pile-up. The RNG is now consumed per-beam (two draws each for the divergence and aperture dimensions: a radial stratum shift and an azimuth base) rather than per-sub-ray, drawn serially before the OpenMP generation loop so seeded scans stay reproducible across thread counts — this intentionally changes the sub-ray pattern and is NOT bit-identical to the previous sampler. The default `ScanMetadata::detectionThreshold` was changed from `0` to `0.05`, a ~5% noise floor that pairs with the recommended ~40 rays/pulse to suppress the single-sub-ray "phantom" returns whose Bernoulli appearance/disappearance otherwise forced very high ray counts to converge (set to `0` to restore the previous "report every return" behavior). Verified by new stratified-sampler-invariant and default-threshold self-tests; existing leaf-area-inversion and geometry self-tests that need complete returns now set the threshold to `0` explicitly.
- Added `LiDARcloud::setSyntheticScanProgressPointer(volatile int *)` so a host can poll per-scan `syntheticScan()` progress from another thread: the caller-owned counter is written with the 0-based index of the scan currently being ray-traced (updated at the top of the scan loop, before any early "no rays hit the bounding box" continue, so it advances even for scans that hit nothing) and set to `getScanCount()` when the batch finishes; `nullptr` clears it and the counter's lifetime is the caller's (verified by a new self-test covering ordered advancement, the no-geometry early-continue path, and that clearing leaves a caller-owned counter untouched).
- Parallelized the `syntheticScan()` host post-processing pipeline, previously serial and the dominant cost once the GPU traces a scan in milliseconds. Per-beam post-processing now runs in parallel into per-beam buffers that are merged into the columnar hit storage via a pre-sized, beam-order parallel scatter (each hit owns a distinct precomputed row and each label a distinct column slot, so the writes are race-free and order-preserving), ray generation (per-sub-ray divergence/aperture trig) is parallelized with the divergence-cone/aperture RNG samples pre-drawn serially in the original order so seeded scans remain bit-identical, and `addHitPoint()` now takes `ScanMetadata` by const reference to avoid a per-hit copy. The coherent CPU packet traversal is wired in through a new `castRaysUnified(..., packet_size)` overload so a pulse's contiguous sub-rays (`packet_size = Npulse`) route to `CollisionDetection::castRaysSoA_packets()`.
- Made `LiDARcloud::triangulateHitPoints()` cancellable via the existing `setCancelFlag(volatile int *)` mechanism so a long, multi-million-point triangulation can be aborted from another thread instead of running to completion (previously it was one uninterruptible blocking call). Both overloads now poll the caller-owned flag at every loop boundary — between scans, inside the per-scan hit-gather loop (coarsely, ~every 128k hits), immediately before and after the Delaunay `triangulate_CDT()` call (which bounds the worst-case latency to a single scan's tessellation without touching the cross-platform-deterministic CDT internals), and inside the triangle-build loop. On cancellation the partially-built mesh is discarded and the call returns an empty triangulation (`getTriangleCount() == 0`, `triangulationcomputed` left false) rather than a meaningless half-mesh; a non-cancelled run produces the identical triangle set as before (verified by a new self-test that a flag set before the call yields zero triangles while the same input with the flag clear matches the unflagged baseline). The per-iteration `volatile` read is effectively free and `nullptr` clears it.
- Reduced the transient memory footprint of `LiDARcloud::triangulateHitPoints()` with no change to the output mesh, diagnostics, or public API. The per-scan point buffer was being fully duplicated into a `pts_copy` that was never read afterward (a dead copy of the largest live buffer, present identically in both overloads); it is removed, and the now-dead de-duplication index list and the point buffer itself are released (swap-to-empty) before the triangle-build loop rather than lingering through it, and the CDT adapter (`triangulate_CDT()`) frees its local vertex-coordinate copy immediately after `insertVertices()` copies it into the library's own buffer. To make these changes once instead of in two ~400-line near-identical bodies (the `pts_copy` dead copy had been duplicated across both overloads for exactly this reason), the shared per-scan "second pass" — gather, wrap/snap, de-duplicate, Delaunay call, and edge-length/aspect/separation filtering — was extracted into a single private `triangulateScanSecondPass()` that both overloads call, with the only per-overload difference (the two-argument overload's first-return auto-filter vs. the filtered overload's scalar-field gate) selected by a `scalar_field == nullptr` argument. Peak transient memory per scan is unchanged in asymptotics (still bounded by the largest single scan's Delaunay tessellation) but lower in constant factor; the output is bit-identical (verified by a new self-test asserting a deterministic scene reproduces an exact triangle count and vertex/area checksum across independent runs, that the diagnostics reconcile `candidates == kept + dropped_lmax + dropped_aspect + dropped_degenerate`, and that both overloads agree).
- Fixed the flaky "LiDAR Exit Diameter - Comparative Spread Test" self-test, which intermittently failed its `extent_exit > extent_point * 1.01` assertion. The test ran a point-source and an exit-diameter `syntheticScan` without seeding the Context RNG, so it compared two independent random beam-footprint realizations against a hard threshold; because the spread metric is a bounding box over a full hemispherical scan (driven by extreme outliers), an unlucky draw could put the point-source spread above the exit-diameter spread. The Context RNG is now seeded with the same seed before each scan so both share an identical sampling realization and the comparison is deterministic (ratio ~1.026, comfortably above the 1.01 threshold), isolating the physical effect of the exit diameter from RNG noise.
- Added a rotating-Risley-prism (Livox-style rosette) synthetic-scan pattern (`SCAN_PATTERN_RISLEY_PRISM`/`SCAN_MODE_RISLEY_PRISM`), the optical mechanism of Livox rosette sensors such as the Mid-40/Mid-70/Avia: a single beam is refracted through a stack of continuously rotating wedge prisms (each a new `RisleyPrism` with a wedge angle, glass refractive index, signed rotor rate, and phase), so that a counter-rotating pair with incommensurate rates traces the characteristic non-repetitive rosette filling a circular field of view. Each pulse's body-frame direction is computed by non-paraxial ray tracing — the vector form of Snell's law applied at both faces of every rotating wedge — so the field of view is an emergent property of the wedge angles and refractive indices rather than a specified parameter (validated against the Livox Mid-40 datasheet, ~38° circular FoV). Because the pattern is non-separable (each pulse has its own direction as a function of time, not a row×column angular grid) it is stored as a single-row `Ntheta=1`, `Nphi=Npulses` table and is always trajectory-driven, riding the existing moving-platform path; a stationary capture is a trajectory of two coincident poses separated in time by the acquisition duration, exactly as for a spinning scan. Added `LiDARcloud::addScanRisley()` (quaternion and roll/pitch/yaw-trajectory overloads, mirroring `addScanSpinning()`) which derives the pulse count from the PRF and trajectory duration and delegates to the moving-platform binder, the `getScanRisleyPrisms()`/`getScanRisleyRefractiveIndexAir()` getters, the `rc2direction()`/ray-generator branches (with `direction2rc()` returning `(0,0)` since the pattern has no invertible row/column grid), and the `risley` scanPattern with `<prism>` and `<refractiveIndexAir>` XML tags that round-trip through `loadXML()`/`exportScans()`. Only the rotating-Risley-prism rosette is modeled; Livox's deterministic line-scan mode and the newer MEMS/galvanometer non-repetitive patterns are different mechanisms left for future scan patterns (verified by new FoV-containment, non-repetition, fail-fast, and XML round-trip self-tests).
- Made the synthetic raster scan model the continuous azimuth rotation of a real terrestrial scanner. Previously each zenith column was swept at a single fixed azimuth before stepping to the next discrete azimuth, producing perfectly vertical columns; real instruments sweep the beam vertically with a fast mirror while the head rotates continuously in azimuth, so the azimuth advances during each zenith sweep and the columns are slightly skewed (tilted). The raster ray generator in `syntheticScan()` now drifts the azimuth across each zenith column by exactly one column step (`dphi = (phiMax-phiMin)/(Nphi-1)`, per-row increment `dphi/Ntheta`), so column `j` tiles seamlessly into column `j+1` with no azimuth gap or overlap. The drift applies only to the raster pattern (spinning-multibeam columns still fire at one azimuth and step between firings; Risley is non-separable) and composes naturally with the moving-platform path since it is part of the body-frame beam direction. It is intentionally not reflected in the nominal `rc2direction()`/`direction2rc()` grid mapping (the drift is sub-cell, so hit-point binning is unaffected); the `gapfillMisses()` per-row `azimuth = intercept[row] + slope[row]*column` reconstruction absorbs the constant per-row offset and is unchanged. Single-row (`Ntheta=1`) and single-column (`Nphi=1`) scans produce no skew. Verified by a new self-test asserting the per-row azimuth drift, seamless column-to-column tiling, and the two degenerate no-skew cases.
- Extended synthetic-scan hit-point labeling to object data. A non-standard label listed in the scan column format (`<ASCII_format>`) is now resolved from the intersected primitive's primitive data first, and on a miss falls back to the object data of the primitive's parent compound object, so a hit can be labeled with a field carried per-primitive or by the parent object (e.g. a per-object classification or branch order). Previously only primitive data was queried, silently leaving such labels unrecorded. When the same label exists on both, the more specific per-primitive value wins; only scalar types (float/double/int/uint) are transferable and non-scalar types or labels absent from both sources are skipped for that hit. The per-label resolution was factored into a `resolveScalarHitData()` helper shared by both sources, with the object-data lookup guarded by `doesObjectExist()` so object-less primitives (parent id 0) are handled without throwing (verified by new object-data-labeling and primitive-over-object precedence self-tests).
- Added `LiDARcloud::isGPUAvailable()` and `LiDARcloud::isGPUAccelerationEnabled()` so the GPU state is queryable from the LiDAR API (which previously exposed only the `enableGPUAcceleration()`/`disableGPUAcceleration()` setters). `isGPUAvailable()` forwards to the new `CollisionDetection::isGPUAvailable()` static probe — valid even before the collision-detection instance is lazily created — reporting whether a usable CUDA GPU is present (and not vetoed by `HELIOS_NO_GPU`), while `isGPUAccelerationEnabled()` reports whether acceleration is currently toggled on (falling back to the availability-based default when the instance does not yet exist). Because the underlying collision-detection plugin now honors `HELIOS_NO_GPU`, setting that variable forces the LiDAR synthetic scan onto the CPU path and `isGPUAvailable()` reports it accordingly (verified by a new self-test asserting the forward matches the static probe and the enabled-state default is consistent with availability).
- Fixed the scanner azimuth offset leaning a tilted synthetic scan the wrong way once a non-zero heading was set. The roll/pitch body frame was built with `heading = phiMin + scanAzimuthOffset`, but the azimuth offset is applied to the ray directions as a right-hand (CCW) rotation about world +z while the azimuth angle `phi` is measured CW-from-+y, so advancing the heading by the offset must *subtract* it (rotating the azimuth-zero direction `(sin phiMin, cos phiMin)` CCW by the offset gives `(sin(phiMin−offset), cos(phiMin−offset))`). The `+` form reflected the body frame about the un-offset heading, so any roll/pitch tilt was displaced in the wrong direction relative to the rays; `heading` is now `phiMin − scanAzimuthOffset` so the tilt frame and the rays rotate together (the affected self-test now pins the handedness, asserting a 90° offset plus a right-hand pitch displaces the near-nadir floor hit to −y rather than +y).
- Made `prepareUnifiedRayTracing()`, `finishUnifiedRayTracing()`, and `castRaysUnified()` private, as they are internal helpers of the synthetic-scan ray-tracing pipeline and not part of the public `LiDARcloud` API.

## Plant Architecture
- Fixed a crash in `advanceTime()` when a plant contained a branch pruned at node 0 by `pruneBranch()`. Pruning deletes a shoot's phytomers and its internode tube object but leaves the now-empty `Shoot` in the `shoot_tree` (and a stale entry in the parent's `childIDs`), and several paths then dereferenced the cleared geometry or the dangling internode tube object: the per-shoot volume bookkeeping loop in `advanceTime()` and the recursive `Shoot::updateShootNodes()` both touched the deleted object, and `getShootInternodeObjectIDs()` returned the dangling object ID to the caller. `updateShootNodes()` now returns early when a shoot has no phytomers (its empty descendants are likewise skipped), and the `advanceTime()` loop and `getShootInternodeObjectIDs()` now guard on `doesObjectExist()` before touching or returning a shoot's internode tube object (verified by a new self-test that prunes a branch and confirms `advanceTime()` no longer throws and the dangling ID is not returned). Also corrected the function name in `getShootInternodeObjectIDs()`'s error message (it reported `getPlantInflorescenceObjectIDs`).

# [1.3.76] 2026-06-20

## Radiation
- Fixed `RadiationCamera::applyCameraExposure()` over-amplifying small or distant subjects so that the auto-exposure depended on how much of the frame the subject occupied (camera distance, field of view) rather than on its radiance. The 95th-percentile gain anchor was measured over the whole frame, so when the subject filled less than the top 5% of pixels the percentile landed on the near-zero background, the gain floor took over, and the real signal was amplified by ~1/floor (≈7e5). The percentile is now taken over the signal pixels only (those above `1e-4` of the per-band peak), excluding the background, which makes the resulting exposure invariant to subject size; a band that is entirely background is left unscaled.

## Core
- Fixed `ProgressBar::finish()` not driving a disabled bar to completion through its progress callback. The terminal jump to 100% was gated on the `enabled` flag, but the callback is a separate output channel from console messages — `update()` already suppresses console output internally when the bar is disabled while still firing the callback — so a caller that disabled console messages and listened only via the callback never observed completion. `finish()` now advances the bar (and thus fires the callback at 1.0) whenever it is below total regardless of `enabled`, and remains a no-op once already complete.

## Plant Architecture
- Added `PlantArchitecture::setCancelFlag(volatile int *)` to abort a long plant/canopy build mid-flight: the caller-owned flag is polled at loop boundaries — between plants in both `buildPlantCanopyFromLibrary()` overloads and between timesteps in `advanceTime()` — so a cancelled build stops early and returns whatever has been built so far (a partially-built canopy, or plants aged less far) instead of running to completion, then falls through to the normal progress-bar finish. The flag is owned by the caller (e.g. a ctypes int shared with Python, written under the GIL while the build runs GIL-free) and must outlive the build; the per-iteration `volatile` read is effectively free, and `nullptr` clears it.

## Collision Detection
- Added a low-memory Structure-of-Arrays batch ray cast `castRaysSoA(origins, directions, count, max_distance, out_distance, out_normal, out_primitive_UUID, stats)` that writes results directly into caller-owned arrays (miss signalled by `out_primitive_UUID == 0xFFFFFFFF`), eliminating the intermediate `std::vector<RayQuery>` input and `std::vector<HitResult>` output (~96 bytes/ray of transient storage, including an unused per-ray target list) that the existing vector-based `castRays()` materializes — the path the LiDAR synthetic scan needed to stay memory-bounded over billions of sub-rays. The GPU dispatch decision was factored into a single shared `shouldUseGPU(ray_count)` predicate called by both `castRays()` and `castRaysSoA()` so the two never drift, and the GPU ray-tracing path was reworked to keep the scene geometry device-resident across calls: a new `buildGPUGeometrySoA()` packs the per-primitive type codes, vertices (4 per primitive), and vertex offsets once, `transferBVHToGPU()` uploads them alongside the BVH (freed by `freeGPUMemory()`), and the renamed `launchRaysOnResidentScene()` (replacing `launchRayPrimitiveIntersection()`) uploads/downloads only the per-call ray and result buffers instead of re-extracting and re-uploading the entire scene every batch — so a chunked synthetic scan no longer re-uploads the geometry per chunk. The intersection kernel now also computes and returns the face-forwarded surface normal on the device (matching the CPU `cross(edge1, edge2)` convention for triangles/patches and the axis-aligned face normal for voxels) rather than the host recomputing it per hit, accepts an optional uniform max-distance (no per-ray distance array needed when the cutoff is constant), and CUDA failures now raise `helios_runtime_error()` (fail-fast) instead of the previous `fprintf(stderr)`+return that left output arrays partially written (verified by a new SoA-vs-`castRays` equivalence self-test).
- Added an external cancellation flag (`setCancelFlag(volatile int *)`) polled inside the `castRaysSoA()` OpenMP ray loop so a long batch trace can be aborted mid-flight: each thread re-reads the caller-owned `volatile` flag per iteration and, once it flips non-zero, cheaply drains its remaining loop indices (OpenMP forbids breaking out of a worksharing loop), leaving skipped rays default-constructed (no hit) for the caller to discard. The per-ray `volatile` load is effectively free next to a BVH traversal, and `nullptr` clears the flag.

## LiDAR
- Added `LiDARcloud::setCancelFlag(volatile int *)` to abort a long `syntheticScan()` mid-trace: the caller-owned flag is forwarded to the collision-detection ray loop (re-applied when the collision-detection object is lazily created, so it works whether set before or after first use), and once it flips non-zero the scan returns early with whatever hits were recorded so far. This lets a caller (e.g. a ctypes int shared with Python, written under the GIL while the trace runs GIL-free) interrupt an in-flight scan and free its memory instead of running to completion; `nullptr` clears it (verified by a new self-test that the flag suppresses all hits and clearing it restores normal output).
- Added `setExternalTriangulation()` so an externally-supplied world-space mesh (e.g. a re-used Helios triangulation or a per-scan open3d Ball-Pivot mesh) can drive the leaf-area inversion in place of the internal Constrained-Delaunay triangulation. Because the inversion consumes triangulation only through the per-voxel G(theta) leaf-angle term — which needs each triangle's three vertices, its source scan (to recover the ray zenith via `getScanOrigin()`), and the grid cell its centroid falls in, not the triangulation topology — the method ingests a flat triangle-vertex list plus a required per-triangle scan ID, bins each triangle into a grid cell by centroid containment, drops degenerate (zero/NaN-area) triangles, and sets the triangulation-computed flag so `calculateLeafArea()` runs unchanged. A grid must already be defined and every scan ID must be valid, failing fast otherwise. The new private `getContainingGridCell()` helper reuses the same point-in-cell containment test (with inverse rotation for rotated cells) as `calculateHitGridCell()` so external-triangle binning and hit-point binning agree.
- Made `syntheticScan()` memory-bounded for large multi-return scans by processing each scan's beam fan-out in chunks instead of tracing all `beams * rays_per_pulse` sub-rays at once (which consumed ~135 GB resident on a 2500×4500 grid × 100 sub-rays scan). A new `setSyntheticScanMemoryBudget()`/`getSyntheticScanMemoryBudget()` soft cap sizes the per-chunk scratch buffers so only `chunk_beams * rays_per_pulse` sub-rays are live at once; the budget defaults to an automatic path-dependent cap (8 GiB on a GPU build, 4 GiB otherwise) and a small scan still runs as a single chunk, preserving the exact original behavior and RNG draw order. `performUnifiedRayTracing()` was split into a `prepareUnifiedRayTracing()`/`castRaysUnified()`/`finishUnifiedRayTracing()` bracket so the BVH is built once per scan (with automatic rebuilds disabled) and reused across chunks rather than rebuilt per chunk, with the per-chunk cast routed through `CollisionDetection::castRaysSoA()` (verified by a new self-test confirming a many-chunk run produces a byte-identical cloud to the single-chunk run).
- Added a `SINGLE_RETURN_STRONGEST_PLUS_LAST` single-return selection policy (XML alias `strongest_plus_last` / `dual`) that keeps the strongest echo plus the last (farthest) return of a pulse, deduplicated to one point when they coincide, modeling the "strongest + last" dual-return mode of real discrete-return scanners. Unlike the existing strongest/first/last policies it is a pick-these-two selection rather than a top-N ranking, so it intrinsically yields 1 or 2 returns and ignores `maxReturns`; it round-trips through `loadXML()`/`exportScans()` (verified by a new self-test).
- Replaced the per-hit `std::map<std::string,double>` scalar-data store with cloud-level columnar storage (one contiguous value array plus a presence mask per label, indexed by hit position), eliminating the last bulk-export hot spot: extracting a whole scalar field is now a single cache-linear pass instead of N cache-cold red-black-tree descents, matching XYZ/RGB export speed. The columns are kept in lockstep with the `hits` vector everywhere it is mutated (`addHitPoint`, `deleteHitPoint`'s swap-and-pop, a new `clearHits()`), new labels introduced mid-cloud are back-filled absent for prior hits, and the moving-platform per-pulse origin helpers (`origin_x`/`origin_y`/`origin_z`) now operate by hit index. New `getHitDataColumnIndex()` and `getHitDataColumn()` accessors expose the fast bulk-read path, and `exportPointCloud()` now resolves every output column once to a built-in field code or a column slot so its per-hit inner loop does no string comparisons or per-cell lookups. `getHitData()`/`doesHitDataExist()`/`setHitData()` are observably unchanged (verified by new bulk-getter-vs-per-hit, delete-lockstep, mid-cloud-back-fill, and origin-survives-`coordinateShift` self-tests).
- Added an optional progress callback to `syntheticScan()` via a new `LiDARcloud::setProgressCallback()` that receives `(progress_fraction, message)` per scan; it is driven by an internal `ProgressBar` whose step is updated at the top of each scan loop iteration so the callback fires on every code path (including the early "no rays hit the bounding box" continue) and is clamped to 1.0 on completion (verified by a new self-test, including the no-geometry early-continue case).
- Added high-level, physical-parameter entry points for spinning-multibeam and moving-platform scans so a caller specifies the instrument's real parameters instead of hand-flattening them into an `Ntheta`×`Nphi` grid. `LiDARcloud::addScanSpinning()` (quaternion and roll/pitch/yaw trajectory overloads) takes per-channel beam elevation angles, an azimuth resolution, a pulse repetition rate, and a 6-DOF trajectory, and derives the internal sampling grid, rotation rate, and revolution count (`steps_per_rev = round(2π/azimuthStep)`, `rotation_rate = PRF/(channels·steps_per_rev)`, `n_revolutions = rotation_rate·duration`, `Nphi = round(steps_per_rev·n_revolutions)`); it is the only way to set up a spinning scan, with a stationary "spin in place" capture (e.g. a tripod) expressed as a trajectory of two coincident poses separated in time by the acquisition duration, and `addScanMovingRaster()` wraps `addScanMoving()` for a fixed angular fan swept along a trajectory. Spinning scans fire each pulse at its exact per-channel elevation and sample a periodic azimuth (`dphi = (phiMax−phiMin)/Nphi`, no duplicated wrap column) matching `rc2direction()`/`direction2rc()`, whereas raster scans keep inclusive-endpoint sampling. A new self-describing `ScanMode` descriptor (`SCAN_MODE_STATIC_RASTER`/`SCAN_MODE_MOVING_RASTER`/`SCAN_MODE_SPINNING`) plus `steps_per_rev`/`rotation_rate`/`n_revolutions` fields on `ScanMetadata` make a scan introspectable through new `getScanMode()`/`getScanStepsPerRev()`/`getScanRotationRate()`/`getScanRevolutions()` accessors, and the `addScan()` degrees-vs-radians azimuth warning is now gated to `SCAN_MODE_STATIC_RASTER` so a legitimate multi-revolution `phiMax` no longer trips it. `loadXML()` gained `<azimuthStep>`, `<PRF>`, `<leverArm>`, `<boresight>`, `<t0>`, and inline `<trajectory>`/`<pose>` or referenced `<trajectoryFile>` elements (each pose row auto-detected as 8-number quaternion `t x y z qx qy qz qw` or 7-number Euler `t x y z roll pitch yaw` in degrees, failing fast on ragged rows); a spinning scan now always loads through this physical-parameter path (requiring `<azimuthStep>`, `<PRF>`, and a trajectory and failing fast otherwise), and the legacy static-grid spinning form (`<Nphi>`/`<phiMax>`/`<revolutions>`/`<orientation>` and the corresponding `ScanMetadata` spinning constructor) was removed. `exportScans()` writes the physical parameters plus a trajectory sidecar CSV so spinning and moving-raster scans round-trip through the same physical-parameter path they were created with (verified by new multi-revolution-derivation, stationary-seam, fail-fast-validation, azimuth-warning-gating, and XML round-trip self-tests).
- Generalized synthetic-scan single-return mode into a configurable N-return (single/dual/N-return) mode via a new per-scan `maxReturns` parameter. In `RETURN_MODE_SINGLE` a pulse now reports up to `maxReturns` real returns (1 = classic single-return, 2 = dual-return, N = N-return) instead of exactly one, with the subset chosen by the existing strongest/first/last `singleReturnSelection` policy and always re-ordered nearest-first so the downstream `target_index` assignment stays in range order; `RETURN_MODE_MULTI` is unchanged (every detected return reported). `detectReturnsFromSubrays()` was reworked from a single-best selection to a partial-sort-and-keep over the real returns, preserving the miss-handling invariant (a full-miss pulse keeps one transmitted-beam sentinel for leaf-area inversion, while a pulse with any real return drops the miss sentinel so only real points are reported). Configured through a new `ScanMetadata::maxReturns` field (default 1, must be ≥1) with `LiDARcloud::getScanMaxReturns()`/`setScanMaxReturns()` accessors and a `<maxReturns>` XML element that round-trips through `loadXML()`/`exportScans()` (written only when non-default), verified by new default/validation and exact-N-kept self-tests.
- Reworked multi-ray synthetic-scan return detection onto an analytic sum-of-Gaussians waveform model, replacing the previous fixed-distance sub-ray grouping, and exposed single- vs. multi-return reporting. Each sub-ray now carries a Gaussian footprint weight \f$w=\exp(-2(r/r_0)^2)\f$ from its offset off the beam axis (independent divergence-cone and exit-aperture factors), giving the beam a realistic Gaussian transverse profile instead of a uniform top-hat; the sorted sub-ray hits of a pulse are treated as a waveform from which discrete returns are detected by a new `detectReturnsFromSubrays()` helper. Hits within one range-resolution merge into a single return at the energy-weighted range (so two surfaces closer than a pulse width blend into one intermediate-range "ghost"/"mixed-pixel" point), returns below a detection threshold are discarded (noise floor), and a single-return mode reports one return per pulse selected by strongest/first/last policy; each return additionally records an `echo_width` (pulse range-extent in quadrature with the merged-surface range spread). These are configured per scan through new `ScanMetadata` fields (`returnMode`, `singleReturnSelection`, `pulseWidth`, `detectionThreshold`) with `LiDARcloud` get/set accessors, a new `syntheticScan()` overload taking an explicit `ReturnMode`, and `<returnMode>`/`<singleReturnSelection>`/`<pulseWidth>` (or `<pulseDuration>`)/`<detectionThreshold>` XML elements that round-trip through `loadXML()`/`exportScans()`. The range resolution used for merging is the scan's `pulseWidth` when set, otherwise the `pulse_distance_threshold` argument, and a single ray per pulse still produces the idealized exact intersection; the full-miss intensity sentinel and leaf-area-inversion miss handling are preserved (verified by new idealized, ghost-point, resolved-multi-return, selection-policy, detection-threshold, and XML round-trip self-tests).
- Sped up the leaf-area inversion without changing results by replacing the brute-force per-cell slab loop (which tested every hit against every voxel, O(Nscans·Ncells·Nhits)) with a per-beam 3D-DDA traversal that walks each beam through only the voxels it actually pierces (O(Nscans·Nbeams·cells-pierced)). A new `detectVoxelLattice()` recognizes the regular axis-aligned lattice produced by `addGrid()` (shared anchor/size/division-count/azimuthal-rotation, dense `ijk`→cell map) and, when found, runs the Amanatides-Woo DDA fast path; grids assembled cell-by-cell with mixed sizes or rotations fall back to the original brute-force per-cell loop. Both paths now share a single `accumulateBeamCell()` helper and compute each voxel's entry/exit parameters from the identical slab expression, so the DDA result is bit-for-bit equivalent to the brute-force result (verified by new A/B self-tests across cubic, non-cubic, single-return, and multi-return grids, plus a non-lattice-fallback test); a `forceBruteForceLeafArea()` diagnostic hook forces the fallback for that comparison. The DDA path is parallelized over beams with per-thread scratch buffers (no per-beam heap allocation in the hot loop) and a deterministic ascending-thread-id reduction. Supporting changes: the `BeamGrouping` structure was switched from a vector-of-vectors to a compressed-sparse-row (`beam_members`/`beam_offsets`) layout to avoid one small heap allocation per beam (tens of millions in a dense scan), `groupHitsByTimestamp()` now caches each hit's timestamp once and builds the CSR grouping in a single pass instead of calling `getHitData()` O(N log N) times during the sort.

# [1.3.75] 2026-06-15

## Radiation
- Added a translucent-cover (glass/plastic) material for modeling greenhouse/shadehouse glazing (glass, polyethylene film, polycarbonate, acrylic). Setting primitive data `glass_n_<band>` (refractive index, ≥1) activates an on-device Fresnel+Bouguer angular model that computes the angle-dependent transmittance \f$\tau(\theta)\f$, reflectance, and absorptance of a single dielectric sheet (Fresnel reflection at both interfaces summed over internal reflections for both polarizations, plus Bouguer absorption through the sheet from the optional `glass_KL_<band>` product K·L, default 0 = lossless), overriding any constant `reflectivity_<band>`/`transmissivity_<band>` for that primitive+band and exempting it from the ε+ρ+τ=1 conservation check. A glass primitive lets direct-source and diffuse-sky rays pass through (nearly undeviated) attenuated by \f$\tau(\theta)\f$ rather than being occluded, implemented via newly-added any-hit programs (OptiX 8 `__anyhit__direct`/`__anyhit__diffuse`, OptiX 6, and a per-ray `cover_transmittance` accumulator in the Vulkan direct/diffuse compute shaders) that multiply a per-launch-band per-ray transmittance accumulator by the cover's `tau` and deposit the absorbed/reflected fraction, with the accumulator consumed in the miss programs; the model is gated by a cheap `glass_enabled` flag so non-glass scenes pay no cost, requires a non-zero scattering depth, and is supported identically across the OptiX 8, OptiX 6, and Vulkan backends (new `shaders/common/glass_cover.glsl` GLSL port). A new `RadGlass` documentation section, the `glass_n_*`/`glass_KL_*` primitive-data table entries, and representative literature refractive indices were added.
- Fixed a pre-existing OptiX 8 illegal-memory-access crash (CUDA error 700) when a radiation camera is bound to an emission (thermal/longwave) band with no positive-flux sources. `runBand()` auto-adds a default zero-flux collimated source, so `Nsources == 1` while `rundirect == false`; `source_fluxes` was uploaded only inside the gated direct pass, leaving the device pointer null while `Nsources` was uploaded as 1, so the camera miss program's source loop dereferenced a null `source_fluxes`. `runBand()` now uploads the per-band source fluxes whenever `Nsources > 0` (zero fluxes are skipped device-side), and `OptiX8Backend::uploadSourceFluxes`/`uploadSourceFluxesCam` now assign the host pointer unconditionally so an empty upload yields `nullptr` rather than a dangling freed pointer that would defeat the device-side null guards.
- Fixed OptiX 8 one-sided primitives (`twosided_flag == 0`) failing to occlude rays striking their back face, which let direct/diffuse rays leak through the back of one-sided geometry inconsistently with the OptiX 6 and Vulkan backends. The `__intersection__patch` program now reports the intersection for both faces (recording the hit face in `face_attr`) and one-sidedness is enforced at ray launch, and `buildGeometryData()` now stores the raw 0/1/2/3 two-sided flag value rather than collapsing it to a boolean so the backends receive the full semantics.

## Core
- Fixed undefined behavior in the EXIF writer (`exif_writer.cpp`): an ASCII entry built from an empty string called `std::memcpy` with a null source pointer, and the APP1 payload was assembled with an unnecessary intermediate header buffer. Both were hardened.

## LiDAR
- Fixed `syntheticScan()` recording every return as a miss for planar/flat scene geometry (a single patch, a flat wall, or a flat ground plane with no thickness). The AABB cull that pre-filters rays against the scene bounding box rejected all rays when the box was degenerate (zero extent) along an axis — a zero-thickness axis forced the slab test's entry and exit parameters to coincide, failing the strict interval test for every ray actually pointing at the plane. Degenerate bounding-box axes (for both the whole-domain and voxel-grid culls) are now padded to a tiny finite thickness before the slab test, leaving non-degenerate scenes unchanged.
- Sped up the leaf-area inversion and hit-to-voxel assignment without changing results. `calculateLeafArea()`'s per-scan `global_to_local` hit index was switched from a `std::map` to a flat `std::vector`, making the per-beam lookups in the classification loop (which runs ~Ncells×Nbeams times per scan) O(1) and cache-friendly instead of a red-black-tree traversal. In `calculateHitGridCell()` the constant per-voxel geometry (bounds, anchor, rotation) is now hoisted into contiguous arrays once before the parallel per-hit loop rather than re-fetched through bounds-checked getters on every hit×cell iteration, and the per-voxel ray-from-origin slab test was replaced by the equivalent point-in-AABB containment test it reduces to (the ray passes through the hit point P at parameter T=|P|, so the entry/exit interval contains T iff P lies inside the box bounds).
- Added an optional global scanner azimuth (heading) offset for synthetic scans — the yaw component that completes the roll/pitch/yaw scanner pose alongside the existing `<scanTilt>` — configured per scan via a new `<scanAzimuthOffset>` XML element (degrees; default `0` = no offset) and exposed through a new `scanTilt_azimuth` field on `ScanMetadata`, a trailing constructor argument on both `ScanMetadata` constructors, and a `LiDARcloud::getScanAzimuthOffset()` accessor. During `syntheticScan()` the offset applies a right-hand rotation of the entire fan of ray directions about the world vertical (`+z`) axis on top of the per-scan azimuth sweep, and it also rotates the roll/pitch tilt body frame (the azimuth-zero heading from which the forward/lateral axes are derived), so the combined orientation is applied in yaw→pitch→roll order. The new field round-trips through `exportScans()`/`loadXML()`.
- Added moving-platform (mobile/airborne) synthetic-scan support, in which the scanner pose changes during the sweep instead of firing from a single static origin. A new `LiDARcloud::addScanMoving()` (with both a quaternion and a roll/pitch/yaw Euler-angle trajectory overload) registers a scan driven by a dense timestamped 6-DOF pose trajectory, a body-frame lever arm, a fixed boresight misalignment, and a pulse repetition rate; `ScanMetadata` gains the trajectory storage and a `poseAt()` method that linearly interpolates position and SLERPs orientation (Hamilton body→world quaternions, clamped at the endpoints) at each pulse's acquisition time `t = t0 + ordinal·(1/pulse_rate_hz)`. During `syntheticScan()` each pulse now computes its own emission origin (`pos + R(q)·lever_arm`) and direction (`R(q)·R(boresight)·dir_body`), records its real timestamp and firing index, and stores the per-pulse origin on every hit and miss as `origin_x`/`origin_y`/`origin_z` data; the static `scanTilt` is not applied in this mode and must be zero. The leaf-area inversion, ray-direction recovery (`getHitRaydir()`), distance filter, and coordinate shift/rotation transforms were reworked to measure beam geometry from each hit's own emission origin via a new `getHitOrigin()` accessor (falling back to the single scan origin for static scans), so they remain correct under platform motion; the timestamp gap-filling path emits synthesized misses from the interpolated platform pose. Because moving scans have no fixed theta-phi grid to triangulate, a new `calculateLeafArea()` overload accepts a caller-supplied `G(theta)` instead of deriving it from triangulation, and the functions that assume a single static origin (`triangulateHitPoints()`, `validateRayDirections()`, the row/column gap-fill path, `exportPointCloudPTX()`) now fail fast on a moving scan. `loadXML()`/`exportScans()` were updated so a scan defines its origin via either a static `<origin>` tag or per-point `origin_x`/`origin_y`/`origin_z` columns (one is now required), and the PTX/static-origin paths reject moving scans rather than write a misleading single origin.

# [1.3.74] 2026-06-10

## Plant Architecture
- Added two read-only shoot-topology accessors: `PlantArchitecture::getAllShootIDs()` returns the contiguous, 0-based list of shoot IDs for a plant (shoot 0 is always the base stem), and `PlantArchitecture::getPlantShoot()` returns a const reference to the `shared_ptr<Shoot>` for a given shoot, exposing its topology (rank, parent/child IDs, parent node index) and woody internode geometry for inspecting a plant's ground-truth structure. Both fail fast with `helios_runtime_error()` on a nonexistent plant ID, and `getPlantShoot()` also on an out-of-range shoot ID.
- Fixed terminal fruiting buds being created at full size and then abruptly snapping to 25% scale on the first fruit-growth step: `appendPhytomerToShoot()` now initializes a terminal bud entering the `BUD_FRUITING` state at a 0.25 inflorescence scale fraction (matching the existing `setFloralBudState()` behavior), so the fruit/panicle grows in gradually instead of regrowing after a sudden shrink.

## LiDAR
- Fixed `syntheticScan()` producing NaN ray directions for a single-row or single-column scan: the inclusive-endpoint angular step now guards its `N-1` denominator so a scan with `Nphi==1` or `Ntheta==1` samples once at the minimum angle instead of dividing by zero.
- Added an optional global scanner tilt for synthetic scans, configured per scan via a new `<scanTilt>` XML element (`roll pitch` in degrees; default `0 0` = perfectly level) and exposed through new `scanTilt_roll`/`scanTilt_pitch` fields on `ScanMetadata`, two trailing constructor arguments, and `LiDARcloud::getScanTiltRoll()` / `getScanTiltPitch()` accessors. This models the residual tilt of the scanner spin axis away from plumb that a real terrestrial scanner's dual-axis inclinometer reports. During `syntheticScan()` the entire fan of ray directions is rotated about the scanner origin using right-hand rotations in a right-handed, Z-up body frame (matching commercial scanners such as RIEGL SOCS): the forward axis is the horizontal projection of the azimuth-zero (`phiMin`) heading, the lateral axis completes the frame, roll rotates about the lateral axis and pitch about the forward axis, with roll applied first. The new field round-trips through `exportScans()`/`loadXML()`.
- Reworked leaf-area inversion onto a single miss-aware, beam-based equal-weighting algorithm that handles both single- and multi-return data, replacing the previous auto-detected split between a single-return "standard" path and a multi-return "equal weighting" path (the now-unused `filterRaysByBoundingBox()`, `calculateVoxelPathLengths()`, and `findRayIndexByDirection()` helpers and the entire single-return path were removed). Misses (fired pulses that returned nothing — the transmitted beams that form the denominator of the per-voxel transmission probability) are now the canonical input: they are flagged with a per-hit `is_miss` data field (set by `syntheticScan()` and `gapfillMisses()`, carried through imported data when present), queryable via new `LiDARcloud::isHitMiss()` / `hasMisses()` methods and the `LIDAR_MISS_DISTANCE` constant. `calculateLeafArea()` now fails fast with an explicit error if the cloud contains no misses, rather than silently producing biased LAD. Also fixed `invertLAD()` to no longer report a stalled secant solve (which left the estimate near the 0.1 initial guess) as converged — convergence now requires the achieved error to fall below tolerance, so a stalled solve correctly falls back to the average-`dr` formulation.
- Made the leaf-area inversion's per-beam voxel classification independent of how far out a miss point is placed along its beam. Previously a transmitted beam was counted toward the transmission probability only when its hit point fell within a hard-coded 5000 m `scanner_range` (so a miss placed at the synthetic-scan distance and a miss placed at `LIDAR_MISS_DISTANCE` by `gapfillMisses()` were classified differently, and moving the placement distance silently doubled the inverted LAD). A beam is now classified purely geometrically: any beam that passes through the voxel exit is "after voxel" (transmitted) regardless of placement distance, folding misses into the same `E_after` count as any other transmitted return. The `scanner_range` threshold and the separate all-miss-only probability branch were removed. Results are unchanged for existing data; only the previously fragile coupling between the miss placement distance and the inversion is eliminated.
- Documented and made explicit the synthetic-scan return-intensity radiometric model: the `intensity` recorded by `syntheticScan()` is the *range-normalized* return amplitude \f$\rho\cos\theta\f$ (per-primitive `reflectivity_lidar` reflectivity times the incidence-angle cosine) with the \f$1/R^2\f$ range loss of the LiDAR range equation divided back out, so a surface returns the same intensity regardless of scanner-to-target range. The normalization is now routed through a new `LiDARcloud::applyRangeIntensityCorrection()` helper (identity on the value, since the synthetic intensity is generated directly as \f$\rho\cos\theta\f$) that is the single place to switch to a raw range-dependent convention. Full-waveform partial-footprint attenuation is deliberately preserved (it is carried by the fraction of beam sub-rays striking the target — a target property, not a range-geometry loss).
- Added an optional `reflectance` synthetic-scan output column: when `reflectance` is listed in a scan's `ASCII_format`, `syntheticScan()` records the return reflectance in decibels, \f$10\log_{10}|I|\f$ of the range-normalized intensity, following the terrestrial-laser-scanner convention (e.g. RIEGL) in which a perfect Lambertian reflector at normal incidence is 0 dB and all real returns are negative. Returns with no detectable signal (misses, fully grazing, or back-facing hits) are floored at -999 dB rather than \f$-\infty\f$. The `reflectance` token is treated as a computed output rather than a primitive-data field, so it is not overwritten by same-named primitive data.
- Added a robust row/column miss gap-filling path and made `gapfillMisses()` auto-select between it and the existing timestamp path. When returns carry native scan-grid `row`/`column` hit data the new `gapfillMisses_rowcolumn()` fits a per-row generative model (median zenith per row; Theil-Sen azimuth line `intercept + slope·column`, with cross-row Theil-Sen extrapolation of the per-row parameters so blank near-zenith rows are extrapolated rather than only interpolated), which is robust to scanner tilt, azimuth shear, and angular noise without requiring a level or regular scan; the timestamp path is renamed `gapfillMisses_timestamp()` and used as the fallback. Row/column is preferred when both are present; a scan with returns carrying neither now fails fast, while a scan with no returns at all is skipped gracefully. The ASCII loader now retains `row`/`column` columns as hit data (previously discarded) so imported clouds can use this path.
- Made exported ASCII point clouds self-describing: `exportPointCloud()` now writes a leading `#`-prefixed comment-line header listing the column field names (matching the `ASCII_format` columns, including user-defined fields), following the convention recognized by tools such as CloudCompare. A new optional `write_header` argument (default true) suppresses it, and the loader now skips any `#`-prefixed line, so headered files round-trip through `loadXML()` unchanged.
- Added read-only triangulation diagnostics to `triangulateHitPoints()`: the run now tallies the number of candidate triangles the Delaunay pass produced and how many were dropped by each filter, exposed through new `LiDARcloud::getTriangulationCandidateCount()`, `getTriangulationDroppedByLmax()`, `getTriangulationDroppedByAspect()`, and `getTriangulationDroppedByDegenerate()` accessors. The filtering logic was refactored so each dropped triangle is attributed to exactly one primary reason in priority order (`Lmax`, then aspect/separation-ratio, then degenerate area), so the counts reconcile as `candidates == kept + dropped_lmax + dropped_aspect + dropped_degenerate`. No change to which triangles are kept.
- Added per-voxel statistical sampling uncertainty for the leaf-area inversion, following Pimont et al. (2018, RSE 215:343-370). A new `calculateLeafArea()` overload taking a characteristic vegetation `element_width` computes, alongside the unchanged leaf-area point estimate, the sampling variance of LAD via a Beer-Lambert delta-method propagation with two terms: a finite-beam term that decays as 1/N (the binomial variance of the relative density index, guarded against the larger empirical spread of multi-return per-beam transmittance fractions), and an N-independent element-position-variability term derived from the single-element optical depth (omitted, leaving a sampling-only variance, when `element_width <= 0`); the existing two-argument overload delegates to it with a default 5 cm width. The per-voxel sufficient statistics and variance are stored on each `GridCell` (beam count N, relative density index, mean/variance of beam path length, single-element optical depth, LAD variance, and a precomputed 95% CI-validity flag) and exposed through new `getCellBeamCount()`, `getCellRelativeDensityIndex()`, `getCellMeanPathLength()`, `getCellLADVariance()`, single-voxel `getCellLeafAreaConfidenceInterval()`, and group-scale `getGroupLADConfidenceInterval()` (the recommended path; Eq. 39, assuming voxel independence) accessors. Confidence intervals are gated by the Pimont Table-3 validity envelope (`ciValidPimont()`) so untrustworthy single-voxel intervals are refused rather than emitted, with the two-sided z-multiplier obtained from an Acklam normal-quantile approximation. A new `exportLeafAreaUncertainty()` writes a self-describing per-cell file (`cell_index leaf_area beam_count I_rdi LAD_std_error ci_valid`). The uncertainty is conditional on the beams that entered each voxel and does not capture occlusion/coverage bias.
- Added a spinning multibeam scan pattern modeling a rotating multi-channel sensor (e.g. Velodyne, Ouster, Hesai), in addition to the existing uniform-angular-grid raster pattern. A new `ScanPattern` enum (`SCAN_PATTERN_RASTER`/`SCAN_PATTERN_SPINNING_MULTIBEAM`) and `scanPattern`/`beamZenithAngles` fields on `ScanMetadata` are set through a new `ScanMetadata` constructor that takes a vector of per-channel zenith angles in place of `Ntheta` and the zenith range. Each scan-table row is a laser channel fired at its own fixed (generally non-uniformly spaced) zenith angle while each column is a uniform azimuth step, so the pattern reuses the same `Ntheta`×`Nphi` table storage and all downstream processing (ray tracing, hit tables, leaf-area/leaf-angle inversion) is shared with raster scans; `rc2direction()`/`direction2rc()` map a multibeam row to the nearest channel rather than interpolating, and `syntheticScan()` fires each row at its channel angle and records the firing channel index as a `channel` hit-data column. The pattern round-trips through `exportScans()`/`loadXML()` via a new `<scanPattern>` element plus `<beamElevationAngles>` (space-separated per-channel elevation angles in degrees above the horizon, converted internally to zenith) and `<Nphi>` (azimuth-step count), and is queryable through new `LiDARcloud::getScanPattern()` / `getScanBeamZenithAngles()` accessors.

# [1.3.73] 2026-06-06

## Core
- Migrated spammy per-iteration warnings to the existing `WarningAggregator` machinery throughout the core and several plugins, so that repeated identical warnings (per-primitive, per-band, per-voxel, per-CSV-row, per-data-label) collapse to a single deduplicated message with an occurrence count instead of flooding stderr. Affected core paths include `Context::filterObjectsByData`, both `Context::setTileObjectSubdivisionCount` overloads, `Context::loadXML` (missing-subdivision warnings for tile/sphere/tube/box/disk/cone), `Context::loadOsubPData` (per-data-label length-mismatch warnings — now takes a `WarningAggregator&` argument so its messages join the enclosing `loadXML` aggregation), and `Context::loadTabularTimeseriesData`. Plugin paths covered: `AerialLiDARcloud::syntheticScan`, `LiDARcloud::syntheticScan` / `backfillLeavesAlphaMask` / `calculateLeafArea` (`invertLAD` now also takes a `WarningAggregator&`), `CollisionDetection::castRaysGPU` and `slicePrimitivesUsingGrid`, `EnergyBalanceModel::evaluateSurfaceEnergyBalance_{CPU,GPU}` (air-pressure validation), `LeafOptics::groupPrimitivesByObject` and `updateNitrogenBasedSpectra`, `RadiationModel::updateRadiativeProperties` (spectral-type checks) and `runBand` (scattering-disabled-for-band warning), `RadiationModel::writeImageSegmentationMasks{,_ObjectData}` label checks, and `CameraCalibration::preprocessSpectra`. The five `Patch::rotate` / `Triangle::rotate` "cannot rotate primitives in a compound object" warnings and the `spline_interp3` clamp warning were instead given a once-per-process `static bool` guard since they are not called from a single bounded loop.
- Added two `Context::deleteTimeseriesDataPoint()` overloads to delete a single timeseries data point identified by (date, time): one that targets a named variable, and one that removes the matching point from every existing timeseries variable. Both issue a non-fatal warning to stderr if no matching point is found (or, for the labelled overload, if the variable does not exist) and are otherwise no-ops; matching uses the same floating-point date/time encoding as `addTimeseriesData()` and `updateTimeseriesData()`.
- Added a metadata-aware `helios::writeJPEG()` overload that takes a new `helios::ImageEXIFData` struct (`core/include/image_metadata.h`) and embeds EXIF (APP1 / TIFF IFDs) and XMP (APP1 / Pix4D `Camera` namespace) segments directly into the JPEG output. The EXIF serializer (`core/include/exif_writer.h`, `core/src/exif_writer.cpp`) is hand-rolled — no new external dependency — and writes a TIFF header + IFD0 + ExifSubIFD + GPS IFD using bundled `libjpeg-9a`'s `jpeg_write_marker(JPEG_APP0+1, …)`. XMP is generated as RDF/XML via the already-vendored pugixml. The existing 4-arg `writeJPEG()` overload is unchanged, so this is additive.
- Added a `helios::Location::altitude_m` field (default `0.f`) with a new 4-arg constructor and `make_Location(lat, lon, utc, alt)` overload. Existing 3-arg callers continue to work because the new field defaults to 0; equality and stream operators now include altitude. This is so the radiation plugin can write a meaningful `GPSAltitude` EXIF tag relative to a user-specified scene origin altitude rather than treating the local Cartesian origin as sea level. The struct docstring also now flags Helios's non-standard +W longitude convention and notes that EXIF emission flips the sign automatically.
- Added label-only `Context::clearPrimitiveData(label)` and `Context::clearObjectData(label)` overloads that remove a data label from *every* primitive/object (including hidden ones) and release the registered type for that label, so it may subsequently be re-registered with a different type. The per-label type lock is now also released automatically when the last primitive/object holding a label is cleared via the existing UUID-vector overloads (the label reference counter reaching zero now erases the type-registry entry). The associated type-mismatch error and casting-warning messages thrown from `setPrimitiveData()`/`setObjectData()` were rewritten to name the actual public method and to point users at the new `clearPrimitiveData()`/`clearObjectData()` overloads as the way to change an existing label's type.

## Radiation
- Every JPEG written by `RadiationModel::writeCameraImage()` now embeds EXIF (Make, Model, Software, DateTime, FocalLength, FocalLengthIn35mmFilm, FocalPlaneX/YResolution, FNumber, MaxApertureValue, SubjectDistance, ExposureTime, ExposureBiasValue, ExposureMode, WhiteBalance, ISOSpeedRatings, DigitalZoomRatio, PixelXDimension, PixelYDimension, LensMake, LensModel, LensSpecification, Orientation) and a full GPS IFD (lat/lon/alt with hemisphere refs, ImgDirection, DateStamp, TimeStamp), plus an XMP packet in the Pix4D `Camera` namespace with `Camera:Yaw`/`Pitch`/`Roll`. This makes simulated images directly consumable by photogrammetry / structure-from-motion pipelines (OpenDroneMap, COLMAP, Pix4D, Agisoft Metashape) without a sidecar file; the existing JSON sidecar metadata pathway is unchanged and continues to be gated by `enableCameraMetadata()`. GPS coordinates use a flat-earth approximation centered on the Context's `Location` and an explicit Cartesian convention of +Y = geographic North, +X = East, +Z = up; UTC date/time is computed from the Context date+time and Helios's `+W` UTC offset via Julian-day arithmetic to handle year/leap-year rollovers. Camera roll is always written as 0 because `RadiationCamera` does not currently store an up-vector — flagged as a follow-up.
- Added a `CameraProperties::manufacturer` field (and the matching `RadiationCamera::manufacturer` storage) and updated `addRadiationCameraFromLibrary()` to populate it from the camera library's `<manufacturer>` XML element. This decouples Make from Model for EXIF embedding so that a library camera like `Canon_20D` writes `EXIF:Make = "Canon"` and `EXIF:Model = "EOS 20D"` rather than a hardcoded `Make = "Helios"` with `Model = "Canon EOS 20D"` — photogrammetry sensor-calibration databases key on the two tags separately. The legacy `model = "<manufacturer> <model>"` concatenation is preserved in the JSON sidecar metadata path, so JSON consumers see no behavior change; the EXIF populator strips the manufacturer prefix when emitting the Model tag.
- Cameras now sample isotropic sky longwave/thermal emission on a ray miss. `RayTracingBackend::updateSkyModel` gained two new per-band inputs (`camera_diffuse_flux`, `band_emission_flag`) plumbed through the OptiX 6, OptiX 8, and Vulkan backends and their respective camera miss/raygen programs (`rayHit.cu::miss_camera`, `OptiX8DeviceCode.cu::__miss__camera`, `shaders/camera_raygen.comp`); for bands with emission enabled, the camera miss now adds `diffuse_flux / π` to the per-pixel radiance so user-set hemispherical sky thermal flux contributes to camera images instead of returning zero. The diffuse flux is held in a dedicated camera-side buffer rather than reusing the global diffuse-flux buffer because `launchCameraRays` does not refresh that buffer in camera-only dispatches. `RadiationModel::runBand` builds the new per-band vectors from `getDiffuseFlux()` and the per-band `emissionFlag` and uploads them alongside the existing sky-model parameters; the Vulkan descriptor pool was bumped from 62 to 64 storage-buffer slots and the sky descriptor set gained bindings 7-8 to accommodate.

## Plant Architecture
- Fixed USD export for IsaacSim/PhysX consumption: `PhysicsScene` now declares the `PhysxSceneAPI` schema and sets `physxScene:enableGPUDynamics`, `broadphaseType = "GPU"`, and `solverType = "TGS"`; per-link `xformOp:translate` (in both `writePlantStructureUSD()` link bodies and the `writePlantGrowthUSD()` time-sampled animation) is now declared as `float3` rather than `point3f` so it matches the `xformOpOrder` token type expected by USD/PhysX runtimes; and collision meshes now apply `PhysicsMeshCollisionAPI` alongside the existing collision schemas so mesh-based colliders are recognised correctly.
- Reworked the carbohydrate model to split each shoot's single `carbohydrate_pool_molC` into separate `sugar_pool_molC` (mobile) and `starch_pool_molC` (stored) reserves, with `total_carbohydrate_pool_molC` as their sum. Sugar above the upstream-transfer threshold now sequesters a fixed fraction (`starch_sequestration_ratio`) into starch each step, and stored starch is fully mobilized back to sugar on dormancy break (new `Shoot::mobilizeStarch()`, called from `breakPlantDormancy()` and the dormancy-break branch of `advanceTime()`). The carbohydrate parameter defaults were reparameterized to literature values (DeJong & Walton 1989, DeJong & Goudriaan 1989, AL Pica 2022) — notably `stem_density` 54000 → 675000 g m⁻³, `maturity_age` 180 → 120 d, a derived SLA, and a carbohydrate-fraction reformulation. Object data written by the model now exposes `sugar_pool_molC` and `total_carbohydrate_pool_molC` in place of the old `carbohydrate_pool_molC`.
- Made plant maintenance respiration temperature-dependent: rates are now stored per-plant at a 20 °C reference (`r_m_w_20`/`r_m_r_20`) and scaled by a Q10 of 1.8 against the prevailing air temperature each step via the new `PlantArchitecture::adjustPlantMaintenanceRespiration(Ta)`, replacing the previous constant rate and the separate dormant-respiration multiplier.
- Fixed carbohydrate accounting in the growth model: `calculateShootInternodeVolume()` now sums per-phytomer volumes (consistent with the growth/abortion accounting) instead of multiplying the whole-tube volume by the phytomer count; the per-phytomer construction cost that was double-charged in `appendPhytomer()` was removed; growth-respiration carbon is now charged explicitly per phytomer and reported as new `daily_growth_respiration` object data; a phytomer whose own pool cannot cover its construction cost now draws from its parent shoot rather than silently driving the pool negative; and shoots whose total pool reaches zero (or that have negative/degenerate volumes) are now pruned immediately.
- Retuned several library models: the almond tree gained longer internodes and more nodes per scaffold/shoot, higher gravitropic curvature, and adjusted bud-break probabilities for a fuller canopy, and its leaf/bark textures are now referenced by bare filename (resolved through the normal asset search) rather than an absolute `resolvePluginAsset()` path; the maize and sorghum phyllotactic angle, wave period/amplitude, leaf-buckle angle, and sorghum gravitropic curvature were re-narrowed to their pre-1.3.72 values.

## Collision Detection
- The CPU ray tracer now respects texture transparency, matching the GPU radiation ray tracer: when a ray strikes a primitive textured with an image that has a transparency (alpha) channel, the texel at the intersection point is tested against the texture's transparency mask, and hits on transparent texels are rejected so the ray passes through to geometry behind. Implemented as a new `isHitTexelOpaque()` helper plus cached `transparency_mask`/`texture_size`/`uv` fields on `CachedPrimitive` (populated during `buildPrimitiveCache()` to keep parallel traversal thread-safe); the fallback uncached and single-primitive paths build the mask from the Context on demand. Primitives without a transparency channel (untextured, or e.g. JPEG textures) keep a null mask and are treated as fully solid, preserving previous behavior.

## LiDAR
- Synthetic-scan hit points are now colored by sampling the primitive's texture image at the intersection point (decoding the PNG/JPEG once per texture into a cached RGB map and interpolating the patch/triangle UV at the hit) rather than using the primitive's flat base color, so textured leaves and other primitives produce realistically colored point clouds. Also fixed the recorded hit UUID, which was being remapped a second time through the `ID_mapping` table even though the ray tracer already returns the true Context UUID.
- Added `LiDARcloud::exportScans()`, which writes an XML metadata file describing all scans plus one ASCII point-cloud data file per scan (named `<stem>_<scanID>.xyz` beside the XML); the XML can be re-loaded with `loadXML()`. Relatedly, `loadXML()` now resolves a scan's data file by trying `input/<file>`, then a cwd-relative/absolute path, then the XML file's own parent directory, so a metadata+data bundle loads correctly regardless of working directory.
- Added optional Gaussian range (along-beam) measurement noise for synthetic scans, configured per scan via a new `<rangeNoiseStdDev>` XML element (meters; default 0 = no noise) and exposed through a new `rangeNoiseStdDev` field on `ScanMetadata`, the corresponding `ScanMetadata` constructor argument, and a `LiDARcloud::getScanRangeNoiseStdDev()` accessor. During `syntheticScan()` the measured range of each return is perturbed by an independent zero-mean Gaussian draw (using the Context RNG, so `Context::seedRandomGenerator()` makes scans reproducible) and the hit point is reconstructed along the nominal beam direction — producing physically realistic *anisotropic* positional error (displacement along the beam, not isotropic in x/y/z) consistent with how established LiDAR simulators (HELIOS++, BlenSor) model ranging error. Misses are not perturbed. The new field round-trips through `exportScans()`/`loadXML()`.
- Added optional Gaussian angular (beam-pointing) jitter for synthetic scans, the across-beam complement of the range noise above, configured per scan via a new `<angleNoiseStdDev>` XML element (radians; default 0 = no jitter) and exposed through a new `angleNoiseStdDev` field on `ScanMetadata`, the constructor argument, and a `LiDARcloud::getScanAngleNoiseStdDev()` accessor. During `syntheticScan()` the nominal direction of each pulse is perturbed by an independent zero-mean Gaussian angular offset (small-angle tilt in the plane perpendicular to the beam) before ray tracing, so the whole beam — including any divergence cone and finite aperture — rotates together; the resulting lateral positional error scales with range (≈ range·σ), giving the across-beam axis of the per-point error ellipsoid (distinct from beam divergence, which models within-beam footprint spread). Misses are not perturbed. The new field round-trips through `exportScans()`/`loadXML()`.
- Generalized synthetic-scan primitive-data transfer: `syntheticScan()` now copies *any* scalar primitive-data field (`float`/`double`/`int`/`uint`) named in a scan's ASCII column format onto its hit points, rather than only the hardcoded `object_label` and `reflectivity_lidar` labels. The scan column format is the source of truth — adding a non-standard label to it makes the scanner sample that primitive data per hit — and the special `reflectivity_lidar` semantics (modulating hit intensity) are preserved. Geometry/standard tokens (coordinates, colors, row/column, zenith/azimuth, `raydir`) continue to be handled by the file I/O path and are never treated as primitive-data labels.
- Hardened `gapfillMisses()` against out-of-bounds reads and runaway fills on ASCII point clouds that lack row/column indices (whose angular grid is reconstructed from timestamps). Unsigned `size() - 1` loop bounds that could underflow on empty/single-hit tables were rewritten as `r + 1 < size()`; per-beam `dt`/`dtheta` arrays are now value-initialized; the routine bails out early (returning no filled points) when fewer than two cleaned hits remain or when the reconstructed timestamp spacing is non-finite or non-positive; the per-gap fill count is capped at the scan's row count; and reconstructed grid positions outside the scan's row/column range are skipped. This fixes a non-deterministic crash on the multi-return file-import path.
- Replaced the s_hull_pro 2D Delaunay triangulation library with [CDT](https://github.com/artem-ogre/CDT) (v1.4.4, bundled header-only in `plugins/lidar/lib/CDT`) as the engine behind `triangulateHitPoints()`. CDT uses robust geometric predicates, so the previous per-scan rotate-and-retry recovery loop (which retried triangulation up to three times, rotating the azimuth coordinate by 0.25·π each time to dodge s_hull's non-robust-predicate failures) was removed; a triangulation failure is now deterministic and the affected scan is skipped. The `Shx`/`Triad` point/triangle types and the `de_duplicate()` helper that `LiDAR.cpp` still relies on were reduced to minimal self-contained definitions in the new `triangulation_cdt.h` adapter, and `s_hull_pro` was deleted entirely. The 1e-6 input-coordinate snapping (for cross-architecture determinism of the `cart2sphere` inputs) is retained. This also resolves a latent licensing mismatch — s_hull_pro is GPL-3.0 while Helios is GPL-2.0; CDT is MPL-2.0. No public API change.

## Solar Position
- Fixed `SolarPosition` to honor fractional UTC offsets: the local standard time meridian (`LSTM`) was truncated to an integer, so half-hour zones (e.g. India, +05:30) snapped to the nearest whole hour. `LSTM` is now computed in floating point.

## Project Builder
- The GUI UTC-offset field is now a `float` (was `int`), so fractional-hour time zones can be entered and are passed through to the Context `Location` without truncation.

## Visualizer
- Zero-initialized the `Visualizer` OpenGL handle members (`framebufferID`, `depthTexture`, `texArray`, `texture_array_layers`, and the offscreen FBO/texture handles) at declaration. In headless mode the windowed-only shadow-map framebuffer and depth texture are never created, so `depthTexture`/`framebufferID` were left uninitialized; the render path unconditionally binds `depthTexture` as the shadow map, so a headless instance constructed after a windowed instance was destroyed could bind a stale GL texture name left in freed memory, producing `GL_INVALID_OPERATION` and a driver-side crash on macOS (observed as a segfault in the `Visualizer::PNG with transparent background` self-test when run after the windowed `printWindow` regression test). Known remaining issue: the windowed-mode `printWindow` self-test (`selfTest.cpp:673`) can still intermittently crash on macOS due to a separate, timing-sensitive GL-driver worker-thread race that only surfaces after many Visualizer create/destroy cycles in one process; this does not affect normal single-Visualizer usage and is tracked separately.

# [1.3.72] 2026-05-06

## Core
- Added `Context::deleteTimeseriesVariable()` to delete a single timeseries variable and all of its data points, identified by label. Issues a non-fatal warning if the variable does not exist; complements the existing `clearTimeseriesData()` (which removes all variables) and `updateTimeseriesData()` (which modifies a single point).

## Plant Architecture
- Added leaf-to-fruit nitrogen translocation in `removeFruitNitrogen()`. Per-plant fruit demand is now aggregated across all fruiting buds and first satisfied from the available pool; any remaining shortfall is drawn from leaves, with old leaves (age ≥ `remobilization_age_threshold`) donating first and young leaves serving as a fallback. Per-leaf availability uses the same `(current_N_area − minimum_leaf_N_area) × leaf_remobilization_efficiency` reserve as leaf-to-leaf remobilization, distributed proportionally across source leaves; no stress-acceleration multiplier is applied because withdrawal is governed by fruit demand rather than stress signaling. Residual demand that even leaves cannot cover is silently absorbed, preserving the preexisting fail-soft accounting.
- Petiole geometry is now suppressed when either `petiole.radius` or `petiole.length` is zero (previously only radius=0 suppressed it); in that case no petiole tube object is created and leaves attach directly at the internode tip. Vertices are still computed so leaf orientation is well-defined.
- Added `Phytomer::rotatePetiole(petiole_index, AxisRotation)` for solid-body rotation of a petiole and all leaves anchored to it (the terminal floral bud and its peduncle/inflorescence, anchored to the internode, are unaffected). Pitch rotates about the stored `petiole_rotation_axis` using the construction-time `abs(pitch)` convention, yaw rotates about the internode axis, and roll rotates about the petiole's current length axis. Used internally by the sorghum flag-leaf rule, which now sets the terminal phytomer petiole pitch to a small non-zero value (5°) to keep the rotation axis well-defined and applies an additional +25° solid-body petiole rotation so the flag leaf clears the panicle.
- Reworked leaf orientation on curved stems: the legacy roll term `(acos(internode_axis.z) − roll)` is removed and replaced by a curvature-aware blade-up correction applied after the pitch/yaw chain. The leaf is rolled about its own length axis (the petiole tip axis) by an angle scaled by `min(petiole_length / leaf_size, 1)` and clamped below 90°, so leaves on long petioles hang at their natural angle while leaves that hug the stem follow stem curvature. Also fixed leaf-wave vertex displacement to be applied along the post-rotation surface normal rather than along world Z, so wave bumps no longer flatten visually past the buckle.
- Tightened maize and sorghum library parameters: widened phyllotactic angle (170–190° → 155–205°), increased leaf buckle angles, increased sorghum wave amplitude, lengthened maize wave period (0.1 → 0.15), and relaxed sorghum gravitropic curvature (−1000…−400 → −800…−200) for less-extreme stem droop.

## Leaf Optics
- Added Fluspect-B SIF parameters `V2Z` (violaxanthin↔zeaxanthin de-epoxidation state) and `fqe` (intrinsic fluorescence quantum efficiency scalar) to `LeafOpticsProperties` and `LeafOpticsProperties_Nauto`. They are ignored by the PROSPECT reflectance/transmittance calculation; on every `LeafOptics::run()` call (and per-bin in the nitrogen-auto path), Helios now writes an 11-element `fluspect_biochem_<label>` global-data vector containing `[Cab, Cca, Cw, Cdm, Cs, Cant, Cp, Cbc, N, V2Z, fqe]` and stamps the primitive data label `fluspect_spectrum` on processed UUIDs so the radiation plug-in's SIF pipeline can identify fluorescing leaves and look up their biochemistry by label.

## Photosynthesis
- Added an implementation of the von Caemmerer (2021) steady-state C4 photosynthesis model, exposed via `setModelType_C4()` and a new `C4ModelCoefficients` struct that mirrors the C3 Farquhar API (four temperature-response setter overloads per rate parameter `Vpmax`/`Vcmax`/`Jmax`/`Rd`/`gm`, plus directly-editable kinetic constants and structural scalars). Includes a fail-fast species library (`SetariaViridis_vC2021`, `GenericC4_vC2000`, `Maize_Massad2007`) accessed via `setC4CoefficientsFromLibrary()`, per-UUID and per-material coefficient assignment with full material-data serialization, a `setCm()` override for direct mesophyll-CO2 prescription (testing/validation against the paper's reference spreadsheet), and new optional output primitive data `Cm` (mesophyll cytosolic CO2) and `Vp` (PEP carboxylation rate). The `limitation_state` output uses 1 = enzyme-limited and 2 = electron-transport-limited for the C4 model.
- Added mesophyll conductance `gm` to the Farquhar C3 model via four `setMesophyllConductance_gm()` overloads on `FarquharModelCoefficients` (constant / Arrhenius / peaked / peaked+dHd) with the same temperature-response framework as the other rate parameters. When `gm` is finite, net assimilation is obtained by solving the Ethier & Livingston (2004) / Sharkey et al. (2007) quadratics derived from `Cc = Ci - A/gm` for the Rubisco- and electron-transport-limited branches; the default value is +infinity, which short-circuits to the legacy `Cc ≡ Ci` path and reproduces the original Farquhar `A` bit-for-bit so existing code and parameter libraries that do not set `gm` are unaffected.

## Radiation
- Added a solar-induced chlorophyll fluorescence (SIF) modelling pipeline to `RadiationModel`, exposed through a new SIF camera type. Users add a camera via `addSIFCamera()` (taking a list of user-defined emission bands, a `SIFCameraProperties` struct with `excitation_bin_width_nm` and `excitation_scattering_depth`, and standard camera geometry); `isSIFCamera()` queries whether a label was registered as SIF. Helios auto-creates internal excitation bands spanning 400–750 nm at the requested bin width, ray-traces them to populate per-leaf APAR (with optional inter-leaf scattering when the user wants accurate NIR APAR), evaluates a per-leaf Fluspect-B excitation→emission kernel (Vilfan 2016, ported in `FluspectB.cpp`) cached by biochemistry label + bin width, scales by the van der Tol (2014) rate-coefficient quantum yield Φ_F (read from `electron_transport_ratio` and `temperature` primitive data), integrates per emission-band wavelength range, and injects the resulting per-leaf top/bottom source flux (Mf/Mb) into the standard `runBand()` emission loop so escape and reabsorption are 3D-faithful. Excitation bands are piggy-backed onto regular non-SIF dispatches when present, and cached APAR is invalidated when radiative properties change. SIF-flagged emission bands bypass the Stefan-Boltzmann ε+ρ+τ=1 check (still enforcing ρ+τ ≤ 1) and skip the broadband σ·ε·T⁴ fallback for primitives without an SIF source flux, so non-emitting primitives (ground, sensors) do not inject thermal energy into visible/red SIF bands. Each emission band is locked to one excitation bin width — re-flagging it from a second camera with a different width is an error.
- CMake now disables the Vulkan radiation backend (rather than emitting an unresolvable `-lvulkan` linker flag that broke downstream linking) when no Vulkan loader is installed on Linux/macOS, with a status message pointing at the appropriate install command.
- `VulkanComputeBackend::copyScatterToRadiation()` now sizes the scatter→radiation memcpy by `launch_band_count` rather than the global `band_count`, fixing an OOB read crash whenever a `runBand` dispatch is a strict subset of all bands (e.g., a SIF emission-only dispatch following an excitation-band dispatch that raised the global band count).
- `addRadiationCamera()` now warns once per camera (aggregated across all bound bands) when a camera is bound to a band with `scatteringDepth == 0`, since camera pixels for that band would otherwise read as zero with no diagnostic.
- Spectral-camera auto-exposure now anchors to the 95th percentile mapped to ~0.7 instead of the median mapped to 0.18, so narrow scientific bands (fluorescence, thermal IR, Fraunhofer-line retrievals) where most of the frame reads near zero no longer drive the gain to astronomical values and saturate the subject.
- `runBand()` now skips cameras whose bound bands don't intersect the current dispatch, avoiding wasted full-camera launches when (e.g.) running PAR with a SIF camera registered.
- BVH traversal kernels (`traverse_bvh`, `traverse_cwbvh`) drop the unused `hit_prim_type` and `hit_uv` outputs and the corresponding leaf-data load in cwBVH, removing dead reads from every camera/diffuse/direct/pixel-label raygen path.

## Visualizer
- Fixed `colorContextPrimitivesByObjectData()` (no-arg overload) so that orphan primitives (those with no parent compound object) are colored by the colormap at value 0 — matching the existing behaviour for compound-object primitives whose parent object lacks the data label, and matching the behaviour of `colorContextPrimitivesByData()` for primitives without primitive data. Previously orphans were rendered with their base RGBA, which left ground tiles and other standalone primitives showing through as their default color (e.g., the green from `Context::addTile`) instead of participating in the colormap.
- Colorbar ticks are now filtered to the colorbar's `[cmin, cmax]` range (with a small epsilon) before placement, so a fixed-range colorbar no longer shows orphan labels at "nice" tick values that `generateNiceTicks()` extends past the data range.

# [1.3.71] 2026-04-14

## Core
- OBJ loader now generates unique material names when loading multiple OBJ files with colliding MTL material names (e.g., Blender's default "Material.001"), instead of silently reusing the first registered material.
- Added `Context::updateTimeseriesData()` method to modify the value of an existing timeseries data point, identified by its (Date, Time) key. Throws a runtime error if the variable or specified timestamp does not exist.
- `helios::writeEXR()` now maps common channel name aliases (`red`/`green`/`blue`/`alpha`, case-insensitive) to the standard EXR channel names `R`/`G`/`B`/`A` so that images written with descriptive band labels are recognized as RGB by external EXR viewers.

## Plant Architecture
- Added `writePlantStructureUSD()` method to export plant structures as USDA files with PhysX articulated rigid bodies for NVIDIA IsaacSim physics simulation. Each tube segment becomes a capsule-shaped rigid link connected by spherical joints whose local frames encode the rest-pose orientation (zero joint angle reproduces the authored pose), with spring/damper drives derived from beam bending stiffness. Visual meshes use smooth area-weighted faceVarying normals and indexed primvars, materials are nested under the default prim, and a single shared angular drive replaces the previous per-axis rotX/rotY drives.
- Added `registerGrowthFrame()`, `writePlantGrowthUSD()`, `clearGrowthFrames()`, and `getGrowthFrameCount()` methods to capture per-step plant geometry snapshots and export them as a time-sampled USDA animation for Blender. Organs that appear during growth are toggled visible via scale/visibility keyframes, with step-style hold keyframes preventing interpolation between growth frames.
- Fixed `readPlantStructureXML()` to use the plant instance's base position instead of the origin when reconstructing the first internode of the base shoot.
- Fixed operator-precedence bug in `random_float()` helper used by Cowpea phytomer generation, where `RAND_MAX / (max - min)` was being divided before the cast instead of after, producing skewed random ranges.
- Floral bud `age` is now tracked from the time of bud break and written as object data on inflorescence and peduncle objects (when the `age` output is enabled), so flower/fruit organs report a meaningful age rather than inheriting the parent phytomer's age.

## Leaf Optics
- `LeafOptics::run()` now assigns spectra to newly added primitives within an existing object, instead of skipping them when the object's nitrogen content has not changed enough to trigger a bin reassignment.

## Photosynthesis
- Reformulated TPU limitation in the Farquhar model to compare at the assimilation level (`A_TPU = 3*TPU - Rd`) rather than via `Wp = 3*TPU*Ci/(Ci - Gamma*)`, eliminating the singularity at `Ci = Gamma*` that produced non-physical assimilation values when intercellular CO2 approached the compensation point. Also fixed `evaluateCi_Farquhar()` to read `TPUflag` from the model coefficients struct instead of the (uninitialised) variables vector.

## Plant Hydraulics
- Fixed `computeCapacitance()` to use the first-derivative finite-difference stencil `(f2 - f0)/(2h)` instead of the second-derivative stencil `(f0 - 2f1 + f2)/h^2`, since hydraulic capacitance is defined as `Wsat / (dpsi/dw)`.
- Fixed `setStemHydraulicConductanceTemperatureDependence()` to modify the stem conductance struct instead of the root conductance struct.
- Fixed `setLeafHydraulicCapacitanceFromLibrary()` parameters: `PistachioFemale` had a positive (physically impossible) osmotic potential at full turgor and used Walnut's RWC at turgor loss; the unknown-species fallback claimed to be Walnut but used Western Redbud values.
- Fixed per-primitive coefficient lookup in `updateLeafWaterPotentialsOfPlant()`, which indexed `modelcoeffs_map` by the loop counter instead of the primitive UUID, silently discarding any per-primitive coefficients set via `setModelCoefficients(coeffs, UUIDs)`.
- Fixed non-steady-state leaf RWC update to divide the net flux by `saturated_specific_water_content`, so that leaves with a larger water reservoir respond more slowly (previously the dimensionless RWC was incremented by raw `mol/m^2` flux).
- Fixed `computeConductance()` and `updateRootAndStemWaterPotentialsOfPlant()` convergence test to use `fabs()` instead of `abs()`, which on float arguments could resolve to the integer overload and truncate intermediate values (also caused `delta_psi` in the root/stem solver to be signed, allowing premature exit).
- Added `setLeafHydraulicCapacitance()` overload that accepts an explicit `saturated_specific_water_content` argument.

## Parameter Optimization
- Added four new optimization algorithms: L-BFGS and BOBYQA (local, NLopt-backed), SLSQP (local constrained, NLopt-backed), and Adam/AdamW (noise-tolerant, no external dependency). The existing GA, BO, and CMA-ES algorithms are unchanged.
- Added a composable gradient architecture (`GradientSource`, `makeGradientFunction()`, `makeFDGradientSource()`, `makeFDGradient()`) that lets users mix analytic/AD gradients with centered finite differences on a per-parameter basis, plus a `ConstrainedSimulation` overload that returns the objective, constraints, and all sensitivities in a single cached forward pass.
- Added three new `ParameterOptimization::run()` overloads for gradient-based, constrained, and combined-simulation optimization, and an automatic default-algorithm selector chosen from parameter properties and the overload called.
- NLopt 2.10.1 is now bundled under `plugins/parameteroptimization/lib/nlopt-2.10.1/` and built as a static library when CMake is configured; a system-installed NLopt is used as a fallback. If NLopt is unavailable, L-BFGS/BOBYQA/SLSQP are disabled and the remaining algorithms still build. Credit to Kyle Rizzo for developing the kernel-extraction/AD-enabling extensions.

## Radiation
- Added Basler acA2500-20gc (color, GigE) and acA2500-20gm (monochrome, GigE, base + 730 nm and 850 nm bandpass variants) to the camera library.
- Fixed `RayTracingGeometry::validate()` to size shared per-primitive arrays (`primitive_types`, `transform_matrices`, `object_subdivisions`, `twosided_flags`, `solid_fractions`, `object_IDs`, `primitive_IDs`) by `primitive_count` only; bbox geometry is stored in its own `bboxes.UUIDs` / `bboxes.vertices` buffers, so the previous `primitive_count + bbox_count` expectations crashed validation in Debug builds with periodic boundaries enabled.
- Vulkan backend now destroys the `band_map_buffer` during teardown, fixing a Vulkan resource leak on RadiationModel destruction.
- `updateRadiativeProperties()` now writes reflectivity/transmissivity directly into the flat `material_data` buffers via index helpers, eliminating large nested `std::vector` temporaries (previously `O(Nsources * Nprimitives * Nbands * Ncameras)` of nested allocation followed by a redundant `flatten()` copy).
- Camera output now records the actually applied exposure gain and white balance factors on the `RadiationCamera` and writes them to the camera metadata JSON, so downstream tools can recover the linear-radiance scaling that was applied to a saved image.
- Fixed `blendSpectra()` weight-sum check to allow floating-point rounding (tolerance `1e-5`) instead of requiring exact equality to 1, which previously rejected mathematically valid weight combinations.

## Visualizer
- Fixed `addPoint()` argument list, which was passing the point size into the wrong parameter slot of `GeometryHandler::addGeometry()` after a recent signature change.

## Build System
- CMake now checks at configure time that the installed CUDA Toolkit version does not exceed the NVIDIA driver's supported CUDA version, preventing cryptic `OPTIX_ERROR_INVALID_INPUT` failures at runtime due to incompatible device code.

# [1.3.70] 2026-03-19

## Plant Architecture
- `deletePlantInstance()` now cleans up hidden prototype primitives from the Context when all plant instances have been deleted, preventing orphaned hidden primitives and materials that could never be freed. Added optional `include_hidden` parameter to `getAllPlantUUIDs()` to allow querying hidden prototype primitives.

## Radiation
- Fixed camera pixel label UUID mapping where the CPU-side conversion from internal primitive indices to Helios UUIDs produced incorrect labels when `buildGeometryData` reordered primitives by parent object. The GPU intersection programs already store actual UUIDs directly, so the redundant conversion was removed.

## Build System
- CMake now verifies that the CUDA language can actually be enabled (e.g., Visual Studio MSBuild integration is installed) before attempting a GPU build in the radiation, collision detection, and energy balance plugins, preventing cryptic build failures when the CUDA toolkit is installed without Visual Studio integration.
- Bundled Vulkan SDK headers and glslang 16.2.0 shader compiler source with the radiation plugin.

# [1.3.69] 2026-03-16

## Core
- Removed redundant `setColor()` call in `addConeObject()` that was re-applying the color already set on individual triangles during construction.

## Plant Architecture
- Renamed generic `Material.002` material in `PetiolulePrototype` OBJ/MTL assets to descriptive `petiolule` label.

## Radiation
- Removed bundled OptiX 5.1 libraries and headers (linux64-5.1.0, windows64-5.1.1) and all legacy `OPTIX_VERSION_LEGACY` CMake code paths, since OptiX 5.1 support was superseded by OptiX 6.5 and 8.1 backends.
- Fixed multi-tile camera rendering in the OptiX 8 backend where `__raygen__camera()` and `__raygen__pixel_label()` used per-tile resolution instead of full image resolution for ray direction computation, causing black pixels in tiles beyond the first (e.g., iPhone 12 Pro Max at 3024×4032 with 100 AA samples).
- Fixed camera closest-hit for triangle primitives in the OptiX 8 backend to use the intersection program's face attribute instead of recomputing the surface normal from canonical patch vertices, which produced incorrect face orientation and black triangle pixels.
- Fixed camera pixel buffer zeroing in the OptiX 6 backend so that multi-tile renders for the same camera accumulate correctly rather than re-zeroing between tiles.
- Specular reflection was missing in OptiX 8 camera rendering path: camera-weighted source fluxes are now uploaded and specular contributions are accumulated per-camera in the direct miss program.

# [1.3.68] 2026-03-15

## Core
- OBJ loader now registers MTL materials in the Context material system and assigns them to loaded primitives, enabling material-based queries and rendering workflows for imported OBJ meshes.
- Added `renameMaterial()` method to allow renaming material labels while preserving all properties and deduplication aliases for auto-generated materials.
- Added `clearTimeseriesData()` method to remove all timeseries variables and their associated date/time values from the Context.

## Plant Architecture
- Plant organ materials (stems, petioles, leaves, flowers, fruit, peduncles) are now given descriptive names based on plant name and shoot type (e.g., "bean_trifoliate_leaf") instead of opaque auto-generated hash labels.
- Added `setProgressCallback()` method to `PlantArchitecture` for receiving real-time `(float progress, std::string message)` updates during `advanceTime()` and `adjustFruitForObstacleCollision()`, enabling GUI and Python binding integration. Added `setCallback()` to `ProgressBar` to support this.

## Visualizer
- Reverted colorbar tick clamping that was incorrectly removing valid tick marks at the data range boundaries.

# [1.3.67] 2026-03-11

## Radiation
- Replaced compile-time backend selection with runtime GPU hardware probing: the radiation model now auto-detects the best available backend (OptiX 8 → OptiX 6 → Vulkan) at startup, with clear diagnostic errors when no compatible GPU is found.
- Bundled Vulkan headers and the glslang shader compiler with the plugin, eliminating the requirement to install the Vulkan SDK on all platforms (Windows now has zero external Vulkan dependencies).

# [1.3.66] 2026-03-05

## Core
- Added `writeEXR()` functions for writing single-channel and multi-channel float images to OpenEXR files with lossless ZIP compression, using the tinyexr header-only library.

## Radiation
- Added `writeCameraImageDataEXR()` and `writeDepthImageDataEXR()` methods for exporting camera and depth data to EXR files, preserving full floating-point precision.

## Visualizer
- Fixed bug in colorbar ticks where ticks could extend past the colorbar.

## Radiation
- Added OptiX 8.1 ray tracing backend for NVIDIA systems with driver ≥ 560. This resolves the driver 590+ incompatibility that prevented the OptiX 6.5 backend from working on modern NVIDIA drivers. The backend is selected automatically at build time: driver ≥ 560 uses OptiX 8.1; driver < 560 continues to use OptiX 6.5.

# [1.3.65] 2026-02-27

## Core
- Expanded `loadTabularTimeseriesData()` to support combined "datetime" columns (ISO-8601 with timezone offsets, compact YYYYMMDDHH/YYYYMMDDHHMM, space-separated date+time), a "time" column (HH:MM, HH:MM:SS), compact 8-digit date strings, and date format synonyms (e.g., "YYYY-MM-DD", "DD/MM/YYYY").
- Fixed `Tube::pruneTubeNodes()` to correctly partition and delete primitives using the proper UUID ordering, and fixed `Tube::updateTriangleVertices()` loop order to match `addTubeObject()` so that colors stay mapped to the correct segments.

## Radiation
- Added Vulkan compute backend with software BVH traversal, enabling GPU-accelerated ray tracing on AMD, Intel, and Apple Silicon GPUs without requiring CUDA or OptiX. Backend selection is now automatic based on available hardware, with `FORCE_VULKAN_BACKEND` CMake option for testing. The OptiX backend now handles its own launch batching internally rather than in `RadiationModel`. Tile sub-patches are treated as individual patches for cross-backend compatibility, and the Prague sky model parameters are now properly passed to all backends.

## Parameter Optimization
- Major overhaul: added Bayesian Optimization (Gaussian Process with UCB acquisition) and CMA-ES algorithms alongside the existing Genetic Algorithm. New `setAlgorithm()` API replaces the old `OptimizationSettings` struct, with configurable crossover operators (BLX-alpha, BLX-PCA), mutation operators (per-gene, isotropic, hybrid PCA), integer/categorical parameter types, fitness caching, and `explore()`/`exploit()` factory presets for each algorithm.

## Plant Hydraulics
- Fixed sign error in turgor pressure term of the water potential equation in the documentation.

## LiDAR
- Updated multi-return triangulation filter documentation to reflect first-return filtering and corrected separation ratio threshold.

# [1.3.64] 2026-01-30

## Core
- Added non-throwing path resolution functions `tryResolveFilePath()` and `tryResolvePluginAsset()` that return empty paths instead of throwing exceptions when files are not found.

## Plant Architecture
- Refactored `resolveTextureFile()` to use non-throwing path resolution functions, eliminating exception handling for file probing.
- Added overloaded `PlantArchitecture::getPlantInternodeObjectIDs()` that can take a shoot type label string in order to only get object IDs for that shoot type.

## Radiation
- Refactored ray tracing architecture with backend abstraction layer to enable future support for OptiX 7.7 and Vulkan backends while maintaining backward compatibility with OptiX 6.5. This is a major overhaul, but should be fully backward compatible - please report any errors you encounter.
- Added type-safe buffer indexing utilities (`BufferIndexing.h`, `IndexTypes.h`) to eliminate manual index calculations and prevent indexing errors in multi-dimensional GPU buffers.

# [1.3.63] 2026-01-21

## Core
- Updated docs to be mobile friendly with slide-out sidebar navigation and hamburger menu.

## LiDAR
- Removed direct CUDA dependency; ray tracing now uses the CollisionDetection plugin for GPU acceleration.
- Renamed `calculateLeafAreaGPU()` to `calculateLeafArea()` (old methods deprecated but still available).
- Added `enableGPUAcceleration()` and `disableGPUAcceleration()` methods to control CollisionDetection GPU usage.
- Added adaptive triangulation filtering for multi-return data using separation ratio thresholds.
- Improved `gapfillMisses()` to track filled grid positions and avoid duplicate gap-filled points.

## Plant Architecture
- Refined carbohydrate model with new parameters for structural vs non-structural carbon tracking (`carbohydrate_percentage`, `stem_structural_carbon_percentage`, `living_wood_fraction`, `dormant_respiration_fraction`) and separate upward/downward transfer thresholds.
- Added `vegetative_bud_break_probability_max` parameter to ShootParameters for controlling maximum bud break probability.
- Added `updateShootFruitCounts()` and `getShootInternodeObjectIDs()` methods.
- Added additional internode object data outputs for carbon model diagnostics (`carbohydrate_pool_molC`, `daily_net_photosynthesis`, `daily_respiration`, `daily_growth`).
- Added two new almond tree model variants: `almond_aldrich` and `almond_wood_colony`.

# [1.3.62] 2026-01-12

## Core
- Fixed `Tube::appendTubeSegment()` to correctly add triangles for new segments using proper vertex indices instead of hardcoded values.
- Refactored `readPNGAlpha()` to use RAII patterns for proper resource management and added PNG signature validation.
- Fixed `cart2sphere()` singularity when converting vectors pointing straight up or down (gimbal lock), which caused camera orientation issues.

## Voxel Intersection
- The voxel intersection plug-in has been deprecated. Use the collision detection instead.

## Collision Detection
- All functionality from the voxel intersection plug-in has been incorporated in the collision detection plug-in. This also includes an OpenMP fallback if no GPU is available.

## Photosynthesis
- Added `electron_transport_ratio` (J/Jmax) as optional output primitive data for computing fluorescence quantum yield.

## Plant Architecture
- Added `listShootTypeLabels()` method with three overloads to discover available shoot types: query the currently loaded model (no parameters), query any model by name (string parameter), or query a plant instance by ID (uint parameter).
- Added `resolveTextureFile()` static method for simplified asset path resolution when loading textures and OBJ models.
- Updates to pistachio and walnut model parameters.
- Fixed nitrogen model to track all leaves in the nitrogen map even when no nitrogen is available in the pool.

## Leaf Optics
- Added optional primitive data output for biochemical properties (chlorophyll, carotenoid, etc.) when using nitrogen-based automatic mode.

## Radiation
- Fixed horizontal mirroring in camera output functions: `writePrimitiveDataLabelMap()`, `writeObjectDataLabelMap()`, `writeImageBoundingBoxes()`, `writeImageSegmentationMasks()`, `writeCameraImage()`, and related methods.
- Refactored COCO annotation generation in `writeImageSegmentationMasks_ObjectData()` to ensure 1:1 correspondence between annotations and their attribute values.
- Fixed `runBand()` to validate band labels from the input parameter rather than an internal variable, which caused incorrect error messages when invalid bands were passed.

# [1.3.61] 2025-12-17

## Core
- Fixed CMake linkage visibility for `stdc++fs` library on older GNU compilers (< 9.0) by specifying `PRIVATE` visibility.
- Added `compact` parameter to `WarningAggregator::report()` for single-line warning summaries.

## Energy Balance
- CUDA is now optional. Plugin uses three-tier execution: GPU (CUDA), OpenMP (parallel CPU), or serial CPU fallback. OpenMP is recommended for most workloads.
- Added `enableGPUAcceleration()`, `disableGPUAcceleration()`, and `isGPUAccelerationEnabled()` methods to control GPU usage at runtime (only available when compiled with CUDA).

## Collision Detection
- Added runtime warning when OpenMP is not available, recommending its installation for better performance.

## Plant Architecture
- Added nitrogen model for simulating nitrogen uptake, allocation, remobilization, and stress effects on plant growth. Uses area-based nitrogen tracking (g N/m²) with three-level pool structure (root → available → per-leaf). Calculates nitrogen stress factor (0-1) for use by other plugins.

## Leaf Optics
- Added nitrogen-based automatic leaf optics mode that computes chlorophyll and carotenoid content from leaf nitrogen concentration. Uses adaptive binning to limit computational overhead while maintaining spectral fidelity across nitrogen gradients. Integrates with PlantArchitecture nitrogen model via `leaf_nitrogen_gN_m2` object data. 

# [1.3.60] 2025-12-08

## Core
- Added vector-scalar arithmetic operators for `std::vector<float>` to enable element-wise operations: addition (`vec + scalar`, `scalar + vec`), subtraction (`vec - scalar`, `scalar - vec`), multiplication (`vec * scalar`, `scalar * vec`), and division (`vec / scalar`, `scalar / vec`).
- Fixed an issue with shared materials. If duplicate materials were merged, and the color/texture/etc. is changed for a subset of primitives, all primitives sharing that merged material would be affected.

## Photosynthesis
- Added `setCi()` method to manually override intercellular CO2 concentration for specified primitives, bypassing the normal iterative calculation that couples photosynthesis with stomatal conductance. This feature is primarily intended for testing and validation purposes.
- CRITICAL BUG: Fixed bug in `evaluateFarquharModel()` where incorrect variable name was used when calling `fzero()`. This could result in parameters reverting to the default values in certain cases.
- Added check for Farquhar `Topt` parameters to catch instances where users specify them in units of Kelvin instead of Celsius.

## Plant Architecture
- Substantially refactored XML reading/writing to avoid writing position and orientation vectors to XML. Instead, they are auto-computed based on bulk parameters.

## Radiation
- Added zoom parameter to the radiation camera parameters structure. By default zoom is 1x, so should be backward compatible.
- Added lens flare model to radiation camera.
- Radiation sources are now rendered in the radiation camera images if in view of the camera.

# [1.3.59] 2025-12-02

## Core
- Removed public object pointer getter methods (`getObjectPointer()`, `getTileObjectPointer()`, `getSphereObjectPointer()`, `getTubeObjectPointer()`, `getBoxObjectPointer()`, `getDiskObjectPointer()`, `getPolymeshObjectPointer()`, `getConeObjectPointer()`) to enforce encapsulation. Users should use the existing public getter/setter methods for object properties instead.
- Added `scaleConeObjectLength()` and `scaleConeObjectGirth()` methods to scale Cone object dimensions without requiring direct pointer access.
- Added `getGlobalDataVersion()` method for detecting when global data has been modified.

## Leaf Optics
- Added `optionalOutputPrimitiveData()` method to selectively control which biochemical properties are written as primitive data, improving performance when only specific properties are needed.

## Solar Position
- Added Prague Sky Model interface for computing physically-based sky radiance distributions: `enablePragueSkyModel()`, `updatePragueSkyModel()`, `isPragueSkyModelEnabled()`, `pragueSkyModelNeedsUpdate()`. The model accounts for Rayleigh and Mie scattering to produce spectral-angular sky radiance parameters stored in Context global data.

## Radiation
- Moved Prague Sky Model from radiation plugin to solar position plugin; radiation now reads pre-computed Prague spectral parameters from Context global data.
- Changed `setDiffuseSpectrum()` to apply globally to all bands (existing and future) rather than per-band.
- Adopted `WarningAggregator` for property validation warnings during radiative property updates.

## Collision Detection
- Adopted `WarningAggregator` for BVH construction and collision detection warnings.

## Energy Balance
- Adopted `WarningAggregator` for air energy balance warnings; removed debug print statements.

## Voxel Intersection
- Adopted `WarningAggregator` for primitive slicing warnings; replaced manual error throws with `helios_runtime_error()`.

# [1.3.58] 2025-11-28

## Core
- Added materials to avoid duplicating surface-level data. This Phase 1 implementation focused only on the primitive/object color or texture.
- Added `WarningAggregator` class, a thread-safe utility for aggregating repetitive warnings to prevent console flooding when processing large numbers of primitives. Used throughout core functions like `fzero()`, `incrementPrimitiveData()`, and `rotatePrimitive()` to collect and report warning summaries instead of per-iteration messages.

## Plant Architecture
- Users can now configure canopy-level plant parameters, such as trellis dimensions, number of tree scaffolds, etc.
- Added support for "all" keyword in `optionalOutputObjectData()` to enable all optional output data fields simultaneously (case-insensitive). Invalid data labels now throw `helios_runtime_error` instead of printing warnings.

## Radiation
- Added camera library with pre-configured real-world cameras including intrinsic parameters and manufacturer-measured spectral response curves. Library includes Canon EOS 20D, Nikon D700, Nikon D50, Apple iPhone 11, and Apple iPhone 12 Pro Max with full spectral response data for RGB channels.
- Added `addRadiationCameraFromLibrary()` method to create cameras directly from library entries, automatically loading all camera properties, spectral responses, and creating radiation bands if needed. Supports custom band name mapping.
- Enhanced camera metadata with lens properties (make, model, specification), exposure settings (mode, shutter speed), white balance mode, and agronomic properties (plant species, counts, heights, phenological stages, leaf area). Metadata now includes image_processing parameters when `applyCameraImageCorrections()` is applied.
- Added `updateCameraParameters()` and `getCameraParameters()` methods for runtime modification and retrieval of camera intrinsic parameters.
- Added automatic exposure and white balance application during rendering based on camera settings. New `applyCameraExposure()` and `applyCameraWhiteBalance()` methods are called automatically. Supports "auto", "manual", and ISO-based exposure modes (e.g., "ISO100") calibrated to match auto-exposure at reference settings.
- Enhanced metadata API with `enableCameraMetadata()` and `getCameraMetadata()` methods for better control over automatic JSON metadata export alongside camera images.
- Renamed `applyImageProcessingPipeline()` to `applyCameraImageCorrections()` for clarity. Old method is deprecated but still functional for backward compatibility.
- Fixed camera ray generation pixel coordinate calculations when using camera tiling. Now correctly computes global pixel coordinates using `camera_pixel_offset_x`, `camera_pixel_offset_y`, and `camera_resolution_full` variables in OptiX kernel.

## Stomatal Conductance
- Model parameters can now be set on a per-material basis

## Photosynthesis
- Model parameters can now be set on a per-material basis
- `twosided_flag` is now managed as part of materials

## Boundary-layer Conductance
- `twosided_flag` is now managed as part of materials

## Visualizer
- Fix to a visualizer test that was causing a segmentation fault when tests are run in non-headless mode

##	Solar Position
- Implemented SSolar-SOA model to predict full solar spectrum as a function of atmospheric conditions

# [1.3.57] 2025-11-18

## Radiation
- **NEW FEATURE:** Integrated Prague Sky Model for physically-based atmospheric sky radiance in camera rendering. When camera "miss" rays don't hit any geometry, sky radiance is now computed using the advanced atmospheric physics model from Wilkie et al. (ACM SIGGRAPH 2021, CGF 2022) based on Rayleigh and Mie scattering.
- Prague Sky Model data file (27 MB) and Apache 2.0 license added to `plugins/radiation/spectral_data/prague_sky_model/`

## Solar Position
- Clarified turbidity parameter documentation across all methods to explicitly state it represents Ångström's aerosol turbidity coefficient (β), which is aerosol optical depth (AOD) at 500 nm wavelength
- Updated documentation for `setAtmosphericConditions()`, `getAtmosphericConditions()`, `getSolarFlux()`, `getSolarFluxPAR()`, `getSolarFluxNIR()`, and `getDiffuseFraction()` to include typical turbidity values and clarify the difference from Linke turbidity.

## Leaf Optics
- Added built-in species library with pre-configured optical properties for common plant species to simplify model usage and eliminate the need to manually specify PROSPECT-D biochemical parameters
- Added `LeafOptics::getPropertiesFromLibrary()` method to populate `LeafOpticsProperties` structures with species-specific PROSPECT-D parameters. The method accepts case-insensitive species names (e.g., "corn", "CORN", "Corn" are equivalent) and gracefully falls back to default values with a warning if an unknown species is provided.
- Species library includes 11 species fitted to LOPEX93 spectral library samples using robust optimization: default (original Helios defaults), garden_lettuce, alfalfa, corn, sunflower, english_walnut, rice, soybean, wine_grape, tomato, common_bean (from GEMINI field experiments), and cowpea (from GEMINI field experiments)
- All species use PROSPECT-D mode with fitted parameters for numberlayers (N), chlorophyllcontent (Cab), carotenoidcontent (Car), anthocyancontent (Ant), brownpigments (Cbrown), watermass (Cw), and drymass (Cm)

## Plant Architecture
- Added `PlantArchitecture::determinePhenologyStage()` method to determine if a plant is in dormant, vegetative, reproductive, or senescent phenological stage based on the presence and state of floral buds and leaf senescence
- Added optional object data output fields for improved plant identification and analysis: `plant_name` (string), `plant_height` (float), `plant_type` (string: "herbaceous", "deciduous", or "evergreen"), and `phenology_stage` (string: "dormant", "vegetative", "reproductive", or "senescent")
- Plant type classification (herbaceous, deciduous, evergreen) is now tracked internally via `plant_type_map` and automatically set during plant model registration, enabling proper phenological stage determination and classification
- Fixed bug when generating plant from XML, caused by not re-generating prototype models

## Visualizer
- Fixed bug where navigation gizmo would not reappear after calling `Visualizer::displayImage()` followed by `Visualizer::buildContextGeometry()`. The gizmo's enabled state is now tracked and properly restored when building geometry.

# [1.3.56] 2025-11-12

- Made a change to `.clang-format` to not sort header includes, which was persistently causing issues in the project builder plug-in

## Core
- Fixed critical bug in `Texture::computeSolidFraction()` where triangle winding order (clockwise vs counter-clockwise) was not handled correctly. The half-space test for point-in-triangle determination assumed counter-clockwise winding, causing all pixels in clockwise-wound triangles to be rejected, resulting in zero solid fraction values. Now uses shoelace formula to detect winding order and flip half-space coefficients as needed.
- Fixed bug in `Context::copyPrimitive()` for textured triangles where solid fraction was incorrectly recalculated using geometric area instead of being directly copied from the source primitive. This caused zero solid fractions to perpetuate through primitive copying operations.
- Fixed bug in `Context::addTubeObject()` where very small or zero radii at tube ends created degenerate triangles with near-zero surface area, generating numerous warnings. Now clamps radii to a minimum threshold (1e-5) that is large enough to avoid degenerate triangles but small enough to appear as a point visually.
- Fixed bug in `validateOutputPath()` where directory paths without trailing slashes were not properly handled. Now ensures directory paths always end with a trailing slash for consistent path concatenation behavior. Added regression test for this fix.

## CanopyGenerator
- Fixed incorrect triangle winding order in VSP grapevine `leafPrototype()` function. The bottom half of leaves (y<0) had reversed vertex ordering, causing normals to point in the opposite direction from the top half. Both halves now use consistent counter-clockwise winding order following the right-hand rule.

## Plant Architecture
- Fixed bug where child shoot insertion angles were incorrect when using multiple petioles per internode. The angular offset calculation now properly accounts for the number of petioles per internode rather than the number of axillary buds. Added regression test for this fix.
- Added comprehensive support for exact geometry restoration from XML files:
  - Added `Phytomer::scalePetioleGeometry()` method to restore exact petiole dimensions that may differ from parameter-based values
  - Added `PlantArchitecture::comparePlantGeometry()` debugging method for validating XML read/write operations by comparing geometry between original and loaded plants
  - Inflorescence rotation parameters (pitch, yaw, roll, azimuth, peduncle_axis) are now stored in `FloralBud::inflorescence_rotation` and restored from XML
  - Individual flower/fruit base scales are now stored in `FloralBud::inflorescence_base_scales` and restored from XML
  - Peduncle radii are now stored alongside vertices in `Phytomer::peduncle_radii` for exact reconstruction
  - Refactored inflorescence geometry creation into `Phytomer::createInflorescenceGeometry()` helper method to enable deterministic reproduction during XML restoration
- Made `RandomParameter` distribution members (`distribution`, `distribution_parameters`) public to support XML serialization
- Optimized all parameter assignment operators to check if distribution is constant before resampling, avoiding unnecessary random number generation
- Fixed peduncle curvature calculation to bend toward or away from vertical axis using horizontal bending plane, preventing incorrect curvature behavior when peduncle orientation changes
- Fixed bug where peduncle vertices were not being updated when phytomer position was translated via `setPetioleBase()`

## Radiation
- Enhanced camera calibration to support multiple colorboards simultaneously in the same scene. `CameraCalibration::detectColorBoardType()` has been replaced with `CameraCalibration::detectColorBoardTypes()` which returns a vector of all detected colorboard types. The internal storage has been updated from a single vector to a map organized by colorboard type.
- `CameraCalibration::getColorBoardUUIDs()` has been renamed to `CameraCalibration::getAllColorBoardUUIDs()` and made const. It now returns UUIDs from all colorboards in the scene.
- `RadiationModel::autoCalibrateCameraImage()` now processes all colorboards in the scene for calibration, combining patches from multiple colorboards (e.g., DGK, Calibrite, SpyderCHECKR) to improve calibration accuracy when multiple colorboards are present.
- Adding a colorboard of the same type now replaces the previous colorboard of that type with a warning message, rather than clearing all colorboards.
- Added UTF-8 encoding compiler flag (`/utf-8`) for MSVC in CMakeLists.txt to properly handle Unicode characters in source files
- Fixed Unicode em-dash characters in `RayTracing.cuh` comment headers by replacing with ASCII dashes to avoid encoding issues
- Updated Calibrite ColorChecker Classic colorboard spectral data
- Updated leaf surface spectral library with expanded spectral measurements
- Added automatic JSON metadata export for camera images. When `RadiationModel::setCameraMetadata()` is called for a camera, a JSON metadata file is automatically written alongside the image when `RadiationModel::writeCameraImage()` is called. The metadata includes camera properties (resolution, focal length, aperture, sensor dimensions, model name), geographic location, acquisition date/time, and lighting conditions.
- Added `RadiationModel::populateCameraMetadata()` method to automatically populate camera metadata from camera parameters and simulation context (date, time, location, lighting sources). Optical focal length, sensor dimensions, aperture f-stop, camera tilt angle, and light source type are all calculated automatically.
- Added `CameraProperties::sensor_width_mm` parameter to specify physical sensor width in mm (default 35mm for full-frame sensors). This is used to calculate optical focal length when metadata is auto-populated.
- Added `CameraProperties::model` parameter to specify camera model name (e.g., "Nikon D700", "Canon EOS 5D") for documentation purposes in exported metadata.
- **BREAKING CHANGE:** `CameraProperties::FOV_aspect_ratio` is now deprecated and automatically calculated from `camera_resolution` to ensure square pixels (FOV_aspect_ratio = horizontal_resolution / vertical_resolution). Explicitly setting this parameter will trigger a warning and the value will be ignored.
- Renamed `RadiationCamera::applyCameraSpectralCorrection()` to `RadiationCamera::whiteBalanceSpectral()` to better reflect its purpose as a spectral-based white balance method. The method now requires spectral response data and will throw an error if not available, rather than silently returning.
- Removed `RadiationCamera::whiteBalanceAuto()` method. Image processing pipeline now uses `whiteBalanceSpectral()` for more consistent and physically-based white balance.

## Visualizer
- Fixed error causing line widths from `Visualizer::addLine` to be fixed at 1.0 regardless of the line width passed

# [1.3.55] 2025-10-18

## Core
- Added `Context::setObjectDataFromPrimitiveDataMean()` method to calculate the mean of primitive data values across all child primitives of an object and set it as object data. Supports float, double, vec2, vec3, and vec4 data types. Only primitives with the specified data label are included in the calculation.
- Improved XML formatting for vector global data types (vec2, vec3, vec4, int2, int3, int4) - now writes each value on a separate line with proper indentation for better readability instead of all values on one line

## Visualizer
- Fixed issue with navigation gizmo where it could be blocked by objects extending past the camera near plane by moving it closer to the near plane (z-position changed from 0.01 to -0.9999)

## Leaf Optics
- Added `LeafOptics::getPropertiesFromSpectrum()` methods to retrieve PROSPECT model parameters from primitives based on their assigned reflectivity spectra. Available as both single primitive and vector overloads. The method queries primitives for their "reflectivity_spectrum" data and assigns the corresponding PROSPECT parameters (chlorophyll, carotenoid, anthocyanin, water, etc.) as primitive data if the spectrum matches one generated by the LeafOptics instance.

## Plant Architecture
- Fixed a bug when `petioles_per_internode` is set to 0, which caused child shoot insertion angles to be incorrect. This caused major issues in the weed models "puncturevine" and "bindweed"
- Fixed a bug where internodes that start out extremely small were only being scaled in the radius but not length. This caused major issues in the weed model "cheeseweed"
- Improved `ShootParameters` documentation comments for `insertion_angle_tip` and `insertion_angle_decay_rate` for clarity

## Radiation
- Cleaned up camera_spectral_library.xml by removing duplicate copyright comments for Canon 20D, Nikon D700, Nikon D50, and SONY NEX-5N camera spectral data

# [1.3.54] 2025-10-16

## Radiation
- Added automatic spectral interpolation methods for dynamic radiative property assignment:
  - `RadiationModel::interpolateSpectrumFromPrimitiveData()` - Interpolates spectra based on primitive data values using nearest-neighbor selection
  - `RadiationModel::interpolateSpectrumFromObjectData()` - Interpolates spectra based on object data values for all primitives in objects
- Enhanced image segmentation mask with optional parameter to calculate and write mean values of specified primitive/object data labels as mask attributes

## Visualizer
- Fixed colorbar aspect ratio distortion that occurred when window aspect ratio changed - colorbar now maintains intended proportions across different window sizes
- Added `colorbar_intended_aspect_ratio` member variable to track design proportions
- Added `updateColorbar()` method to apply aspect ratio corrections during rendering
- Fixed cascading deprecation warnings in `addSkyDomeByCenter()` by implementing the deprecated overload directly with appropriate warning message
- Fixed issue with navigation gizmo where it could be blocked by objects extending past the camera near plane

## Collision Detection
- Enhanced GPU acceleration fallback handling to gracefully disable GPU mode when CUDA is unavailable at runtime instead of crashing
- Added runtime device count check before attempting GPU memory allocation
- GPU memory allocation failures now fall back to CPU-only mode with informative warnings instead of throwing fatal errors

## Project Builder
- Updated segmentation mask writing to reflect the new Radiation API changes above

# [1.3.53] 2025-10-10

# Visualizer
- The visualizer can now render images with a transparent background. This is enabled with `Visualizer::setBackgroundTransparent`
- `Visualizer::printWindow` can now write images in PNG format (necessary for transparent backgrounds)
- Added navigation gizmo to visualizer window to make it easier to orient the view. This can be disabled with `Visualizer::hideNavigationGizmo()`.
- The line width argument to `Visualizer::addLine()` now works properly on all platforms.
- Fixed a bug where rectangle vertices were not returning the correct values when queried due to improper application of transformations.
- By default, the visualizer now uses a gradient background texture image. The user can also manually set their own using `Visualizer::setBackgroundImage()`.
- Added `Visualizer::setBackgroundSkyTexture()` to add a skybox background that automatically scales with the scene size.
- Deprecated `Visualizer::addSkyDomeByCenter()` in favor of `Visualizer::setBackgroundSkyTexture()`.
- Implemented Heckbert's "Nice Numbers" algorithm that generates clean, evenly-spaced tick values for the colorbar.

## Plant Architecture
- Implemented more efficient setting of optional object data `age`, which yields a huge speedup when setting age for many thousands of compound objects.

# [1.3.52] 2025-10-02

## Plant Architecture
- Fixed a bug in the maize phytomer creation function where the scale could be left uninitialized, leading to undefined behavior.
- Removed a duplicate code block in the tomato phytomer creation function.
- Added new apple fruiting wall plant model (`apple_fruitingwall`)
- Fixed fruit set probability calculation when skipping flower stages - now applies compound probability (flower bud break × fruit set) when jumping directly from BUD_ACTIVE to BUD_FRUITING
- Fixed child shoot insertion angle calculation to properly account for parent petiole position using angular offset
- Updated pistachio tree parameters for improved canopy structure

## Project Builder
- Fixed vector bounds checking for write flags (`write_depth`, `write_norm_depth`, `write_segmentation_mask`)
- Fixed initialization of write flag vectors in `xmlGetValues()` - vectors are now properly sized when no XML values are present
- Fixed initialization of write flag vectors when adding new rigs via `addRig()`
- Updated bounding box writing calls to include `classes.txt` filename parameter matching new Radiation API
- Merged in many project builder bug fixes and updates

# [1.3.51] 2025-09-25

- Added 'validation' page in documentation

## Plant Architecture
- Added collision detection documentation
- Many assets were not properly using file resolution system

## Radiation
- Updates to camera calibration and radiation model implementations
- Many assets were not properly using file resolution system

## Visualizer
- Font and shader assets were not properly using file resolution system
- Further improvements to fix `Visualizer::printWindow()` producing black images in some edge cases

# [1.3.50] 2025-09-22

- Updated PugiXML library from version 1.7 to 1.15 with compact mode and XPath disabled for improved performance

## Context
- Fixed a bug in `Context::loadOBJ()` where materials that have a texture mask (`map_d`) and a diffuse color `Kd` were not being loaded correctly. The texture was being applied but it was using the default color.
- Fixed a bug where copied primitives with texture color overridden were not copying the constant RGB color.
- Enhanced OBJ/MTL loading system with improved default color handling in `loadMTL()` function
- Added `isDirectoryPath()` utility function to distinguish between directory and file paths using multiple heuristics

## Plant Architecture
- Fixed a bug that could cause plant parameter contamination between different plant types in the scene.
- Added Bougainvillea flower 3D model assets (OBJ/MTL files and Blender source)
- Updated strawberry and tomato fruit models with improved geometry
- Enhanced documentation with collision detection schematics and perception cone diagrams

## Visualizer
- Fixes to headless rendering mode, including ability to save images without opening a window
- Significant changes to front/back buffer detection hopefully to fix issues with `Visualizer::printWindow()` producing black images. Automated tests added for this in headless and windowed mode.
- Improved shader management and geometry handling
- Enhanced documentation with updated API references

## Radiation
- Updates to RadiationCamera file path discovery to check whether the file is a directory or file, and handle accordingly

# [1.3.49] 2025-09-11

- Ran `.clang-format` on all source files to ensure consistent code formatting.

## Context
- Fixes for zlib and pnglib building on old linux systems

## Radiation 
- Fixed assignment of image IDs in JSON image segmentation mask output files

## Project Builder
- Fixed some issues with include file order
- Loading of XML files now properly uses Helios' file path resolution system
- Copied `dirt.jpg` asset from the visualizer to the project builder so that the default XML works when not building with the visualizer

# [1.3.48] 2025-09-07

- Split tutorials into separate files for better organization

## Context
- Added OpenMP parallelization to `Context::loadOBJ()` for faster processing of large models
- Added comprehensive bounds checking for face and texture indices with detailed error messages
- Better handling of missing texture files and UV coordinate validation
- Corrected vertex scaling to apply individual scale factors per axis instead of uniform scaling
- Skip triangles with area below threshold to avoid rendering issues
- Enhanced `Context::writeOBJ()` with optional `silent` parameter to suppress output messages
- Improved path resolution hierarchy: checks current working directory first, then HELIOS_BUILD environment variable path
- Enhanced `resolveFilePath()` function with better error messages showing all checked paths

## Plant Architecture
- Many updates to the collision detection integration
- Moved attraction points code from collision detection plug-in to plant architecture plug-in, as it doesn't use any of the collision detection functionality like BVH's

## Collision Detection
- Code cleanup and optimization with removal of deprecated functionality
- Streamlined API and improved documentation organization
- Enhanced test suite maintenance and cleanup

## Visualizer
- Minor fixes and improvements to core rendering functionality
- The issue with `Visualizer::printWindow()` outputting black images has seemed to persist. A more robust fix has been implemented that should hopefully resolve this issue once and for all.

## Weber-Penn Tree
- Updated error handling to use modern `helios_runtime_error`.
- Added `WeberPennTree::disableMessages` and `WeberPennTree::enableMessages()`

# [1.3.47] 2025-09-02

- Enhanced `dependencies.sh` script with comprehensive OpenMP support
- Added GitHub Actions workflow for auto-generating and deploying documentation to GitHub Pages with automatic version synchronization
- Added comprehensive OpenMP documentation and build instructions to User Guide
- Added Tutorial 12: Radiation camera and annotation example

## Core
- Added `ProgressBar` class for console progress indication with customizable width and messaging
- Enhanced global utilities with progress tracking capabilities for long-running operations

## Context
- Fixed object data value caching for bulk data operations (`Context::setObjectData` for multiple objects)
- Enhanced object data caching to properly handle vector-based data operations with comprehensive cache management
- Enhanced MTL file loading with improved path resolution for both absolute and relative paths
- Fixed file resolution logic to properly handle relative paths in MTL files relative to OBJ file directories

## CollisionDetection
- Major performance optimizations for gap and solid object detection in plant architecture model:
  - Implemented rasterization-based collision detection with angular binning for optimal path finding
  - Added fast cone-AABB intersection filtering using aggressive early rejection tests
  - Introduced spatial hash grids and OpenMP parallelization for improved scaling
  - Enhanced BVH management with tree-based isolation for spatially separated objects
- Added tests to verify the accuracy of `CollisionDetection::findOptimalConePath()`

## Radiation
- Enhanced camera image writing functions to return output filename for better integration
- Modernized image annotation API with improved vector-based interfaces:
  - Updated `writeImageBoundingBoxes()` and `writeImageBoundingBoxes_ObjectData()` to support multiple data labels and class IDs
  - Enhanced `writeImageSegmentationMasks()` and `writeImageSegmentationMasks_ObjectData()` with vector-based parameters
  - Deprecated single-value versions of annotation functions in favor of more flexible vector-based approaches
- Added automatic image calibration pipeline (`RadiationModel::autoCalibrateCameraImage()`).

## Plant Architecture
- Updated integration with enhanced collision detection optimizations for improved geometric operations

## Visualizer
- Some OpenGL buffers were not being properly deleted when the Visualizer was destroyed, which could lead to memory leaks. This has been fixed.
- Fixed an issue where the visualizer could hang if `Visualizer::plotUpdate()` is called after `Visualizer::plotInteractive()`.

# [1.3.46] 2025-08-25

* Enhanced GitHub Actions workflows with new Windows GPU self-tests and improved CI configuration
* Upgraded documentation build system with improved cross-referencing and layout enhancements

## Context
- Implemented filesystem-based asset path resolution with fallback mechanisms for different installation types
- Added extensive new utility functions in `global.h` for asset management and path validation
- Added comprehensive test coverage for new asset resolution functionality in `Test_functions.h`

## Visualizer
- Fixed some potential segfaults that could occur when calling `Visualizer::plotInteractive()` or `Visualizer::plotUpdate()` in headless mode.

# [1.3.45] 2025-08-21

* Fixed errors in the `radiation_StanfordBunny` and `energybalance_StanfordBunny` samples that were using the deprecated `Context::setPrimitiveData()` signature with explicit type and size parameters.
* Added automatic version change detection and CUDA object file cleanup improvements to the CMake build system
* Enhanced benchmark collection and reporting in `utilities/run_benchmarks.sh`
* Enhanced OpenMP configuration for macOS with automatic Apple Clang + libomp setup via Homebrew detection
* Added OpenMP installation step to GitHub Actions macOS workflow for improved CI compatibility

## CollisionDetection
- Added comprehensive ray-tracing implementation with new `CollisionDetection_RayTracing.cpp` module
- Implemented advanced ray-tracing data structures including `RayQuery`, `HitResult`, `RayTracingStats`, `RayPacket`, and `RayStream` for efficient batch ray processing
- Added GPU-accelerated ray casting with warp-efficient CUDA kernels for optimal performance
- Introduced Structure-of-Arrays (SoA) BVH layout (`BVHNodesSoA`) for improved memory access patterns and cache efficiency
- Added SIMD-optimized ray-AABB intersection tests using AVX2/SSE instructions
- Implemented streaming ray tracer interface for optimal GPU utilization with memory usage statistics
- Enhanced spatial query capabilities including cone intersection queries, voxel ray path length calculations, and proximity-based collision detection
- Added advanced geometry operations for gap detection, optimal path finding, and attraction point detection within perception cones
- Implemented thread-safe primitive caching system for safe multi-threaded ray casting operations
- Added comprehensive GPU memory management with allocation and transfer optimizations
- Enhanced CMakeLists.txt with improved CUDA support and compilation handling
- Extended `HitResult` structure with `path_length` field for unobstructed voxel path length calculations in LiDAR processing
- Added `calculateVoxelPathLengths()` method for efficient ray path length calculations through individual voxels with OpenMP parallelization
- Enhanced `performGridRayIntersection()` to return detailed `HitResult` objects for each hit instead of simple hit counts
- Added ray classification methods `getRayClassificationCounts()` for Beer's law calculations with hit_before/hit_after statistics

## Visualizer
- Fixed an error with `Visualizer::setColorbarRange()` where it was setting the color of values clipped below the lower bound incorrectly by implementing proper bounds checking for normalized color positions.

## Radiation
- Fixed `RadiationModel::updateGeometry()` to properly handle cases when called with an empty Context by adding a check for zero primitives and returning early with a warning message.

## Plant Architecture
- Updated integration with enhanced collision detection capabilities for improved geometric operations

# [1.3.44] 2025-08-10

* Added `BUILD_TESTS` CMake option to conditionally build test executables instead of building them by default
* Test file renamed to `run_tests.sh`, and now runs tests without needing any of the sample projects (`samples/`)
* Deleted most of the `samples/[*]_selftest` directories, as they are no longer needed for testing. `context_selftest`, `energybalance_selftest`, and `radiation_selftest` were left because they are referenced in YouTube tutorials
* Added compiler warning suppression for third-party libraries (zlib, libpng, libjpeg) to reduce build noise
* Helios now builds with OpenMP parallelization enabled by default if available

## Context
- Added automatic filtering of zero-area primitives in addSphere(), addTube(), addDisk(), addCone(), and other geometric construction methods
- Improved tube generation robustness by handling degenerate cross products when axis vectors are parallel or near-vertical
- Added minimum size validation (1e-6) for patch primitives to prevent numerical precision issues
- Added debug warnings for malformed triangles with near-zero area
- Deprecated `Context::getPrimitiveDataType(uint, const char*)` and `Context::getObjectDataType(uint, const char*)` in favor of `Context::getPrimitiveDataType(const char*)` and `Context::getObjectDataType(const char*)`
- Added new `fzero()` function overload that returns convergence status
- Implemented linspace utility functions in `global.h`/`global.cpp` for float, vec2, vec3, and vec4 types

## Plant Architecture
- Fixed leaf prototype scale validation to ensure minimum positive values
- Updated petiole handling to preserve intended leaf generation

## Radiation
- Enhanced camera image processing pipeline with spectral correction and improved white balance workflow
- Added Gray Edge white balance algorithm implementation for color constancy
- Fixed gamma compression application in image processing pipeline
- Improved gain adjustment and histogram equalization for better image quality
- Substantially refactored `RadiationModel::updateGeometry()` and `RadiationModel::updateRadiativeProperties()` methods for improved efficiency:
  - Replaced O(n) std::find operations with O(1) unordered_set lookups in geometry updates
  - Added spectral integration caching to avoid redundant computations
  - Implemented OpenMP parallelization for radiative property calculations
  - Optimized map access patterns and reduced memory allocations

## Photosynthesis
- Improved temporal continuity in Farquhar model by initializing Ci with previous timestep values
- Enhanced convergence behavior with better initial guesses for intercellular CO2 concentration

## Stomatal Conductance
- Enhanced Ball-Woodrow-Berry model convergence with improved initial surface vapor pressure estimates
- Increased numerical solver tolerance and iteration limits for better stability in vapor pressure calculations

## Project Builder
- Removed `linspace` function from `ProjectBuilder.cpp` since it is now available in the Helios core
- `CMakeLists.txt` was missing the conditional include guards for the canopy generator plug-in, which would cause a linker error if the plug-in was not built

# [1.3.43] 2025-08-04

- Added `doctest_utils.h` to help with parsing test command-line arguments.
- Converted all tests to be able to accept command line arguments, e.g., to only run specific tests.

## Context
- Added cached data type lookup methods and automatic type consistency enforcement with casting support for primitive and object data labels.
- Implemented generic value-level caching system with unified template methods `getUniquePrimitiveDataValues()` and `getUniqueObjectDataValues()` for string, int, and uint data types.
- Optimized `getAllUUIDs()` performance with caching to avoid repeated expensive iteration over primitives.

## Plant Architecture
- Fixed invalid petioles_per_internode handling to preserve leaf generation instead of setting leaves_per_petiole to 0
- Enhanced leaf prototype scale validation to prevent zero-area primitives by setting minimum positive values (1e-6) with warning messages for negative scales

## Radiation
- Updated CameraProperties documentation to clarify that FOV_aspect_ratio represents the ratio of horizontal to vertical field of view (HFOV/VFOV)
- Removed restrictive 3-channel requirement for camera image processing pipeline to support cameras with arbitrary channel counts
- Fixed camera ray generation calculations to use proper VFOV scaling based on aspect ratio (1/FOV_aspect_ratio)
- Enhanced histogram equalization bounds checking to prevent array overflow errors
- Improved geometry update logic to only include existing primitives that weren't filtered out for zero area
- Fixed camera ray tracing to properly handle cases where scattering is disabled or all radiation sources have zero flux
- Improved warning message formatting by replacing std::flush with std::endl for proper line termination
- Added conditional checks to ensure camera ray tracing only runs when scattering is enabled with active radiation sources

## Plant Architecture
- Fixed bugs in `PlantArchitecture::pruneBranch()` that could cause a segmentation fault.
- Added many methods for querying branch IDs.

# [1.3.42] 2025-07-30

- Split tutorials into separate files for better organization.
- `detect_GPU_compute.cmake` script updated to fix some issues on Windows systems.

🚨+ NEW PLUG-IN + 🚨
- Added a new `collisiondetection` plug-in for efficiently calculating primitive and object collisions.

# Context
- `Context::generateColormap()` is now public. An error with the "cool" colormap was also fixed.

# LiDAR 
- Added tutorials for several LiDAR application examples.
- `LiDARcloud::addGridWireframeToVisualizer()` now has an optional argument to specify the line width.
- All of the file exporting methods now try to create the output directory if it does not exist.
- Updated error throwing to use `helios_runtime_error()`.
- Added `LiDARcloud::loadTreeQSM()` and `LiDARcloud::loadTreeQSMColormap()` methods to load a TreeQSM output file and build it in the Context using tube objects.
- Made `LiDARcloud::loadASCIIFile()` public, and modified it to take a file name rather than a parameters structure.
- Added overloaded `LiDARcloud::addHitsToVisualizer()` that allows specification of the point color.

# Visualizer
- Added option to `Visualizer::addLine()` to be able to specify the line width.
- Added option to `Visualizer::addPoint()` to be able to specify the point size.
- Refactored how points are visualized to add automatic culling that speeds up rendering of large point clouds.
- Broke `Visualizer.cpp` into four different files, as it was getting huge.
- Fixed an issue introduced in v1.3.40 causing images to be written up-side down when using the `Visualizer::printWindow()` method.
- Fixed an issue that could cause `Visualizer::printWindow()` to write black images on Linux.

# Plant Architecture
- Added `PlantArchitecture::writeQSMCylinderFile()` method to export the plant geometry as a TreeQSM cylinder file.
- Added collision detection capabilities within the plant architecture plug-in. This is in the intial testing phase for now, and will be further developed in future versions.

# Radiation
- Added `RadiationModel::writeImageSegmentationMasks()` and `RadiationModel::writeImageSegmentationMasks_ObjectData()` to directly write COCO JSON segmentation masks for objects in the scene.
- Moved camera-related code to separate file `RadiationCamera.cpp` to improve organization.
- Many modifications to `CMakeLists.txt` file to fix an issue on Windows systems introduced in v1.3.40.
- Fixed an error checking issue with camera processing pipeline functions to allow cameras with more than 3 channels.

# Aerial LiDAR, LiDAR, Energy Balance, and Voxel Intersection
- Some modifications to `CMakeLists.txt` to allow building with the project builder on Windows systems.

# [1.3.41] 2025-07-22

🚨+ NEW PLUG-IN + 🚨
- Added a new `parameteroptimization` plug-in. Credit to Kyle Rizzo for developing this plug-in.

- Applied `.clang-format` to all source files. As such, there are a lot of small changes to many files in this commit.
- Converted the following plug-ins to use the doctest framework: `energybalance`, `photosynthesis`, `radiation`, `stomatalconductance`, `canopygenerator`, `leafoptics`, `lidar`, `planthydraulics`, `plantarchitecture`, `projectbuilder`, `voxelintersection`, `weberpenntree`, and `boundarylayerconductance`.

# Context
- Added `Context::listAllPrimitiveDataLabels()` and `Context::listAllObjectDataLabels()` methods to efficiently get a list of all primitive or object data labels that exist.
- Added `Context::showPrimitive()` and `Context::showObject()` methods to show a previously hidden primitive or object.
- Fixed an error in `Tube::scaleTubeGirth(float S)` where the stored radius value was not being updated (although the actual primitive geometry was).
- Split doctest tests into separate files for better organization.
- An error was corrected in `Context::cleanDeletedUUIDs(std::vector<std::vector<uint>> &UUIDs)` and `Context::cleanDeletedUUIDs(std::vector<std::vector<std::vector<uint>>> &UUIDs)`, which were checking for object IDs instead of primitive UUIDs.

# Boundary-Layer Conductance
- Modified inclined plate model code to fall back to purely free convection when wind speed is zero, rather than giving NaN.

# Plant Architecture
- Re-factored the plug-in to streamline creation of new plant models in the library (see documentation).

# Visualizer 
- Functions for reading/writing of PNG and JPEG files have been removed from the Visualizer. Functions from the Context are now used instead, which reduces redundant code.

# [1.3.40] 2025-07-17

- Improvements to `utilities/run_benchmarks.sh` script with corresponding changes in `utilities/plot_benchmarks.py`.
- Added benchmarks to documentation.
- Added benchmark cases `energy_balance_dragon` and `plant_architecture_bean`.
- Updated required CMake version to 3.15 for plug-ins, and made many updates to plug-in CMakeLists.txt files to use more modern CMake features.
- Started transitioning tests to using the "doctest" framework. This will be a gradual process, and the old self-test framework will still be supported for now.

## Context
- Reverted a previous change in `Context::setPrimitiveData()` and `Context::setObjectData()` to not use range-based for loops when it is an openmp paralell loop.
- There was an issue in `Context::setObjectData()` and `Context::getObjectData()` where the openmp preprocessor directive needed to be placed after the static assert.
- Moved third-party library pugixml into the `core/lib` directory for better organization.
- Improved robustness of geometric intersection functions (`lineIntersection`, `pointInPolygon`, `fzero`).
- Added new geometric utility function `pointOnSegment`.
- Converted the self-tests to use the doctest framework.

## Visualizer
- Updated visualizer code to only transfer buffer data to the GPU that has changed, rather than re-building all geometry every time any geometry changes.
- Changed the GLFW code to continuously update the window even when there are no new input events. This prevents the usual lag that can occur if the user doesn't move the mouse in the window.
- Converted the self-tests to use the doctest framework.

## Radiation
- Removed MacOS OptiX files from the repository.

## Solar Position
- Minor updates based on edge cases found in the self-tests.
- Converted the self-tests to use the doctest framework.

# [1.3.39] 2025-07-09

- More minor documentation fixes.

## Context
- Implemented some improvements for file path handling on Windows systems to improve robustness.
- Added *= and /= operators for `helios::vec2`, `helios::vec3` and `helios::vec4` vector types.

## Visualizer
- Fixed 'haloing' around text.
- Efficiency of changing the visualization type was improved (e.g., via `Visualizer::colorContextPrimitivesByData()` or `Visualizer::colorContextObjectsByData()`), whereby only the color data is changed rather than rebuilding the entire geometry.
- Added `Visualizer::deleteGeometry()` method to delete a geometric element based on its ID.
- The visualizer window can now be freely resized with arbitrary aspect ratio, including making the visualizer window full screen.

## Project Builder
- Console now auto-scrolls to the bottom when new text is added.
- Disabled keyboard controls so that rotating the view via keyboard does not conflict.

## Plant Architecture
- There was an unhandled error when the combination of `leaves_per_petiole` and `leaflet_offset` are too large such that there is no more space along the petiole to place leaflets. There was a similar issue with flowers for the parameters `flowers_per_peduncle` and `flower_offset`, potentially resulting in too many flowers per peduncle.
- Fixed a minor issue where the max leaf age was not properly enforced when the plant hits its maximum age and stops growing.

## Radiation
- Changed how the camera image post-processing pipeline works. It now applies global histogram equalization, followed by an optional saturation, brightness, and contrast adjustment.

## Leaf Optics
- Added documentation page.

## Stomatal Conductance
- Added optional output primitive data to write stomatal conductance model parameters to primitive data.
- 
# [1.3.38] 2025-07-05

- Added `.gitattributes` file and modified build options for Windows to deal with potential file encoding issues on Windows.
- Edit to `utilities/run_samples.sh` to hopefully fix issues with log file outputting within GitHub Actions workflows.
- Moved `AGENTD.md` back to the base directory because it was not being applied globally when in `doc`.

## Context
- Added a check to `Context::addPolymeshObject()` to ensure that the UUIDs don't already belong to another object.
- Refactored `Primitive::setPrimitiveData()`, `Primitive::getPrimitiveData()`, `Context::setPrimitiveData()`, and `Context::getPrimitiveData()` to use templates to avoid a lot of redundant code.
- Refactored `Context::setGlobalData()` and `Context::getGlobalData()` to use templates to avoid a lot of redundant code.
- Re-wrote how templates are handled for `helios::resize_vector()`, `helios::flatten()` and `helios::powi()` to be more robust and explicitly correct.
- Removed overloaded version of `Context::setPrimitiveData( uint UUID, const char* label, HeliosDataType type, uint size, void* data )`, as it is not needed. The vector-based version of `Context::setPrimitiveData()` should be used instead.
- Re-wrote libjpeg error handling to me more robust.

## Project Builder
- Some updates to object geometry updating.

## Plant Architecture
- Added check for very small petiole length or radius so that it can be set by the user to be exactly 0.
- Fixed asset copy commands in `CMakeLists.txt` that could cause an error on some Windows systems.

## Visualizer
- Re-wrote libjpeg error handling to me more robust.
- Fixed texture and shader copy commands in `CMakeLists.txt` that could cause an error on some Windows systems.
- Fixed an error in `Visualizer::displayImage()` where the arguments to `read_JPEG_file()` and `read_png_file()` were swapped.
- Fixed issues with `Visualizer::clearColor()` where the visualizer was not properly reverting to RGB coloring.
- Fixed where the colorbar range was not being automatically updated when switching between different primitive/object data visualizations.
- Fixed an error where tiled textures were showing ghost lines at the seams between adjacent tiles.
- Fixed 'haloing' around texture-masked primitives.
- Implemented a (temporary) fix to make sure that colors are updated if the user successively calls `Visualizer::colorContextPrimitivesByData()`, `Visualizer::colorContextObjectsByData()`, or `Visualizer::clearColor()`. A more efficient long-term fix is still needed.

## Plant Hydraulics
- `plantID` can now be set as primitive or object data.
- Added an example to the documentation of manually grouping leaves into a plant ID
- Added self-test to check `plantID` assignment.

## Radiation, Energy Balance, LiDAR, Aerial LiDAR
- CMake now uses consistent c++ standard for CUDA code based on the standard used for regular c++ code. It also now explicitly sets the c++ standard for Windows CUDA code.

# [1.3.37] 2025-06-27

* Updated `utilities/run_samples.sh` to have an option to redirect command outputs to a user-specified log file.
* Updated all testing workflows to print the output log if the run fails.
* Many documentation updates and fixes.
* Renamed this file to `CHANGELOG.md` and added markdown formatting.

🚨+ NEW PLUG-IN + 🚨
- Added a new plant hydraulics plug-in. Credit to Kyle Rizzo for developing this plug-in.

## Context
- Added overloaded + and - operators for `helios::RGBcolor` and `helios::RGBAcolor` vector types.

## Plant Architecture
- Fixed a bug in `PlantArchitecture::interpolateTube()`. 
- Added 10 self-tests.

## Radiation
- Refined `RadiationModel::applyImageProcessingPipeline()`. It now performs a standard set of processing steps, and has an option to apply HDR toning.

# [1.3.36] 2025-06-25

* Many minor fixes to documentation and docstrings.
* Moved `AGENTS.md` to `doc/AGENTS.md`

## Context
- When reading OBJ files with both `map_Kd` and `map_d` specified, ensured `map_Kd` is preserved when map_d specifies a different file and only use `map_d` when no diffuse texture is provided.
- Added overloaded `Context::addTile()` and `Context::addTileObject()` that allow periodic tiling of the texture image.
- Fixed `Context::readPNGAlpha()` to properly handle the case when the PNG file has no alpha channel.
- Changed `Context::cleanDeletedUUIDs()` back to looping backward rather than using an iterator.

## Plant Architecture
- Fixed an error with the leaf pitch and roll angles when calling `Phytomer::rotateLeaf()` with a non-compound leaf.
- Some minor tweaks to model parameters for cowpea, bean, and tomato plants.

## Visualizer
- Changed default lighting parameters in shader, which should give a bit more ambient lighting and make plant visualizations look a little better.
- Fixed `read_png_file()` to properly hand the case when the PNG file has no alpha channel.
- Fixed an issue with the sky dome where the sky texture mapping was not correct.
- Changed clipping planes for camera and shadow rendering to be more robust, which should fix some issues with shadows not being rendered correctly.
- Changed Helios watermark to version with white border, which should be more visible on dark backgrounds.
- Fixed a bug where if you update the visualizer window with RGB coloring, then call `colorContextPrimitivesByData()`/`colorContextObjectsByData()`, then re-render, it would break the coloring.
- Fixed an issue where the back side of primitives was being rendered way too dark.

## Radiation
- Minor fix in `RadiationModel::normalizePixels()` to avoid a compiler error in some pixels (wrap `(std::numeric_limits<float>::max)()` in parentheses).

## Energy Balance
- Made header variables cp_air_mol and lambda_mol constexpr instead of const, hopefully to fix some issues where they would not get properly defined in `EnergyBalance.cu`.

## Project Builder
- Several updates to the project builder, including fixing the ground updating, changing some default values, adding option to set the light direction based on spherical coordinates, and some other features. Credit to Sean Banks for these updates.

# [1.3.35] 2025-06-20

* If the user changes their Helios version, CMake will now automatically rebuild the entire project. This avoids some issues where updating the code version causes unexpected CMake errors because the user is using an old build and forgot to reconfigure.
* Many minor fixes to documentation and docstrings.
* Added github workflow for testing on self-hosted GPU runner.
* Project `CMakeLists.txt` files should now reference `core/CMake_project.cmake` instead of `core/CMake_project.txt`. The old file is still present for backward compatability.
* Tutorials 3, 4, and 9 added in `Tutorials.dox`

## Context
- Added `Context::getTubeObjectNodeCount()` to return the number of nodes in a tube object.
- Added clamping of (u,v) coordinates to [0,1] range in Patch and Triangle constructors.
- Added out of memory handler so that the program will exit gracefully if it runs out of memory.

## Plant Architecture
- In self-tests, enabled the ground collision detection option so that it will be tested.
- Multiple petioles on the same internode can now be scaled independently.
- Fixed an error that was causing leafand roll and yaw rotations to not be applied for non-compound leaves.
- Fixed an out of bounds error in `PlantArchitecture::readPlantStructureXML()` when the internode has no leaf.
- Shoot pruning was not correct when the internode tube has multiple segments.
- Ground collision detection now prunes the shoot if all downstream phytomers had their leaves removed from ground collision detection.

## Radiation
- Added Datacolor SpyderCHECKR 24 color calibration board, and associated `CameraCalibration::addSpyderCHECKRColorboard()` method.

## Energy Balance
- The energy balance self-tests were failing because of tiny differences introduced in the previous version 1.3.33.

## Visualizer
- The visualizer was running very slow when there were a lot of deleted primitives in the Context.
- Increased the threshold for buffer defragmentation from 10,000 to 250,000 so that it won't happen so often.
- Shadows were not working properly on some Linux systems. This was fixed.
- There have been persisting issues where exported images were black on Linux systems. This has hopefully been fixed.

## Project Builder
- Added a project builder self-test to test the project builder plug-in.
- Many stability and performance improvements to the project builder plug-in. Credit to Sean Banks for these updates.
- Fixed SIGBUS error that happened when closing the project builder window.

# [1.3.34] 2025-06-15

- Added `.clang-format` file for consistent code formatting across IDEs and agents.
- Added `AGENTS.md` to give some basic instructions for AI agents.

## Context
 - Reworked `Context::cleanDeletedUUIDs()` and `Context::cleanDeletedObjectIDs()` to erase invalid IDs using iterators, preventing unsigned underflow issues when vectors are empty.
 - Fixed a loop in `Context::loadMTL()` that could cause unsigned underflow.
 - `Context::writeOBJ()` can now maintain object groups based on the value of the primitive data "object_label".
 - `Context::writeOBJ()` was defining normals (if enabled), but they were not being assigned to faces. This has been fixed.
 - Improved stability of `Tube::appendTubeSegment()`, `Context::addConeObject()`, `Context::addTubeObject()`, and `helios::rotatePointAboutLine()` to prevent dividing by nearly zero when the vector length is very small.
 - Added `helios::powi()` function to calculate integer powers of a number, which is more efficient than using `std::pow()` for integer exponents and avoids having to do "a = b*b*b*b", for example.
 - Added methods `Context::scaleObjectAboutOrigin()` and `Context::rotateObjectAboutOrigin()` to scale and rotate an object about its origin, which can be set with `Context::setObjectOrigin()`.

 ## Radiation
 - Added many new camera response spectra to the spectral library (`spectral_data/camera_spectral_library.xml`).
 - The spectral labels were not correct for the default DGK colorboard (`CameraCalibration::addDefaultColorboard()`).
 - Added the ability to create the Calibrite ColorChecker Classic in the scene. Accordingly added explicit functions `CameraCalibration::addDGKColorboard()` and CameraCalibration::addCalibriteColorboard() to add the two available color boards.
 - Added `RadiationModel::applyImageProcessingPipeline()` to apply a digital camera-like processing pipeline to an image.

 ## Plant Architecture
 - Added capability to scale petioles of the same internode independently.

# [1.3.33] 2025-06-08

## Context
- Added `Context::getDirtyUUIDs()` and `Context::getDeletedUUIDs()`.
- dirty_flag was not being properly set to true in `Primitive::setTransformationMatrix`.
- `validateOutputPath()` function should have been marked [[nodiscard]].
- Fixed out of bounds error in `helios::vecmult()`.
- Patch for `helios::deblank()` to avoid possible buffer overflow issues.
- Patch for `helios::separate_string_by_delimiter()` so it always returns the final token and works when no delimiter is found.
- Added a robust file-extension check in `helios::readPNGAlpha()` to handle filenames without dots safely.

## Visualizer
- Changed `GeometryHandler::allocateBufferSize()` to be general for any primitive type rather than being specific for rectangles and triangles in a single call.
- Added `GeometryHandler::doesGeometryExist()`, `GeometryHandler::getAllGeometryIDs()`, `GeometryHandler::getPrimitiveCount()`, and `GeometryHandler::getDeleteCount()`.
- The visualizer now only updates Context geometry that has changed since `Context::markGeometryClean()` was last called.
- Some errors were fixed in the defragmentation routine.
- `Visualizer::printWindow()` was not properly validating the output file. It now auto-appends `.jpeg` if no file extension is given, and properly validates the output file path.

## Radiation
- Inside `RadiationModel::updateGeometry()`, removal of primitives deleted from Context changed from using `std::erase()` to swap-and-pop to improve performance.

## Energy Balance
- Output primitive data 'storage_flux' moved to optional output primtitive data.
- Net radiation flux added as optional output primitive data.
- Added a simple air temperature and humidity transport model that calculates the evolution of a spatially uniform air temperature and humidity based on an energy balance.

## Radiation Model
- Added specular reflectance scaling factor option, which is enabled by setting the primitive data value "specular_scale".

## Plant Architecture
- Updates to carbohydrate model to prevent shoot concentrations from going negative at the beginning of the simulation. Credit to Ethan Frehner for this update.

## Project Builder
- Several updates including changing how canopies are handled, and improving the rig tab. Credit to Sean Banks for this update.

# [1.3.32] 2025-05-30

## Context
- Minor refactoring to improve code clarity.
- Added pre-defined RGBA colors, which mirror the existing RGB definitions.
- Added `Context::getPatchCount()` and `Context::getTriangleCount()` methods.
- `Context::getPrimitiveCount()` method now has optional argument to control whether to include hidden primitives in the count.
- Added overloaded `Context::hidePrimitive()` and `Context::hideObject()` that takes a single UUID or object ID.
- Implemented caching of primitive solid fraction calculations, which should dramatically speed up build times when there are a lot of Tiles/Triangles with transparency masking.
- Added `uint2`, `uint3`, and `uint4` vector types.
- Added macro `scast` to avoid having to type out `static_cast`.
- Added many additional debug checks for object and primitive methods to catch index out-of-bounds errors.
- Added object type enumeration `OBJECT_TYPE_NONE` to handle the case when the object type is queried but the object ID = 0 (no object assigned).
- Changed how 'dirty' flags are handled in the `Context`. Dirty flags are handled on a per-primitive basis. If a primitive's geometry or primitive data are modified, it will get flagged as dirty.
- Small issue with `libjpeg` and `libpng` include file paths was fixed to avoid possible unusual build errors on some systems.

## Visualizer
- Core of `Visualizer` plug-in was re-written. This should dramatically improve performance, and allows for updating of geometry on a per-primitive basis. It should be backward compatible, except for the API modifications given below.
- `Visualizer::addDisk()` methods have been removed.
- Line size argument for `Visualizer::addLine()` was removed because it didn't do anything.
- Removed `Visualizer::plotInit()` as this seemed to be dead code that was not used anywhere.
- Significant improvements to shadows, which should remove the issue of pixelated shadows when the domain is very large, and erroneous shadows cast on the ground when the aspect ratio of the domain is very high.
- Added `Visualizer::displayImage()` methods to display a PNG or JPEG image in the visualizer window.
- Depth images were re-worked. Calling `Visualizer::plotDepthMap()` works without calling other methods. Calculation of physical depth should now be correct.

## Plant Architecture
- Fixed `CMakeLists.txt` to automatically copy assets into the build directory if they are modified.
- Re-defined `interpolateTube()` function as a private member of the `PlantArchitecture` class to avoid naming clash with the `interpolateTube()` function of the canopy generator plug-in.
- Updates to the carbohydrate model to better represent carbon costs of wood growth. Credit to Ethan Frehner for these updates.

## Canopy Generator
- Minor change needed to achieve compatability with the new way that textures are handled in the `Context`.

## Energy Balance
- Removed `using namespace helios` from `EnergyBalance.cu` because it was causing a naming clash with the new `uint3` vector type.
- Reconfigured the plugin `CMakeLists.txt` to automatically detect all supported GPU compute capabilities and build them all. This should likely result in some performance improvements.

## LiDAR
- Reconfigured the plugin `CMakeLists.txt` to automatically detect all supported GPU compute capabilities and build them all. This should likely result in some performance improvements.
- Calls to `Visualizer::addLine()` were updated to reflect removal of line width argument.

## Voxel Intersection
- Removed `using namespace helios` from `VoxelIntersection.cu` because it was causing a naming clash with the new `uint3` vector type.
- Reconfigured the plugin `CMakeLists.txt` to automatically detect all supported GPU compute capabilities and build them all. This should likely result in some performance improvements.

## Project Builder
- Many more updates to the project builder plug-in, including ability to change the lighting model, texture tiling of the ground, and many others. Credit to Sean Banks for these updates.

## Radiation
- Added specular reflection in synthetic images for collimated and sun sphere sources (still need to implement disk, rectangle, and sphere sources).

# [1.3.31] 2025-05-10

## Context
- Fixed minor compiler warning that appeared within `Context::readPNGAlpha()`.
- Added overloaded `Context::writePLY()` to take a vector of UUIDs. Also added optional parameter to silence output printing.
- Some minor refactoring was done for the existing `Context::writePLY()` method to better validate file names and paths.
- `helios::CalendarDay()` function was not working correctly. The bug appeared to be introduced in the last version.

## Radiation
- Changed `RadiationModel::setDiffuseSpectrum()` such that it always needs to be associated with a band. This prevents confusion about the required order of the method call in the code.
- The spectral data file `plugins/radiation/spectral_data/solar_spectrum_ASTMG173.xml`, the diffuse spectrum contained negative values which caused an error.

## Plant Architecture
- Added `PlantArchitecture::isPlantDormant()`.
- Carbohydrate model updated to take a parameter structure rather than having hard-coded model parameters. Thanks to Ethan Frehner for these updates.
- Minor refactoring improvements throughout plant architecture code.
- Error corrected that was causing plants to flower too quickly if starting with closed flowers.

## Visualizer
- Minor refactoring improvements throughout visualizer code.
- There was an error in the mouse-based camera controls that could cause phantom camera rotation while zooming.

## Project Builder
- Lots of project builder updates and bug fixes. Credit to Sean Banks for these updates.

# [1.3.30] 2025-05-01

*Added automated performance benchmarking
*Fixed documentation sidebar navigation collapse issue

## Context
- Added `Context::setPrimitiveNormal()`, `Context::setPrimitiveElevation()`, and `Context::setPrimitiveAzimuth()` methods.
- Added `sample_Beta_distribution()` funciton to randomly sample from a Beta distribution for inclination angle.
- Added `sample_ellipsoidal_distribution()` funciton to randomly sample from an ellipsoidal distribution for azimuth angle.
- Added explicit `normalize()` function for `vec2`, `vec3`, and `vec4` types.
- Minor performance improvements for Helios vector types and `Context` operations.
- Added `OpenMP` parallelization for primitive area calculations from transparency textures.
- Changed the type of 'primitives' and 'objects' from `std::map` to `std::unordered_map` to improve performance.
- Changed `Context::getObjectPrimitiveUUIDs( uint ObjID )` method to support passing an ObjID of 0.
- `Context::getObjectPrimitiveUUIDs( const std::vector<uint> &ObjIDs )` was missing a check for existence of the ObjID object.
- Overloaded `getPrimitiveParentObjectID( const std::vector<uint> &UUIDs  )` added to take a vector of UUIDs.
- When tile objects are created, completely transparent sub-patch tiles are no longer deleted because this causes problems in the radiation model.
- `Context` primitive and object class constructors were made 'protected' so that they cannot be instantiated outside of the `Context`.
- Many new self-tests were added (credit to Ismael Mayanja for this addition).
- Refactoring of PNG and JPEG image to improve robustness.

## Radiation
- For two-sided primitives, diffuse ray launches were split into two passes to dramatically improve thread coherence and thus performance.
- An issue with texture mapping for tile objects was fixed.
- `OptiX` variable declarations were moved to `RayTracing.cuh` header file.
- Moved texture sampling in `rayGeneration.cu` into a separate function to avoid redundant code.
- New method for handling periodic boundaries was implemented to improve performance.
- Completely transparent sub-patch tiles are no longer excluded from calculations.

## Plant Architecture
- Many updates to carbohydrate model code. Credit to Ethan Frehner for these updates.
- Added methods to calculate the leaf azimuth distribution of a plant (see `PlantArchitecture::getPlantLeafAzimuthDistribution()`), and overloaded versions of leaf angle distribution calculation functions that take a vector of multiple plant IDs.
- Added method to set the leaf angle distribution of a plant.

## Visualizer
- `Visualizer::setColorbarRange()` was not properly setting the colorbar range.

## Project Builder
- Many updates and improvements to the project builder plug-in. Credit to Sean Banks for these updates.

# [1.3.29] 2025-04-14

*Tutorial #12 added for canopy water-use efficiency example. (credit to Ethan Frehner for this addition)

## Context
- Added a check to `Context::getUniquePrimitiveParentObjectIDs()` to return an empty output objID vector if given an empty input UUID vector.
- Error corrected with `OBJ` file loading that could cause incorrect material depending on the ordering of values in the material file.
- The latest Xcode version on MacOS caused an error in `libpng`, which was fixed.

## Radiation
- There were many instances where calling setter methods after calling `updateGeometry()` would cause issues. This has been fixed by making sure the setters force recalculation of the radiative properties.

# [1.3.28] 2025-02-25

🚨+ NEW PLUG-IN + 🚨
- project builder plug-in added. GUI and XML interface for creating projects. This is still in beta testing. Credit to Sean Banks for this addition.

++Substantial expansion of self-tests for `boundarylayerconductance`, `energybalance`, `photosynthesis`, `solarposition`, `stomatalconductance`, `syntheticannotation`, and `visualizer` plug-ins
++New documentation theme

## Context
- Many upgrades to substantially improve performance for CPU code.
- Upgrades to `OBJ` file writing, including making Gazebo compatable and adding option to write normals to `OBJ` files. Credit to LeRoy Corentin for this addition.

## Radiation
- Minor change in `RadiationModel::runBand()` to set all primitive data values in a single `Context` method call for efficiency.
- Changed up logic for radiation property setting. If a spectrum is specified for reflectivity or transmissivity, this can be overridden for a single band by specifying the primitive data `"reflectivity_[bandname]"` or `"transmissivity_[bandname]"`.

## Plant Architecture
- `cowpeaLeafPrototype_unifoliate_OBJ()` asset function was incorrect in the last commit, and would cause an error if used.
- The plugin now writes primitive data `"object_label"` for all organs it creates.
- Some minor fixes to bean `OBJ` assets.
- Removed erroneous organ labels in `MaizeTassel.obj` and `TomatoFlower.obj` assets.

## Boundary-Layer Conductance
- Corrected spelling of 'Pohlhausen'. This should still be backward compatible, as it also accepts the spelling "Polhausen".

## Photosynthesis
- The way parameters are set for the `FvCB` model has been clarified to be more explicitly clear about how temperature response is being treated.

# [1.3.27] 2025-02-11

**Some experimental `OpenMP` parallelization has been added. This is not enabled by default yet, but can be turned on by setting the CMake option `ENABLE_OPENMP` to `ON`.**
**Updates to core `CMakeLists.txt` to use more modern CMake features.**

## Context
- `Context::pruneTubeNodes()` was added to allow for removal of part of a tube object.

## Plant Architecture
- Added ground cherry weed model.
- Minor fix in `PlantArchitecture::getPlsantLeafInclinationAngleDistribution()` to prevent rare out of range index.
- Changed `PlantArchitecture::getPlantLeafInclinationAngleDistribution()` to area-weight the distribution, and removed the 'normalize' optional argument.
- Added `PlantArchitecture::prunBranch()` method to remove all or part of a branch and its downstream branches.
- Removed shoot parameter `'elongation_rate'`. There is now an `'elongation_rate_max'` shoot parameter that can be set by the user. The actual elongation rate can be reduced dynamically if the carbohydrate model is enabled.
- Many updates to carbohydrate model. Credit to Ethan Frehner for these updates.

## LiDAR
- Added `exportTriangleAzimuthDistribution()` to write the triangulated azimuthal angle distribution to a file. Credit to Alejandra Ponce de Leon for this addition.
- The output distribution from `exportTriangleInclinationDistribution()` was not being normalized.

## Radiation
- Added bindweed spectra to the default library.
- There was an error in the `writeObjectDataLabelMap()` method that could cause undefined behavior if the UUID in the pixel label map did not exist in the `Context`.
- There was an error in the `writeObjectDataLabelMap()` method where the primitive UUID was being used instead of the object ID.
- There was an error in the model that could cause incorrect assignment of radiative properties if `runBand()` is called with fewer bands than a previous call to `runBand()`.
- The previous version could cause unnecessary updating of radiative properties, resulting in a performance hit. This has been fixed.
- Revised the radiation plug-in `CMakeLists.txt` to use a modern CMake approach for building CUDA source files. This update should also enable indexing of `.cu` source files in IDEs such as CLion.

# [1.3.26] 2025-01-17

## Context
- Definition of global `PI_F` variable in `global.h` was causing a build issue on some compilers

## Visualizer
- Added mouse-based camera controls in the interactive visualizer. Credit to Sean Banks for this update.

## Plant Architecture
- Added methods for querying bulk properties of a plant (total leaf count, stem height, plant height, leaf angle distribution) and write plant mesh vertices to file.

# [1.3.25] 2025-01-03

*Updated copyright dates to 2025*

## Plant Architecture
!!! Many significant changes in this release !!!
- The way leaf prototypes are generated has changed. There is now a modifiable parameter set that controls procedural leaf generation (or loading a model from an `OBJ` file).
- Changed generic leaf prototype function to be able to represent leaf "buckling", such as what happens to long leaves of grasses like maize.
- Removed shoot parameter `'leaf_flush_count'`.
- Added shoot parameter `'max_nodes_per_season'` to allow the shoot to stop growing for the season, but continue adding nodes in future seasons.
- Phenological thresholds for plants have been changed to be realistic (e.g., the phenological cycle for perennial plants corresponds to days in a year).
- A maximum age limit for plants has been added so users don't inadvertantly specify a very old plant that will cause the program to hang.
- Changed the way that vegetative bud break probability is handled such that it can vary along the shoot. The relevant parameters are now `'vegetative_bud_break_probability_min'` and `'vegetative_bud_break_probability_decay_rate'`.
- Changed the way that downstream leaf area is calculated to improve computational efficiency. This required some changes in the 'girth_area_factor` parameter.
- Committed all Blender project files used to create organ `OBJ` models: `plugins/plantarchitecture/assets/Blender_organ_models/`
- Moved initial internode radius from being a shoot parameter to a phytomer parameter, since it is constant along the shoot and over time.
- Added overloaded `PlantArchitecture::advanceTime()` method that allows to specify the time step in years and days for advancing over long time periods.
- Changed the name of the shoot parameter `'phyllochron'` to `'phyllochron_min'` to be consistent with how it will be used in the carbohydrate model.
- Added actual self-test that builds all plants in the library.

## Visualizer
- Problem fixed in freetype `zconf.h` file that caused build errors on latest MacOS compilers.
- All output messages were not being properly suppressed after calling `disableOutputMessages()`.

## Canopy Generator
- Many edits made regarding how parameters with random variation are handled, mainly to ensure proper constraints on values (e.g., always positive).

# [1.3.24] 2024-11-27

* Added `utilities/dependencies.sh` script to automatically install all dependent libraries on Linux and MacOS. Credit to Sean Banks for creating this script.

## Context
- Seemed to still have an issue with tube objects, where there was severe twisting.

## Plant Architecture
- Numerous model improvements via parameter tuning and texture adjustments
- Added rice, maize, and walnut models
- Changed map structures that hold organ prototypes to use the prototype function pointer as the key rather than a string, which allows different prototypes along a single shoot.
- Peduncles were not correctly lining up with their parent petioles.

## Radiation
- Error corrected in radiation camera documentation example code.

## Photosynthesis
- Updated code to include stomatal sidedness option (this was already described in the documentation, although it had not been implemented).

# [1.3.23] 2024-11-19

## Context
- Still some lingering issues with `Context::addTubeObject()` in which tube creation could fail.

## Visualizer
- Added warning in `Visualizer::buildContextGeometry()` if there is existing `Context` geometry already in the `Visualizer` that may have needed to be cleared.
- When calling `Visualizer::clearGeometry()`, the colorbar range was not being reset, which could cause unexpected behavior.
- Changed default lighting intensity to be brighter in order to better match the default behavior of 3rd party renderers such as Blender.
- Added method `Visualizer::setLightIntensityFactor()` to allow users to adjust the intensity of the lighting in the scene.

## Plant Architecture
- Some updates to bean, cowpea, and apple model parameters and assets.
- Changed `PlantArchitecture::buildPlantCanopyFromLibrary()` to accept an optional argument specifying the germination rate.
- Fixed error in which fruit could potentially become disconnected from their peducle over time.
- Fixed error that was causing flowers not to open.
- Added optional phenological parameter `'max_leaf_lifespan'` to allow leaves to die based on age, which is especially important for evergreen plants.
- Updates to carbohydrate model. Credit to Ethan Frehner

## Photosynthesis
- Error corrected that could cause an incorrect temperature response depending on how model parameters are set. Thanks to Kyle Rizzo for this fix.
- Added methods to disable output messages.

## Stomatal Conductance
- Added methods to disable output messages.

## Canopy Generator
- Error fixed when parsing `XML` files for strawberry canopies. Thanks to Heesup Yun for the fix.

## Radiation
- Error corrected in the camera model related to the field of view and aspect ratio. Thanks to Peng Wei for this fix.

# [1.3.22] 2024-11-01

## Context
- Methods `Context::sumPrimitiveSurfaceArea()`, `Context::calculatePrimitiveDataAreaWeightedMean()`, and `Context::calculatePrimitiveDataAreaWeightedSum()` to check if primitive area is NaN, and if so exclude it from calculations.
- Added `parse_int2()`, `parse_int3()`, and `parse_RGBcolor()` functions to `global.cpp`.
- Added `open_xml_file()` function to `global.cpp` that opens an `XML` file and checks for basic validity.
- Added `'Location'` type to `helios_vector_types.h` to store latitude, longitude, and UTC offset.
- Added `Context::listTimeseriesVariables()` to return a list of all existing timeseries variables.

## Plant Architecture
- Some updates to soybean model parameters.
- Added methods to query UUIDs and Object IDs for all plants in the model to avoid having to loop over each plant instance.
- Some additional checks were needed to make sure the tube internode object actually exists in the Context, otherwise there could be an out-of-bounds error.
- Removed the Shoot Parameter 'internode_radius_max', as it is not needed anymore after the pipe-model-based internode girth scaling was added.
- Corrected some issues with reading/writing plants using strings or XML. Namely, some parameters like the phyllotactic angle were not being applied correctly across shoots.
- Added `PlantArchitecture::getCurrentPytomerParameters()` to make it easy to get all the phytomer parameters structures to pass to `PlantArchitecture::generatePlantFromString()`.

## Radiation
- Split spectral_data/surface_spectral_library.xml into separate files for soil, leaves, bark, and fruit, and added many new species. Credit to Kyle Rizzo for these additions.
- Some default values were set in `RadiationModel.cpp` while others were set in `RadiationModel.h`. Everything was moved to be set in the RadiationModel constructor, which is in `RadiationModel.cpp`.

## Solar Position
- Default constructor changed to load the location based on the location set in the Context.
- UTC offset variable changed from int to float type.

## Visualizer
- Visualizer::printWindow() now creates the output directory if it does not already exist.

# [1.3.21] 2024-10-24

## Context
- There was an error introduced in the previous version for writing OBJ files. If no output directory was explicitly specified, the write would fail.
- Added `validateOutputPath()` function to `global.cpp` to validate output files and directory paths.
- Replaced `getFile*()` functions in `global.cpp` with more robust `std::filesystem` functions.
- Added improved file validation to `Context::writeXML()`.

## Radiation
- There was an error introduced in the previous version for writing image output files. If no output directory was explicitly specified, the write would fail. Removed the `validateOutputPath()` function implemented in the previous version, and replaced it with a better version implemented in `global.cpp`.

## Plant Architecture
- The 'tortuosity' shoot parameter was multiplied by a hard-coded factor of 5.0. This was removed, and all tortuosity values in the plant library were scaled by a factor of 5.
- There were some errors with the parameters of some plants introduced in the previous version.
- Added file validation to `PlantArchitecture::writePlantStructureXML()`.

# [1.3.20] 2024-10-21

## Context
- Texture mapping for sphere objects was not correct. The top cap was not being properly mapped, resulting in a dark spot.
- Added `Context::listGlobalData()` to list out all global data in the Context.
- There were still issues with tube twisting when using `Context::appendTubeSegment()` based on the implementation from v1.3.19. This should now be fixed.
- Modified helios vector types `vec2`, `vec3`, and `vec4` normalize methods to also return the normalized vector. This allows for chaining of operations.

## Energy Balance
- Added overloaded version of `EnergyBalanceModel::addRadiationBand()` to add multiple bands at the same time by passing a vector.

## Stomatal Conductance
- Error in `StomatalConductanceModel::setBMFCoefficientsFromLibrary(const std::string &species_name)` function fixed.

## Plant Architecture
- Added capability of having evergreen plants. This is controlled through `PlantArchitecture::setPlantPhenologicalThresholds()`;
- Added olive, pistachio, and apple trees and grapevine (VSP) to the library.
- 'flower_arrangement_pattern' parameter of the internode has been removed. It currently now follows the phyllotaxy of the parent shoot.
- An error was corrected in which the first peduncle segment was being set to the internode color.
- An error was corrected that would cause inconsistent behavior of the shoot internode when there were multiple child shoots originating from the same node.
- Changed how girth scaling is handled. The shoot girth is now calculated based on the downstream leaf area. The new parameter is called "girth_area_factor", which is cm^2 branch area / m^2 downstream leaf area.
- The parameter 'flowers_per_rachis' was changed to be 'flowers_per_peduncle'.

## Radiation Model
- When writing output images, the radiation model now checks to make sure the output directory exists and creates it if it does not.

## Synthetic Annotation
- Error (Windows OS) fixed to use the filesystem library for file management instead of mkdir. Credit to Sean Banks for this edit.

## Weber-Penn Tree
* Credit to Corentin LEROY for these edits
- Addition of variable range parameters for WeberPenn tree generation
- Addition of a sample project to demonstrate how one could build tree orchards based on a WeberPenn XML configuration

## Canopy Generator
* Credit to Corentin LEROY for these edits
- Handling of parameters that were not parsed from a CanopyGenerator XML configuration for grapevine canopies
- A refactoring of the way canopy types are handled. Now all canopy classes inherit from BaseCanopyParameters, and all grapevine canopy classes inherit from BaseGrapeVineParameters. On top of that, parameters read from an XML file are stored so that canopies or individual plants can be built later on. This allows client code to have no knowledge at all about the types of canopies or plants that can be built; this information is exclusively written in the configuration file.
- Addition of variable range parameters for grapevine canopies
- Addition of parameters to create dead plants or to have missing plants (holes) in grapevine canopies
- Addition of parameters to set the cordon length independently from the plant spacing for grapevine canopies. Until now, the plant spacing was used so that there was no discontinuity between neighbor vine stocks. These new parameters allow to potentially have gaps between vine stocks, or even have them overlap with each other (if the cordon length is greater than the plant spacing).
- Addition of a sample project to demonstrate how one could build realistic vineyards based on CanopyGenerator XML configuration.

# [1.3.19] 2024-09-20

**Changed to c++17 standard**

## Context
- Added capability of manually setting triangle vertices (see Context::setTriangleVertices()).
- OBJ writer checks if output directory exists, and if not it creates it (and if it can't create it an error is thrown).
- OBJ writer automatically copies all model texture files to the output directory.
- Specular material property in OBJ output models was not being set when there is a texture.
- Added version of Context::addTubeObject() that allows for explicit specification of texture mapping coordinates.
- Added method to append a segment to an existing tube object (see Context::appendTubeSegment()).
- Added methods to scale tube objects in the radial and axial directions (see Context::scaleTubeGirth() and Context::scaleTubeLength()).
- Added decrement (-=) operator for vec2, vec3, vec4, int2, int3, and int4 vector types.
- Added inequality (!-) operator for int2, int3, and int4 vector types.
- Added unary minus (multiply by -1) operator for vec2, vec3, vec4, int2, int3, and int4 vector types.
- A memory leak was fixed in helios::getImageResolutionJPEG() that would occur when JPEG image textures are used.

## Plant Architecture
* Many significant updates to the plant architecture model. Some parameter names have changed.
- Shoots are now made up of tube objects rather than cone segments.
- Shoot tubes can be textured.
- Peduncle tube color can be explicitly specified.
- Context geometry is not updated until the end of the specified timestep (i.e., the argument of PlantArchitecture::advanceTime()). For example, if advanceTime() is given a timestep of 50 days, the Context geometry will only be updated at the end of 50 days. This makes the model run much faster.
- Library models added for lettuce and wheat.

## Photosynthesis
*Credit to Kyle Rizzo for these updates
- Temperature response functions have been overhauled in the photosynthesis model. Users have the option to select from several different types of temperature response functions.
- Users can now choose between a rectangular hyperbolic or non-rectangular hyperbolic J light response function.
- Added a photosynthesis model (FvCB) parameter library for a range of species.
- Added helper functions to assist setting the parameters for the temperature response functions.

## Visualizer
- A memory leak was fixed in Visualizer::addTextboxByCenter due to freetype library not being properly cleaned up.

## Radiation
- Reflected and transmitted diffuse radiation flux values were not correct. They were not being properly scaled by the ambient diffuse flux.

## Stomatal Conductance
*Credit to Kyle Rizzo for these updates
- Added a stomatal conductance model (BMF) parameter library for a range of species.

# [1.3.18] 2024-08-28

## Context
- Added parse_vec2 and parse_vec3 functions in global.h/global.cpp to parse vec2 and vec3 from a string.
- Added parse_xml_node_[*] functions in global.h/global.cpp to parse XML nodes of different types.
- Added the capability to calculate the volume of closed compound objects.
- Added the capability to hide primitives and objects within the Context such that they won't be visualized or used in plug-in calculations.
- Many performance improvements in the Context.

## Radiation
- Added warning if users add more than one sun source.

## Plant Architecture
- Changed name and behavior of shoot parameters: "insertion_angle_tip", "insertion_angle_decay_rate", "internode_length_max", "internode_length_min", "internode_length_decay_rate" (previously "child_insertion_angle_tip", "child_insertion_angle_decay_rate", "child_internode_length_max", "child_internode_length_min", "child_internode_length_decay_rate"). All of these parameters now apply to the shoot type corresponding to the ShootParameters structure and not the child.
- Added new phytomer parameter 'leaf.unique_prototypes', which controls copying of leaf prototypes to improve efficiency. By default, leaf.unique_prototypes = 1, which means that all leaves will look identical. Increase this value to increase random variation.
- Added Eastern redbud and asparagus models to the library.
- Base framework for carbohydrate model added. These methods were moved to src/CarbohydrateModel.cpp.

## Visualizer
- There was an error in the case 'samples/visualizer' related to the sun position. Thanks to Jan Graefe for pointing this out.

## Energy Balance
- Removed use of "evaporating_faces" input primitive data to specify whether the leaf is hypostomatous or amphistomatous. Instead, a more general version using 'stomatal_sidedness' was implemented which allows continuous variation in stomatal sidedness.

## Photosynthesis
- Treatment of twosided_flag and stomatal sidedness in the moisture/CO2 conductance is now consistent with the energy balance model.

# [1.3.17] 2024-08-19

## Context
- Warning added to Context::loadOBJ() to warn if voxels exist in the Context (not supported for OBJ files). Previously, this would cause the program to crash.

## Visualizer
- Fixed a warning that could be issued if no primitives have textures AND the watermark is hidden.

## Plant Architecture
- The overall dimensions of several plant library models was increased to be more realistic.
- Behavior of axillary and terminal buds were separated such that they can be controlled independently.
- Fixed an error with leaf yaw when the leaf is compound.
- Fixed an error in which some primitives were not being deleted when ground collision was enabled.
- Sorghum model can now produce a panicle.
- Optional output object data is now finished and should be working correctly. This avoids creating large amounts of object data when not needed.
- When manually adding shoots via addBaseStemShoot(), appendShoot() or addChildShoot(), an option was added to give a taper to the shoot.

# [1.3.16] 2024-07-11

## Context
- Added Context::scanXMLForTag() to scan an XML file to see if it contains a specific tag.
- Added capability to scale a primitive about an arbitrary point in space rather than about the origin (see Context::scalePrimitiveAboutPoint()).
- Added capability to scale a compound object about its center or an arbitrary point in space rather than about the origin (see Context::scaleObjectAboutCenter() and Context::scaleObjectAboutPoint()).

## Radiation
- Added capability to set diffuse flux spectrum (see RadiationModel::setDiffuseSpectrum(), RadiationModel::setDiffuseSpectrumIntegral()). For now, the model does not calculate separate surface reflectivity and transmissivity for diffuse radiation, it assumes the same values as for the external source. This will be updated in the future.
- Added RadiationModel::getDiffuseFlux() to provide a consistent means for getting the diffuse flux for a band.
- Added cowpea stem spectra to the default surface spectral library.
- Changed the "ActiveGrow_LED_RedBloom" spectrum in the default light spectral library, as the one initially added in v1.3.14 was not correct.
- Added RadiationModel::writeObjectDataLabelMap() to write out object data pixel labels to an image.
- Error fixed that was causing incorrect pixel labels when there are multiple cameras.
- If global data for a spectrum from any of the spectral library files in plugins/radiation/spectral_data/ are referenced, the corresponding XML file will be automatically loaded.
- Labels for color board spectra in file plugins/radiation/spectral_data/color_board/Calibrite_ColorChecker_Classic_colorboard.xml and plugins/radiation/spectral_data/color_board/DGK_DKK_colorboard.xml were changed to make them unique.

## Solar Position
- Moved self-tests to separate selfTest.cpp file. Experimenting with new way of doing self-tests based on catch-try blocks and lambda functions.

## Plant Architecture
- Changed initial fruit scaling to be 25% of full size when it is created.

# [1.3.15] 2024-07-01

*Added Contributing.md file to the root directory of the repository to help guide users on how to contribute to the Helios project.

## Context
- Added checks to all primitive and object rotation functions to return immediately if a zero rotation is specified.
- Added checks to all primitive and object scaling functions to return immediately if no scaling is to be applied.
- Added checks to all primitive and object translation functions to return immediately if no translation is to be applied.
- Using JPEG textures with tiles was broken in v1.3.12.
- helios::readJPEG() was not working and would cause a segmentation fault.
- Added helios::getImageResolutionJPEG() function to query the resolution of a JPEG image without loading it.
- Changed UUID argument of Context::cropDomain() to be automatically trimmed of any UUIDs that were deleted as a result of cropping.
- vertex0, vertex1, and vertex2 data members of Triangle primitives were removed, as they are not used.
- Added Context::filterObjectsByData() methods to give object analogue to Context::filterPrimitivesByData().

## Radiation
- Added ASTMG173 diffuse reference spectrum ("solar_spectrum_diffuse_ASTMG173") to solar_spectrum_ASTMG173.xml.
- Renamed ASTMG173 direct reference spectrum to "solar_spectrum_direct_ASTMG173" in solar_spectrum_ASTMG173.xml. This should be used instead of the old "solar_spectrum_ASTMG173".
- Setting band fluxes based on the source spectrum was not working correctly.
- Changed self-test Case #9 to have a 'sun sphere' source instead of collimated source, since sun sphere sources are never checked in the self-test.

## Plant Architecture
- Added selfTest(). This is empty for now, but will be run to compile the plug-in when tests are run.
- Added PlantArchitecture::deletePlantInstance() to make sure everything gets cleaned up properly when deleting a plant. Just deleting the object IDs from the Context causes issues.
- Added check in PlantArchitecture::detectGroundCollision() to ignore objects that don't exist in the Context.
- Error corrected in parsing of plant string (credit to Heesup Yun for fixing this).
- Changed output tags/labels (e.g., plantID, peduncleID, etc.) to be object data instead of primitive data to decrease memory usage.

## Visualizer
- Fixed compiler warning about truncation when calling snprintf within Visualizer::addColorbarByCenter.

# [1.3.14] 2024-06-22

🚨+ NEW PLUG-IN + 🚨
- Plant Architecture plug-in merged from development branch to master repo. This plug-in is still in beta testing and is not yet fully documented and is likely to still have a number of bugs. Please report bugs as you find them.

## Context
- Cone object girth was not being properly scaled.

## Solar Position
- Added sub-model to calculate solar fluxes and diffuse fraction for cloudy conditions based on radiometer measurements (see SolarPosition::enableCloudCalibration()).
- Changed many variable names to make units more explicit.

## Radiation
- Added "ActiveGrow_LED_RedBloom" light to light spectral library.

# [1.3.13] 2024-06-10

- Fixed compiler warning in pugixml (convert_number_to_mantissa_exponent).
- Disabled CMake deprecation warnings.
- Upgraded zlib to v1.3.1 to get rid of compiler warnings
- Changed standard project CMakeList.txt to require cmake v3.15 on all systems.

## Context
- Added Context::incrementPrimitiveData() methods.
- Added overloaded version of Context::scalePrimitiveData() that does not take a UUID argument and scales data for all primitives.
- Added overloaded version of Context::queryTimeseriesData() that queries at the time currently set in the Context.

## Radiation
- **** significant change **** - 'sensor_size' was removed from the CameraProperties struct and replaced with FOV_aspect_ratio. The actual sensor_size values did not matter, and it was only the ratio of the size that determined the vertical field of view.
- Added RadiationModel::getCameraPosition(), RadiationModel::getCameraLookat(), and RadiationModel::getCameraOrientation() methods.
- Geometry for the light source model visualizations was not being correctly rotated.
- Added check to RadiationModel::setCameraSpectralResponse() to make sure band actually exists.
- Added Basler 730nm and 850nm filtered mono camera spectra to camera_spectral_library.xml.
- Correction to fix camera calibration in CameraCalibration::updateCameraResponseSpectra().
- Added RadiationModel::integrateSourceSpectrum() to easily integrate a source spectrum over a given wavelength range.
- Added a filter to RadiationModel::writeImageBoundingBoxes() to not write bounding boxes with a width of 0 pixels.
- Added RadiationModel::writeCameraImageData() to write out raw camera pixel flux data to ASCII text file.
- 'flux_to_pixel_conversion' argument of RadiationModel::writeCameraImage() was not implemented.
- File was not closed at the end of writing in RadiationModel::writeDepthImageData().
- Added RadiationModel::deleteRadiationSource().
- Deleted some overloaded versions of RadiationModel::addSunSphereSource() that take a sourceID as input to change the source ID. Instead we can use RadiationModel::deleteRadiationSource() and re-add a new source.
- Fixed an error in RadiationModel::getSourceFlux() for sun sphere sources that caused the flux to be incorrect.

# [1.3.12] 2024-06-03

*utilities/create_project.sh script*
- syntheticannotation plug-in was missing from this script, which also caused run_samples.sh to fail to run its self-test.

## Context
- Added Context::cleanDeletedUUIDs() to delete UUIDs from a vector when the corresponding primitive does not exist. This is useful, for example, to update UUID vectors when deleting some primitives, such as after calling cropDomain().
- Added fix for edge case in getFileExtension() to consider case where the filename starts with a '.' and had no extension.
- Performance improvements when adding geometry with textures. Existence of the texture file is now only checked when a new texture is added.
- Performance improvements when loading geometry with textures from XML file. The solid fraction is not re-calculated if it was previously written to the XML file being read.

## Radiation
- In-place version of RadiationModel::scaleSpectrum() was not actually added in the last commit.
- Added a check to make sure that the radiation camera position and 'lookat' coordinates are not the same.
- Added a check in RadiationModel::writeNormCameraImage() to throw an error if the camera data does not exist. This check was there for RadiationModel::writeCameraImage(), but was missing in RadiationModel::writeNormCameraImage() which could cause an uncaught error.
- Added support for periodic boundary conditions with depth images.
- Changed previous version of RadiationModel::writeDepthImage() to RadiationModel::writeDepthImageData() (writes ASCII files with depth image data).
- Added new RadiationModel::writeDepthImage(), which writes a JPEG version of (normalized) depth images.
- Removed previously deprecated version of RadiationModel::addRadiationCamera(). Use versions that take a CameraProperties struct instead.
- Behavior of twosided_flag = 0 was changed for direct sources. Previously, primitives could receive direct radiation from the back side when twosided_flag = 0, but now they cannot.
- twosided_flag = 2 was not implemented correctly and was not working in most cases.
- Added case for twosided_flag = 3 to make the primitive completely invisible to any radiation.
- Added ability to visualize radiation sources by adding their geometry to the Context. See RadiationModel::enableLightModelVisualization().
- Added ability to visualize radiation cameras by adding their geometry to the Context. See RadiationModel::enableCameraModelVisualization().

# [1.3.11] 2024-05-24

## Context
- Context::filterPrimitivesByData() was not properly filtering out primitives that did not have the specified primitive data field.

## Radiation
- Added overloaded version of RadiationModel::scaleSpectrum() that performs scaling in-place without creating new global data.
- Periodic boundary conditions were not working correctly with the radiation camera.
- Output radiation images were incorrectly flipped about the vertical axis.
- There was an error with texture coordinates. For Patches, textures were flipped about the x- and y-directions, and for Triangles, textures were flipped about the y-direction.
- Combined DGK colorboard spectra in plugins/radiationmodel/spectral_data/color_board/ into a single file named DGK_DKK_colorboard.xml. Also added a JPEG image reference of the colorboard.
- Added Calibrite ColorChecker colorboard in plugins/radiationmodel/spectral_data/color_board/.
- ColorCalibration::addColorboard() was changed to accept everything that is needed to fully define the colorboard. Accordingly, ColorCalibration::setColorboardReflectivity() was removed.
- Argument order of ColorCalibration::addDefaultColorboard() was changed to be consistent with ColorCalibration::addColorboard() and typical Helios convention.
- Added method to output optional primitive data (reflectivity and transmissivity values).
- Updated calibrated_CREE6500K_Basler-acA2500-20gc_spectral_response_[*] spectra in the camera library to be properly normalized.

# [1.3.10] 2024-05-14

## Context
- Added Context::duplicatePrimitiveData(), Context::duplicateObjectData(), and Context::duplicateGlobalData() methods to duplicate existing primitive, object, and global data.
- Added Context::renamePrimitiveData(), Context::renameObjectData(), and Context::renameGlobalData() methods to rename existing primitive, object, and global data.
- Added Context::clearGlobalData() method to delete global data.

## Synthetic Annotation
- Added synthetic annotation self-test sample.
- Added synthetic annotation to utilities/run_samples.sh automated testing script.
- Error fixed in SyntheticAnnotation::setCameraPosition() where arguments were not being correctly assigned.
- Error fixed in SyntheticAnnotation::render() where the 'outputdir' string needed to be converted to string in the error message.

# [1.3.9] 2024-04-17

* Many documentation updates
* Leaf Optics plug-in was missing from utilities/create_project.sh script

## Context
- Added check to Context::doesPrimitiveExist() for an empty UUID vector, which could cause undefined behavior.
- Added check to Context::addPolymeshObject() for an empty UUID vector.
- Added overloaded version of Context::getObjectPrimitiveUUIDs() that accepts a 2D vector of object IDs.
- Added inequality operators for vec2, vec3, vec4, int2, int3, int4, Date, Time, and SphericalCoord.
- Changed SphericalCoord to make elements read-only to make sure that elevation and zenith angles remain linked.

## Radiation
- In selfTest() test #17, camera HFOV was increased (by factor of 2) to account for correction from version 1.3.8.

## LiDAR
- Degrees vs. radians was not handled correctly if zenith/azimuth is specified from an input XML file.

*AerialLiDAR*
- Degrees vs. radians was not handled correctly if zenith/azimuth is specified from an input XML file.

# [1.3.8] 2024-03-06

* Documentation updates

## Context
- Added method to easily increment (sum) global data (see Context::incrementGlobalData()).

## Radiation
- Added check to RadiationModel::writePrimitiveDataLabelMap() to print a warning if the primitive data was empty for all pixels.
- There was an error with the radiation camera field of view in that the actual field of view in the image was half that of the specified HFOV value.

# [1.3.7] 2024-01-23

* Updated copyrights to 2024 *

## Context
- Changed methods Context::setCurrentTimeseriesPoint(), Context::queryTimeseriesData(), Context::queryTimeseriesDate(), and Context::queryTimeseriesTime() to error out if the timeseries data does not exist. Previously, only a warning was issued, which caused a segmentation fault.
- Added explicit error message to geometry generation functions when the specified texture file dies not exist.

## Radiation
- Error corrected in RadiationModel::setSourcePosition() causing source positions to be incorrect for rectangle and disk source types.
- Added overloaded version of RadiationModel::setSourcePosition() to accept a spherical coordinate instead of Cartesian vec3.
- Added method to scale a spectrum by a constant factor (see RadiationModel::scaleSpectrum() and RadiationModel::scaleSpectrumRandomly()).
- Added method to blend multiple spectra together (see RadiationModel::blendSpectra() and RadiationModel::blendSpectraRandomly()).
- Added additional cowpea spectra to the default spectral library.

## Leaf Optics
- The global data labels for generated spectra now appends an underscore between the "leaf_reflectivity_" and "leaf_transmissivity_" and the label.
- Added LeafOptics::selfTest().
- Added overloaded version of LeafOptics::run() that generates the spectra, but does not assign to any UUIDs.
- Fixed an issue where a file was reference from the RadiationModel plug-in, making it so that the LeafOptics plug-in could not be used without the RadiationModel plug-in.

# [1.3.6] 2023-12-21

## Radiation
- Fixed issue in RadiationModel::writePrimitiveDataLabelMap() that caused an error thinking that the file could not be opened.
- In some rare edge cases, there was a segmentation fault in direct_raygen() and diffuse_raygen() for textured triangle ray generation.
- There was an error in one version of RadiationModel::integrateSpectrum() causing an index out of bounds.
- If primitives had area of NaN, this would cause an NaN warning from the radiation model. These primitives are now excluded in RadiationModel::updateGeometry().
- There was an error in the camera model for diffuse radiation where the flux was always equal to 1.0.
- Modified input arguments of RadiationModel::writePrimitiveDataLabelMap(), RadiationModel::writeDepthImage(), and RadiationModel::writeImageBoundingBoxes() to be consistent with the convention used by RadiationModel::writeCameraImage().
- Modified RadiationModel::writeImageBoundingBoxes() to be able to specify the object class ID as an argument, and an option to append the label file so that multiple classes can be written.

## LiDAR
- Triangulation could in rare cases produce triangles with a surface area of NaN, which would cause problems when calculating the area-weighted angle distribution. These triangles are now automatically removed.

# [1.3.5] 2023-12-13

- Some updates to documentation and README

## Context
- There was an error in the documentation for reading .obj files. When object groups are specified in the .obj file, the object label/name is assigned to primitive data called 'object_label'. Previously, the documentation said 'object_group'.

## Radiation
- Images written by RadiationModel::writeCameraImage() were upside-down.
- Added direct writing of label bounding boxes (see RadiationModel::writeImageBoundingBoxes).
- Method RadiationModel::writeNormCameraImage() was not working correctly. It did not actually normalize by the maximum image value.

## Visualizer
- There was an error that could cause the Helios watermark to get cut off if the window width is too narrow.

# [1.3.4] 2023-11-10

## Context
- Context::getTimeriesLength() was giving a warning that there was no return value from non-void function. This was fixed by adding a return statement after the helios_runtime_error() call, although it is not technically needed.
- sum() function added to sum values in a vector.
- Added a check to Context::addPolymeshObject() to ensure that all primitives in input UUID vector exist.
- Added overloaded version of Context::doesPrimitiveExist() that accepts a vector of UUIDs to check all UUIDs in the vector at once.

## Canopy Generator
- Added canopy of conical crowns filled with homogeneous vegetation.

## Visualizer
- Only apply GLFW hints "GLFW_OPENGL_FORWARD_COMPAT" and "GLFW_OPENGL_PROFILE" on MacOS. They are needed on Mac, but may cause issues in certain cases on Linux.

## Energy Balance
- There was a memory leak on the host and GPU associated with the variables 'surfacehumidity' and 'd_surfacehumidity' that has now been fixed. It appears this issue was introduced in v1.2.63.

# [1.3.3] 2023-10-24

## Context
- Simpler overloaded versions of Context::loadPLY() and Context::loadOBJ() added that only require a filename argument.

## Stomatal Conductance
- Any steady-state stomatal conductance model can now be run in dynamic mode based on stomatal time constants for opening and closing.

## Solar Position
- Added method calibrateTurbidityFromTimeseries() to calibrate turbidity based on a timeseries of measured solar irradiance. For now, this method only uses the maximum solar flux in the dataset to calibrate the turbidity.
- Several methods were made const to have const-correctness.

# [1.3.2] 2023-10-20

## Context
- Try making Context::selfTest() static (again) so it can be run without declaring the Context class.
- Fixed and issue in helios::parse_float() that could cause and out of bounds error if the parsed value requires more precision than can be stored in a float.

## LiDAR
- Added error checking to LiDARcloud::export[*] methods to check whether the output file was successfully created.
- Added method LiDARcloud::exportTriangleInclinationDistribution() to easily calculate and export triangulation angle distribution.
- If users specify a scan thetaMax that is out of range and thetaMax is truncated to pi, the thetaMin value will also be set to 0.
- ScanMetadata::direction2rc() function will truncate any points outside of the specified scan range (thetaMin - thetaMax; phiMin - phiMax).

# [1.3.1] 2023-09-14

* Changed copyright header information for most plug-ins to remove authorship information.

## Synthetic Annotation
- Include paths in CMakeLists.txt changed to relative paths to avoid build errors on some systems.
- Error fixed in SyntheticAnnotation::setCameraPosition() where arguments were not being correctly assigned.
- Converted to using helios_runtime_error() for error handling.

## LiDAR
- Converted to using helios_runtime_error() for error handling.
- Removed 'Nhits' field from ScanMetadata struct, as this was not used.
- LiDARcloud::syntheticScan: Changed the method of grouping rays into hit points so that it is based on detecting peaks in the histogram of intensity weighted distance, closer to what a real LiDAR scanner would do. A pulse distance threshold is then used to merge hit points that are close together.
- LiDARcloud::syntheticScan: scanner range was set to 1000 m instead of 1e6. Miss points are now assigned a value of 1001 m.
- LiDARcloud::calculateLeafAreaGPU_synthetic: removed unused components, including weighting by sine of zenith angle in transmission probability calculation
- LiDARcloud::calculateLeafAreaGPU_synthetic: fixed issue with intensity weighting that caused total miss beams to not be accounted for in transmission estimates. This issue was was introduced in version # [1.2.60] when intensity of miss points was switched to zero in syntheticScan.
- Minor code cleaning.

## Radiation
- Calibration "calibrated_CREE6500K_NikonD700_spectral_response_*" in camera_spectral_library.xml edited to be consistent with normalized spectrum for CREE LED light source.
- Added example to documentation of writing image pixel labels.

# [1.3.0] 2023-09-06

---- Additions since v1.2.0 ----

## Radiation Model
The radiation model has been re-designed, with the following primary additions:
- Multiple radiation bands are run within a single ray trace by calling RadiationModel::runBand() with a vector of band labels.
- The model can simulate multiple camera sensors for any radiative band, as well as depth and longwave emission (thermal).
- Support was added for easily calculating source fluxes and surface radiative properties based on spectral data.

## Leaf Optics
- Leaf optics plug-in added to calculate leaf optical properties based on the PROSPECT model.

*Boundary-Layer Conductance*
- Separate plug-in was added to calculate boundary-layer conductance based on several models.

## LiDAR
- Support for generating synthetic full-waveform data added.
- Support for auto-labeling synthetic point clouds added.

## Synthetic Annotation
- Synthetic annotation plug-in added to create annotations for images generated by the Visualizer.

# [1.2.70] 2023-09-05

*Changed core/CMake_project.txt to set HELIOS_DEBUG variable instead of _DEBUG, which could cause build conflicts on Windows.
*Set CMake policy CMP0079 to "NEW" in core/CMake_project.txt to allow for target_link_libraries() to be used with imported targets.
*Add target_link_libraries() between all plug-ins and helios target in core/CMake_project.txt to avoid build errors on some systems.

## Context
- Fixed error in Context::loadTabularTimeseriesData() that caused incorrect reading of 'minute' values.

## Aerial LiDAR
- Fixed and error with implementation of helios_runtime_error() that caused a compile error.

# [1.2.69] 2023-08-28

* utilities/create_project.sh will now figure out the current directory name and use it as the executable name if run inside the project directory.
* Memory leak checking option added to utilities/run_samples.sh for Linux and MacOS.
* Added documentation about setting Timeout Delay (TDR) on Windows systems to avoid GPU timeout errors.

## Context
- Polymeshes were not implemented in Context::loadXML().
- Removed 'remapped_ObjIDs' variable from Context::loadXML() function, as this was not used.
- Memory leak when creating Tile objects fixed.
- Changed push_back() to emplace_back() in Context::getTileObjectAreaRatio() and Context::setTileObjectSubdivisionCount() methods.
- Context copy constructor and assignment operator deleted to prevent copying of the Context.

## LiDAR
- Point cloud rotations specified in input XML or ScanMetadata was not working correctly.

## Visualizer
- Visualizer::setColormap() with custom colormaps was not working correctly.
- Visualizer now uses helios_runtime_error() for error handling.
- Cleaning of the Visualizer code throughout.

## Energy Balance
- Energy balance now uses helios_runtime_error() for error handling.

# [1.2.68] 2023-08-17

* Added new error handling function 'helios_runtime_error', which allows for greater control over error messages. If running in debug mode, it will output the error message to stderr as well as throwing an exception.

## Context
- Incorporated new error handling function 'helios_runtime_error' into all Context-related files.
- Polymesh objects were not being properly written to XML files (Context::writeXML()). The \<polymesh\> tag was not being closed properly.
- The overloaded += operator for helios vector types were changed to return a reference to the object instead of void, which allows for chaining of operations.
- If a material was not specified in an OBJ file (Context::loadOBJ()), the default material was not being applied to the object and an error would be thrown.

## LiDAR
- References to laszip in CMakeLists.txt completely commented out for now, as this was causing build errors on some Windows systems.
- Check added to LiDARcloud::loadASCIIfile() to automatically compute hit direction if it is not specified in the ASCII file. Without this, an assertion error is thrown since v1.2.60.

*Boundary-Layer Conductance*
- Fixed UUID indexing error.

# [1.2.67] 2023-08-08

* Changed core/CMake_project.txt to set CMAKE_RUNTIME_OUTPUT_DIRECTORY and CMAKE_LIBRARY_OUTPUT_DIRECTORY variables, which seems to resolve some intermittent issues with not finding .dll locations on Windows.
* `<iomanip>` header added to helios_vector_types.h, as it can be needed in some cases.

## Aerial LiDAR
- Updated CMakeLists.txt to deprecate compute capability 3.5.

## Energy Balance
- Updated CMakeLists.txt to deprecate compute capability 3.5.
- Changed selfTest() back to non-static because it could cause issues running it outside of the class.

## LiDAR
- Updated CMakeLists.txt to deprecate compute capability 3.5.

## Voxel Intersection
- Updated CMakeLists.txt to deprecate compute capability 3.5.

## Photosynthesis
- Changed selfTest() back to non-static because it could cause issues running it outside of the class.

## Stomatal Conductance
- Changed selfTest() back to non-static because it could cause issues running it outside of the class.

# [1.2.66] 2023-08-03

## Context
- Method added to get the random number generator from the Context, such that it can be used by other plug-ins. This keeps the seed consistent across plugins.

## Visualizer
- Issue fixed that caused glfw3.dll to not be properly copied after build on Windows platforms.

# [1.2.65] 2023-07-25

## Context
- Added Context::loadTabularTimeseriesData() method to directly load a tabular text file containing weather data.
- Self-test added for Context::loadTabularTimeseriesData().
- Output streams to print a 'Date' or 'Time' vector modified to print leading zero for month, day, minute, and second.
- Added Date::incrementDay() method to date vector to increment date by one day.
- Added helios::separate_string_by_delimiter() function to separate a delimited string into a vector of strings.

## Radiation
- Upgrading to CUDA 12.0+ caused build errors. Users with GPU compute capability of 3.5 now need to enable the OPTIX_VERSION_LEGACY build option.

# [1.2.64] 2023-07-20

## Context
- Increment operator added for Helios vector types int2, int3, int4, vec2, vec3, vec4, and general improvements to helios_vector_types.h
- Overloaded versions of Context::overridePrimitiveTextureColor() and Context::usePrimitiveTextureColor() added to accept a vector of primitive UUIDs.
- Overloaded versions of Context::overrideObjectTextureColor() and Context::useObjectTextureColor() added to accept a vector of object IDs.

# [1.2.63] 2023-07-15

## Context
- Primitive transformation functions when called with a vector of UUIDs will now calculate the transformation matrix once, and apply it to all primitives for improved efficiency.
- Added primitive data processing methods Context::scalePrimitiveData(), Context::aggregatePrimitiveDataSum(), and Context::aggregatePrimitiveDataProduct().

## Stomatal Conductance
- printDefaultValueReport() method was added to print a summary of default input value usage to help with debugging.
- Very minor change to not get primitive data for photosynthesis or Gamma if not using a photosynthesis-based stomatal conductance model.
- Made selfTest() static so it can be called without declaring the StomatalConductanceModel class.

## Photosynthesis
- printDefaultValueReport() method was added to print a summary of default input value usage to help with debugging.
- Made selfTest() static so it can be called without declaring the PhotosynthesisModel class.

## Energy Balance
- There was an error in the documentation which said that twosided_flag=1 was for one-sided heat transfer and twosided_flag=2 for two-sided heat transfer. It should be twosided_flag=0 for one-sided heat transfer and twosided_flag=1 for two-sided heat transfer.
- The 'surface_humidity' input listed in the documentation was not actually implemented.
- A warning message is now issued if the boundary-layer conductance is calculated from the length/area of a primitive instead of an object.
- Made sure warning messages are disabled when disableMessages() is called.
- printDefaultValueReport() method was added to print a summary of default input value usage to help with debugging.
- Made selfTest() static so it can be called without declaring the EnergyBalanceModel class.

# [1.2.62] 2023-07-13

## Context
- Option added for Context::addDisk() and Context::addDiskObject() to specify disk subdivisions in the radial direction.

## Photosynthesis
- Boundary-layer conductance was not properly incorporated into CO2 diffusion equation.
- Default moisture conductance in the code did not match documentation.
- The photosynthesis model will now check for the primitive data "boundarylayer_conductance_out" to use for the boundary-layer conductance value. If the energy balance plug-in is being used to calculate the boundary-layer conductance, this optional output primitive data should be enabled so that it can be used by other plug-ins.

## Stomatal Conductance
- Factor converting boundary-layer conductance to heat to moisture changed from 0.97 to 1.08 to be consistent with energy balance plug-in.
- The stomatal conductance model will now check for the primitive data "boundarylayer_conductance_out" to use for the boundary-layer conductance value. If the energy balance plug-in is being used to calculate the boundary-layer conductance, this optional output primitive data should be enabled so that it can be used by other plug-ins.

## LiDAR
- Added overloaded version of calculateLeafAreaGPU_equal_weighting() that accepts a vector of G values. A separate LAD inversion will be performed for each G value, setting G in all voxels to this value.
- Modified the overloaded version of gapfillMisses to accept an additional argument, add_flags, which adds a flag as hitpoint data (0: original point, 1: gapfilled, 2: extrapolated at downward edge, 3: extrapolated at upward edge) - added checks to catch issue when one sweep of the LiDAR had zero points - added a check so that if gapfill_grid_only is true and the range is outside of the one provided in the XML file, the XML file range will be used - printed a little more info to screen about the extrapolation ranges and the input arguments.
- Added in overloaded version of triangulateHitPoints() that applies a scalar filter before triangulating.
- Implemented cropBeamToGridAngleRange() to reduce memory needed to process point clouds.

## Visualizer
- Added colorContextObjectsRandomly().

# [1.2.61] 2023-06-19

## Context
- Fixed Context::writeXML( const char*, std::vector<uint> ) method, which would write out primitives that were part of compound objects regardless of whether their UUID was specified in the input vector argument.
- Added Context::writeXML_byobjects() method to write geometry to XML based on a vector of compound object IDs.
- Made temporary fix to Context::writeXML() file to correct an issue where primitives part of a Tile were not loaded correctly if the Tile is complete. The fix was to write all primitives part of an object to XML regardless of whether the object is complete.

## LiDAR
- Added LiDARcloud::exportPointCloudPTX() method to export to the PTX file format.

## Canopy Generator
- Fixed error caused by canopy_rotation is not equal to zero in the SplitGrapevine canopy.
- Added a catch for when leaf_width = 0 in grapevine canopies, which would cause an infinite loop.

# [1.2.60] 2023-06-03

* Copyrights updated

## Context
- Compound objects no longer manage color in order to allow object primitives to have different colors.

## LiDAR
- Error corrected when writing synthetic point clouds that would incorrectly add a line carriage return after a point that was un-labeled.
- Numerical precision issues corrected in synthetic scans where hit points lying exactly on the seam where two primitives meet could randomly result in a miss.
- When calling LiDARcloud::syntheticScan() with record_misses=true now generates miss points for beams that do not intersect the voxel grid.
- The 'timestamp' field for synthetic scans was revised to be globally consistent for all pulses including misses.
- The 'intensity' field for synthetic scans was revised to have a value of 0 for misses (was previously an arbitrarily large number).

# [1.2.59] 2023-05-12

## Context
- Some efficiency improvements in Helios vector types.
- writeOBJ() updated to write optional .dat files to same directory that the .obj and .mtl files will be written.
- scaleObject() function was added to allow for scaling of compound objects after they have been created. As a result, scaling of objects is now done the same regardless of the object type.
- 'nullorigin' global variable created to avoid having to type out make_vec3(0,0,0).

## Solar Position
- Error corrected in calculation of diffuse fraction using Gueymard model (credit to Alejandra for finding this)
- Added function setSunDirection() to manually set the sun direction.

## Photosynthesis
- Error in documentation corrected that had column labels for photosynthesis model parameters swapped for theta and Rd.
- Optional output data for limitation state was outputting the wrong value.

# [1.2.58] 2023-03-14

## Context
- Context::copyObject() function did not copy object data. Function Context::copyObjectData() was added and is now called.
- When writing primitive data files from Context::writeOBJ() function, the .dat file would always be written to the build directory rather than to the same folder where the .obj and .mtl files should be written.
- There were cases in which objects read from file could end up with child primitives that had the wrong object ID.

## Canopy Generator
- Changing bean model to use Polymesh objects for leaves broke the model. Reverting back to triangle primitives for now.

*VoxelIntersection*
- Credit to Eric Kent for these updates
- redid UV interpolation code in slicePrimitive to fix bug occurring when x and y coordinates of a vertex were the same and pulled out into a separate function (interpolate_texture_UV_to_slice_point)
- changed some naming conventions for clarity inside slicePrimitive
- changed order of some if statements and removed some repetitive ones inside slicePrimitive
- fixed issue in slicePrimitive when slice points fell on primitive vertices for triangles. Note that it hasn't been fixed for patches yet.
- added check in slicePrimitive to make sure the sliced primitive normals match the original normal
- added check in slicePrimitive to make sure the sum of the sliced primitive surface areas match the original primitive surface area

## LiDAR
- Credit to Eric Kent for these updates
- added non-idealized intensity-based weighting to calculateLeafAreaGPU_synthetic
- added calculateLeafAreaGPU_equal_weighting that pulls out only the equal weighting method from the _synthetic version for use with actual LiDAR data
- fixed bug in calculateLeafAreaGPU_synthetic related to indexing when the first beam of a scan was a "miss"
- calculateLeafAreaGPU_synthetic can now print LAD and G in addition to P to console
- gapfillMisses now adds hitpoints directly to the point cloud and adds timestamp and target_index as data
- an overloaded version of gapfillMisses allows for extrapolation of only beams that intersect the axis-aligned bounding box of the voxel grid to save time and reduce unwanted gap filling

## Visualizer
- Bug fixed in Visualizer::clearGeometry() function, which was not completely clearing all geometric information.

# [1.2.57] 2023-02-23

## Context
- Some temporary fixes applied related to reading/writing of Tile Objects to XML. There are still issues when the tiles have been rotated about their normal axis that need to be resolved.

## Synthetic Annotation
- Error fixed that could cause a character buffer overflow for very long file paths. Strings are now used instead of character arrays, which allows for arbitrarily long paths.

## Energy Balance
- Documentation updated to clarify that primitive outgoing emission depends on whether the primitive is 'two-sided'

*Boundary-Layer Conductance*
- Minor errors corrected in documentation

# [1.2.56] 2023-01-18

## Context
- There were some minor memory leaks associated with the PNG texture/image reading/writing. These were generally very small leaks.

## Visualizer
- There were some minor memory leaks associated with the PNG texture/image reading/writing. These were generally very small leaks.

## Synthetic Annotation
- Visualizer geometry was being updated for every view when generating labels, which resulted in slow performance and building of large amounts of memory.

# [1.2.55] 2023-01-06

## General
- The CMakeLists.txt for tutorial1 was not updated to be consistent with all the rest.

## Context
- All declarations related to primitive, object, and global data were moved from core/src/Context.cpp to core/src/Context_data.cpp
- Parsing of XML files has been re-written to use functions from a new XMLparser class.
- Error fixed in "parse_[*]" functions that would cause an error if strings have whitespace.

## LiDAR
- LiDARcloud::addScan() now returns a uint corresponding to the scanID.
- Number of hit points in output message after synthetic scan did not match the actual number of hit points generated.
- Scan azimuth range is no longer truncated to be less than 2*pi (it will only issue a warning if >4*pi).

## Canopy Generator
- All primitives in the grapevine and bean models now belong to compound objects.

# [1.2.54] 2022-12-23

## General
- Added 'cmake_minimum_required' at the beginning of all project CMakeLists.txt files for all platforms, as well as 'project(helios)'.
- Suppressed many of the compiler warnings that occur on Windows.

## Context
- Fixed an error in Context::loadPLY() introduced in version 1.2.52 that caused PLY models to not be read correctly.

# [1.2.53] 2022-12-22

## General
- Added GitHub Actions workflows to automatically run utilities/run_samples.sh on push or pull requests.
- Fixed issue on Windows in core/lib/libpng/CMakeLists.txt file where it could not find the zlib dll.
- Fixed issue on Windows in project CMakeLists.txt files that would cause a build error because 'cmake_minimum_required' was not specified directly.
- Modified core/CMake_project.txt file to be sure that it puts .dll's in the lib directory and not in a sub-directory based on the build type
- utilities/run_samples.sh script modified such that it can take an argument '--visbuildonly' to skip runs for visualizer-based projects, and so that this script now works on Windows

## Context
- All Context functions/methods related to file I/O were moved from Context.cpp to a separate Context_fileIO.cpp file.
- String conversion when parsing text files has been improved to check for errors in the conversion using 'parse_[*]()' functions.

## LiDAR
- Documentation edited to correct minor error related to azimuth rotation reference coordinate system.

## Visualizer
- Modified CMakeLists.txt to only copy glfw3.dll file if it exists (Windows only).

## Weber-Penn Tree
- selfTest() routine modified to not build all trees at the same time in order to save memory.

# [1.2.52] 2022-12-12

## General
- Tutorial 2 and 5 were modified to be able to run as part of the standard set of tests in utilities/run_samples.sh
- The standard project CMakeLists.txt file has been changed to remove all non-user-defined code. Instead, this was moved to a separate file core/CMake_project.txt, which is reference from the project CMakeLists.txt file. Old project CMakeLists.txt files should still work.
- Sample project CMakeList.txt files updated to reflect new format.
- utilities/run_samples.sh script updated to be able to only run test cases that do not require a GPU

## Context
- Modifications made to core/CMakeLists.txt and core/lib/libpng/CMakeLists.txt to clean up dependent library build structure and avoid potential circular dependencies.
- Updated pugixml library to use snprintf instead of deprecated sprintf.
- Functions added to global.cpp to perform checking of string to value conversions (see parse_float(), parse_double(), parse_int(), parse_uint()).
- Optional arguments added to loadPLY() function to specify up-direction and to silence output messages.
- Overall cleaning up of loadPLY() code, including checks of file parsing.
- loadOBJ() now supports object groups in .obj files.
- Self-test for loadOBJ() added. This included adding a sample model file in core/lib/models. The core/CMakeLists.txt file was modified to copy this model into the project build directory.
- Functions added to filter primitives based on their primitive data values (see filterPrimitivesByData() functions).
- Added != operators for RGBcolor and RGBAcolor.

## Aerial LiDAR
- Error corrected in gridindex2ijk() function that would cause an error if the grid size in the x and y directions are not the same.

## LiDAR
- When a synthetic scan is being run, it now checks for primitive data "reflectivity_lidar" for calculation of the reflected intensity.
- Reading of point cloud input data files was moved to a separate function loadASCIIFile().
- Some overall cleaning up of LiDAR code.

## Visualizer
- Updated to use snprintf instead of deprecated sprintf.

## Radiation
- Overloaded version of setSourcePosition() added to accept a spherical coordinate instead of Cartesian vec3.

# [1.2.51] 2022-11-17

## PLY Models
- All chess piece models except King.ply deleted from Git repo. These were also removed from the samples/visualizer main.cpp file.

## Tutorials
- Tutorials #8, #10, and #11 added in samples/ folder and in documentation.

## Context
- calculatePrimitiveDataAreaWeightedSum() functions added.
- Modified Context::getPrimitiveBoundingBox() to be more robust when you only have 1 primitive in the UUID vector.
- Gave calls to 'fread' function in global.cpp a result assignment to get rid of compiler warnings.

## Energy Balance
- Error introduced in last version causing src/EnergyBalance.cu not to build.

*Aerial LiDAR, LiDAR, Energy Balance, Radiation, Voxel Intersection*
- Option in CMakeList.txt CUDA-based plug-ins added to build for GPU architectures of 3.5 or greater (--gpu-architecture=compute_35 -Wno-deprecated-gpu-targets).

## Radiation
- Fixed an issue with ray generation that caused self-test #8b to fail. This was causing radiative fluxes to be accumulated only in the first sub-patch of a tile object.

# [1.2.50] 2022-11-10

## Context
- Added check to primitive data calculation functions to make sure that primitives referenced in UUID vector exist.
- Added function to sum surface area of a set of UUIDs (see sumPrimitiveSurfaceArea()).
- Fixed issue with Context::writeOBJ() where it was not writing primitive data values to the optional *.dat file in the correct order.
- Context::writeOBJ() no longer writes "map_Ks" texture files.

## Radiation
- Print messages for iterative launches were not clearing the previous line. More spaces were added.

## Energy Balance
- Added option to set the number of transpiring primitive surfaces to account for the fact that you may have a two-sided primitive but with only one side transpiring.

## LiDAR
- Fixed error introduced in last commit in LiDAR.h causing build failure
- Modified xyzFilter() function to add option for filtering out points within the provided box
- Added overloaded xyzFilter() function that defaults to filtering out points outside of the provided box
- Fixed bug impacting the azimuthal angle range in syntheticScan() function

# [1.2.49] 2022-11-07

## Context
- Error corrected in Context::loadOBJ() that would cause geometry to not be loaded of (u,v) coordinates are not supplied.
- Error corrected in helios::getFileExtension() that would cause a crash if the file has no extension.
- Added helios::importVectorFromFile() function to read values from a text file into a 1D float vector.
- Added Context::calculatePrimitiveDataMean() functions to calculate average of primitive data values.
- Added Context::calculatePrimitiveDataAreaWeightedMean() functions to calculate area-weighted average of primitive data values.
- Added Context::calculatePrimitiveDataSum() functions to calculate sum of primitive data values.
- Changed all file extension checking to use new, more robust helios::getFileExtension() function.
- self-tests added for primitive data calculation functions and file extension parsing functions.
- Added overloaded version of Context::writeXML() that can export a subset of primitives based on a UUID vector.

## Energy Balance
- Added checks when loading primitive data to issue a warning if values are out of the expected range of possibilities.
- Fixed error in conversion factor between conductance of heat to vapor in air - changed from 0.97 to 1.08.
- Capability added to change the number of convective surfaces based on the value of primitive data ``twosided_flag".

## Canopy Generator
- Issue fixed in bean.cpp that could cause node positions of NaN if leaflet_length was too short.

## LiDAR
- Fixed bug in distanceFilter, reflectanceFilter, and scalarFilter, which caused them not to apply filtering.
- Added xyzFilter() function to filter out points outside of a specified bounding.

# [1.2.48] 2022-10-28

## LiDAR
- Building with liblas and laszip libraries disabled for now, as this seemed to cause build errors on some systems.

# [1.2.47] 2022-10-21

## Context
- Error fixed in loadXML() where patches that are members of a tile objects were added twice to the output UUID vector in some cases.
- Error fixed in loadXML() where the elevation angle of loaded tile objects was not correct.
- Error fixed in writeXML() where primitives that were members of "complete" tile objects were getting written to the XML file, which could cause the member patches to be created twice in loadXML().

## LiDAR, Aerial LiDAR, Energy Balance, Voxel Intersection, Radiation *
- Added explicit setting of CUDA compiler optimization flag for Debug/Release build types.

## Radiation
- Added check to addBand() function to prevent users from adding duplicate bands.
- For each ray launch 'batch', the previous batch output message will be cleared so it will not continue printing a new line for each batch launch.

## Energy Balance
- If no object length is specified via primitive data, the model will first check to see if the primitive is a member of an object, in which case it will use the object area to calculate the characteristic length for boundary-layer conductance calculations.

## Boundary-Layer Conductance
- If no object length is specified via primitive data, the model will first check to see if the primitive is a member of an object, in which case it will use the object area to calculate the characteristic length for boundary-layer conductance calculations.

## LiDAR
- Revised LiDAR self-test to use geometries read from file to achieve more consistent results.
- laszip and libLAS libraries are included in the repository, but are not yet used.

* Voxel Intersection *
- Minor changes to avoid using primitive pointers directly.
- Error fixed where sliced triangles that were previously members of a tile would retain the object ID of the previous tile (created triangles should not be a member of an object).

# [1.2.46] 2022-10-07

## Context
- All Compound Objects besides Tiles were not being properly read from XML files.
- There was an error in the Context::writeJPEG() file, which caused garbage pixel values to be written.
- Added explicit instantiation of template functions in global.cpp. Not having these could cause build errors with high compiler optimization enabled.

## Canopy Generator
- Updates to bean model to speed up generation time.

# [1.2.45] 2022-09-26

## Context
- If any primitives have (u,v) coordinates, writeOBJ() will now write 'dummy' (u,v)'s for primitives that are not UV mapped. This is apparently needed to correctly read the .obj file into Blender.
- writeOBJ() function was not working properly based on updates in v.1.2.44.
- Deblank function added for strings (previously was only for character arrays).

## Canopy Generator
- Draft model for common bean added. It is not documented yet, and bean pods are not yet supported.

# [1.2.44] 2022-09-16 ** revised 2022-09-23

**This commit originally pushed 2022-09-16 introduced an error that would cause build of the Context to fail on many systems. This commit was reverted and re-committed with a correction on 2022-09-23 *

## Context
- Added functions to read and write PNG images from the Context (see readPNG() and writePNG()).
- Added equality operators for int2, int3, int4, RGBcolor, and RGBAcolor
- Separate member functions added to compute solid fraction for Patches and Triangles.
- Update to loadXML() to make it output all added UUIDs for both individual primitives and primitives belonging to compound objects.
- If patches have "default" texture u,v coordinates that encompass the entire texture, the solid fraction will be looked up from the texture rather than re-calculating it.
- writeOBJ() function has been substantially re-written:
    + More efficient arrangement of materials to eliminate duplicate materials and frequent switching between materials.
    + Texture image files are all copied to a new directory and referenced in the .mtl file to make things more portable.
    + Filename function argument changed from const char* to strings.
    + 'map_d' property is only written for .png textures with transparency, otherwise this apparently causes a translucent appearance for solid textures.
- Added functions to read and write JPEG images (see readJPEG(), writeJPEG()).
- Added Primitive::setTextureUV() function.

## Radiation
- CMakeLists.txt file improved so that the *.ptx files will only be re-built if the source *.cu file is changed.

# [1.2.43] - 2022-09-07

## Context
- Overloaded loadOBJ() function added to scale the model in the x,y,z directions.
- Messages can now be disabled when loading OBJ files.
- Primitive solid area fraction is written and read from XML so that it doesn't need to be re-calculated when loading.
- Change made to Context::loadPLY() such that if a 'height' value of 0 is given, the model will not be scaled.
- An error was introduced in v1.2.41 associated with texture indexing/truncating.
- The member variable 'solid_fraction' was erroneously declared for Triangles, which was redundant and conflicting with the definition for Primitive.
- Added additional self-test case to test solid fraction for triangles.

## Energy Balance
- Check added to only add a radiation band if it has not already been added previously to avoid duplicates.

## Canopy Generator
- Functions to add individual plants now return the plant ID.
- Functions added to clean up deleted UUIDs.
- Issues were fixed with get[*]UUIDs() functions that would return UUIDs for deleted primitives in some cases.

# [1.2.42] - 2022-09-02

## Context
- Minor updates to helios_vector_types.h
- Bug fixed that would cause segmentation fault if texture (u,v) coordinates are out of bounds. These will now be truncated to [0,1]
- Change made to Context::loadOBJ() such that if a 'height' value of 0 is given, the model will not be scaled
- Overloaded versions of Context::loadOBJ() added to only write geometry for a subset of UUIDs, and to write a .dat file containing primitive data for Unity visualization tool
- Feature added to Context::writePrimitiveData() to allow for writing primitive UUID without explicitly creating primitive data for UUID

## LiDAR
- Bug fixed that caused triangle textures to be flipped about the y-axis in synthetic scans

# [1.2.41] - 2022-08-05

*Copyright updated to (C) 2016-2022 for all files
*Files in doc/ needed to build documentation have been added to the Git repository.

## Stomatal Conductance
- Default BMF model coefficients (almond) have been changed.
- Added Ball, Woodrow, Berry, Ball-Berry-Leuning, and Medlyn optimality-based stomatal conductance models.
- The vapor pressure deficit used in now calculated based on the leaf surface vapor pressure rather than the ambient vapor pressure.
- Self-test case has been added for all models.

## Photosynthesis
- Changed default parameters to match parameter set given in stomatalconductance plug-in.
- Added model parameters to documentation for various tree species.
- Added optional output primitive data for Gamma_CO2, which is the CO2 compensation point including dark respiration.
- Model coefficients can be specified differently for different primitives based on UUIDs.

## Weber-Penn Tree
- Wood textures are now packaged with the plug-in, so that references to textures from the visualizer plug-in could be removed (which caused failure if visualizer plug-in was not also built).

# [1.2.40] - 2022-07-25

## Context
- Error fixed that caused incorrect transparent texture mapping in the y-direction, which could result in incorrect areas when there are sub-patches/triangles or custom (u,v) coordinates.
- Changes related to deleting objects when all constituent primitives have been deleted in deletePrimitive, deleteObject, setTileObjectSubdivisionsCount, loadXML, and setPrimitiveParentObjectID.
- Added related self tests.

## Canopy Generator
- Fixed formatting error for documentation.
- Edited default parameter values to match documentation.

# [1.2.39] - 2022-07-19

🚨+ NEW PLUG-IN + 🚨
- First version of synthetic data annotation plug-in is now included.

## Canopy Generator
- Tomato canopy was missing from loadXML() function.

# [1.2.38] - 2022-06-20

## Canopy Generator
- Improvement to sorghum panicle shape
- Bug fixed in sorghum model that caused jagged leaf edge when subpatch resolution was changed

# [1.2.37] - 2022-05-27

## Context
- Building was failing on M1 Macs. A fix was implemented into the libpng CMakeLists.txt file.

## Photosynthesis
- Users can now optionally output 'Gamma' (CO2 compensation point) as primitive data.

## Canopy Generator
- First version of a sorghum model is now included. (credit to Ismael Mayanja)

# [1.2.36] - 2022-05-13

## Context
- Added numerous checks for texture image files to ensure they are either PNG or JPEG files.
- `loadPLY()` and `loadOBJ()` functions check to be sure the input files have the correct extensions.
- When loading compound objects using loadXML(), it will first look to see if there are any primitives in the file assigned to that object, and if so it will build the object based on those primitives. If no primitives are assigned to the object, it will build a fresh/complete object from scratch.
- Corrected an issue with cropDomain() functions to be consistent with new treatment of incomplete compound objects (i.e., primitives can be deleted from within objects).

## Visualizer
- Functions for reading PNG and JPEG files now check to ensure they have the correct file extension.

## Radiation
- Users can now set primitive data "twosided_flag" equal to 2 to make the primitive a one-sided "sensor" that does not attenuate or emit any radiation.

# [1.2.35] - 2022-04-29

## Context
- Added functions to calculate the axis-aligned bounding box for a primitive or group of primitives (see getPrimitiveBoundingBox()).
- Added functions to calculate the axis-aligned bounding box for a compound object or group of compound objects (see getObjectBoundingBox()).

# [1.2.34] - 2022-04-26

## Context
- Added warning messages to setTileObjectCount() and getTileObjectAreaRatio() related to incomplete objects, minor related documentation changes.
- Changed Tile::getVerticies so that a missing corner primitive doesn't break it.
- Added many functions to set/get object information without using pointers.

## Visualizer
- added Visualizer::colorContextPrimitivesRandomly to easily visualize object sub-primitives.

# [1.2.33] - 2022-04-11

## Context
- There was an error in OBJ texture writing that caused texture coordinates to be flipped about y-axis.
- There was an error in OBJ texture writing that gave invalid texture coordinates for patches.
- If a primitive that belongs to a compound object is deleted (via Context::deletePrimitive()), it will delete the primitive and remove its UUID from the list stored with the object. A function was added Context::areObjectPrimitivesComplete() that allows for querying of whether some primitives have been deleted from the object.

## Radiation
- Tile objects are now checked to see if any child primitives have been deleted. If so, it will treat it as individual primitives and ignore the fact that it is an object.

## Visualizer
- If a UUID for a primitive that does not exist was passed to the Visualizer, it would previously cause a segmentation fault.

# [1.2.32] - 2022-03-29

## Context
- Added functions to rotate a primitive and compound object about an arbitrary line not necessarily passing through the origin (see Context::rotatePrimitive() functions).
- Work started to eliminate the need for "getObjectPointer()" function. The following functions have been added so far: translateObject(), rotateObject(), getObjectType().
- The getPrimitiveCenter() function was added, which will now return the centroid of all primitive types.
- Function added to easily print information about a primitive for debugging purposes (see printPrimitiveInfo() function).

## Visualizer
- Visualizer now checks primitive data for infinity or NaN, which previously would cause an ambiguous error.

## Voxel Intersection
- Miscellaneous edits to slicePrimitive() function to improve stability and handle edge cases.

## LiDAR
- Certain architectures could cause an error related to the size of the GPU kernel launch for full-waveform simulations. This was fixed by reducing the launch dimension.

## Aerial LiDAR
- Certain architectures could cause an error related to the size of the GPU kernel launch for full-waveform simulations. This was fixed by reducing the launch dimension.

# [1.2.31] - 2022-03-08

## LiDAR
- Error corrected causing build failure on Windows systems.

# [1.2.30] - 2022-03-06

## Context
- Correction made for Cones in which color was not properly being set.
- Correction made for Cones in which reading from XML would incorrectly assign a texture file of "none" if no texture file was specified.
- Tube Objects now store the RGB color values for each node, and is properly written and read to/from XML files.
- If a primitive belonging to a compound object is deleted, now the object is deleted but all other primitives will still remain but not belong to any object.
- Functions added to get compound object primitive UUIDs directly from a context function without using pointers (credit to Eric Kent).
- Function added to filter compound objects based on an object data threshold (credit to Eric Kent).

## Visualizer
- When rendering with the visualizer, the window will now remain hidden until after the geometry is built. This should eliminate the 'window is not responding' warning message on some systems.

## Radiation
- Correction made to CLion Live Template when adding longwave band.
- Maximum number of rays in a launch reduced to 1024^3, which is a new (but undocumented) requirement in OptiX 6+.
- OptiX 6.5 libraries for Windows added to Git.
- Option added to allow switching between OptiX 5.1 and 6.5 depending on available system hardware.

## Stomatal Conductance
- Error corrected that could cause a segmentation fault when setting model coefficients based on a subset of UUIDs.
- Input parameters specified through primitive data are now checked to make sure they have the correct datatype (usually 'float').

## Energy Balance
- Input parameters specified through primitive data are now checked to make sure they have the correct datatype (usually 'float').

## Photosynthesis
- Input parameters specified through primitive data are now checked to make sure they have the correct datatype (usually 'float').

# [1.2.29] - 2022-01-30

## Context
- The normals were reversed for triangles at the top and bottom of spheres (sphere objects were already correct).
- Error was introduced in v1.2.27, which caused scaling of tile objects not to work.

## Canopy Generator
- Walnut, Tomato, and Strawberry models: if fruit_radius=0, don't add any fruit.
- Tomato textures were inadvertently removed from Git. They have been re-added.
- Definition of fruit_radius for walnut model was missing from documentation.

# [1.2.28] - 2022-01-13

## Visualizer
- Error corrected that could result in GLFW_INVALID_OPERATION error on Windows when the visualizer window is closed.
- The default filename when printWindow() is called with no arguments is not valid on Windows machines.

## Energy Balance
- Documentation updated to better clarify the meaning of the "moisture conductance".

# [1.2.27] - 2022-01-07

## Context
- Functions to get pointers to primitives (getPrimitivePointer(), getPatchPointer(), getTrianglePointer(), getVoxelPointer()) have been deprecated and removed from the documentation, and will be removed in a future version. Replace primitive-specific functions with direct calls from the Context (e.g., instead of context.getPrimitivePointer(UUID)->getArea() use context.getPrimitiveArea(UUID)).
- std::cout support added for Helios vector types (credit to jannessm).
- Function writePrimitiveData() added to make writing of primitive data to ASCII text file easier.
- getPrimitiveSolidFraction() function added.
- isPrimitiveTextureOverridden() function added.
- selfTest() function was getting very long, so it was moved to its own file (selfTest.cpp).
- Correction was made to loadXML() to correct an error occurring when object primitives had multiple primitive data fields.

## Visualizer
- Minor edits to Visualizer based on clangtidy suggestions.
- Updates to remove usage of getPrimitivePointer(), getPatchPointer(), getTrianglePointer(), getVoxelPointer().

*LiDAR, Aerial LiDAR, Boundary-Layer Conductance, Energy Balance, Radiation, and Voxel Intersection*
- Updates to remove usage of getPrimitivePointer(), getPatchPointer(), getTrianglePointer(), getVoxelPointer().

# [1.2.26] - 2021-12-31

* Documentation "Dependent Software" updated for CLion 2021.3
* Utah teapot PLY model added *
* CLion Live Templates for Helios added (see utilities/CLion_Helios_settings.zip) *

## Context
- Previous implementation of loadXML for objects was not correct, and led to object primitives not being properly transformed.
- flatten() function added for 4D vectors.
- flatten() functions re-written to improve efficiency.
- Tile::setTileObjectAreaRatio() and Tile::getTileObjectAreaRatio() functions added (credit to Eric Kent).
- Tile::setTileObjectSubdivisionCount() function added to easily change the tile sub-patch resolution (credit to Eric Kent).
- Additional selfTest() added for Tile Objects (credit to Eric Kent).
- getObjectCount() function added.

## Visualizer
- Default light direction changed to give a reasonable value.

# [1.2.25] - 2021-12-15

## Context
- Added getter functions related to primitive texture properties: getPrimitiveTextureSize(), primitiveTextureHasTransparencyChannel(), getPrimitiveTextureTransparencyData()

## Radiation
- Fixed issues in v1.2.24 related to textures.
- Some updates made to avoid use of getPrimitivePointer().

## LiDAR
- Fixed issues in v1.2.24 related to textures.
- Some updates made to avoid use of getPrimitivePointer().

## Aerial LiDAR
- Fixed issues in v1.2.24 related to textures.
- Some updates made to avoid use of getPrimitivePointer().

# [1.2.24] - 2021-12-14

## Context
- interp1 function added for linear interpolation of a vector of vec2's
- Explicit definition of 'blend' function was missing in global.h
- Compound Object functions getRGBColor() and getRGBAColor() were changed to getColorRGB() and getColorRGBA() to be consistent with how things are done for primitives.
- Compound Object functions hasTexture() and getTextureFile() added.
- cropDomain*() functions updated to also delete objects when cropping.
- loadXML() and writeXML() updated for compound objects.
- Handling of textures within the Context backend re-worked to avoid storing pointers to textures.
- CompoundObject::setPrimitiveUUIDs() function added to allow for updating of object child UUIDs.
- setSubdivisionCount() functions added for all compound object types to allow for updating of subdivisions.

## Canopy Generator
- Tomato and strawberry models updated to properly store element UUIDs.

## Visualizer
- Version of write_JPEG_file() function added to write JPEG image based on pixel data instead of visualizer window.

## Radiation
- "--use_fast_math" flag was removed in a previous version, but it has been re-added as this caused issues on some systems.

# [1.2.23] - 2021-11-28

*Documentation added for set-up on Windows systems.

## Context
- Include file in core/include/pugixml.h changed from <cstring> to <string>, which could cause build issues on some systems.
- Issues with inconsistent treatment of (u,v) texture coordinates corrected.
- Added "nullrotation" global variable to avoid having to type out make_SphericalCoord(0,0).

# [1.2.22] - 2021-11-19

* Helper functions added to global.cpp to calculate median and standard deviation of float values in a vector.

* Standard project CMakeLists.txt updated to v1.6 to correct potential build issues on certain systems.

# [1.2.21] - 2021-11-1

* utilities/create_project.sh script changed to not put 'void' in main function argument, and to not include Context.h header if a plug-in is used.

## Context
- Build directory for samples/context_selftest was accidentally deleted from the git repository
- Timer was broken, and would not print the elapsed time properly.
- Added global function to apply Newton-Raphson method to find the zero of a function (see fzero).

## Photosynthesis
- Improved selfTest() to actually check against known result.
- Farquhar model now solved using fzero function (see above).

## Stomatal Conductance
- New stomatal conductance model has been added, but is still in testing phase and thus has not been added to the documentation.

## Canopy Generator
- Now uses fzero function (see above) for leaf angle distribution sampling.
- Added option to create primitive data labels for each element type (VSP canopy only for now).
- General cleaning up of the code based on clang-tidy suggestions.

## Visualizer
- Error corrected that could cause visualizer to fail if not coloring primitives by data.

# [1.2.20] - 2021-10-19

* Further improvements for Windows support - all plug-ins should now work. Continued testing needed..
* Helios project CMakeLists.txt updated to version 1.5, which has updates for Windows support

## Context
- There was an error in which two of the arguments for one overloaded version of addTileObject() were reversed.

## Visualizer
- Stability improvements for cases in which Visualizer functions are called out of order. For example, previously calling colorContextPrimitivesByData() before buildContextGeometry() would likely result in a runtime error.
- Check added to colorbar initializer to ensure that the minimum colorbar value is less than the maximum value.

## Radiation
- 'to_be_scattered' variable was not initialized, which could cause an error on some platforms.
- Type of size argument to function rtGetBufferSize1D() changed to RTsize to avoid possible compile errors on some platforms.
- Definition of M_PI and uint added to RayTracing.cu.h file, which were not defined when using MSVC compiler.
- Explicit type conversion added to argument of pow() function in rayHit.cu, which caused and error when using MSVC compiler.
- Some unneeded OptiX .so library files were deleted for Linux to speed up Git code clones and checkouts.
- OptiX library files added for Windows.

## LiDAR
- Fix to selfTest() in which a variable was uninitialized, which could cause memory errors.

## Weber Penn Tree
- Fix that caused build failure on Windows

# [1.2.19] - 2021-10-14

* All projects in the samples/ directory have been moved to Helios CMakeLists.txt version 1.4, which includes Windows support and avoids the *_exe build target issue in CLion.
* Working on Windows/PC support: Several changes have been made to support PC, which will be tested and eventually released in v1.3 when it appears stable.

## Context
- Many changes in the core/ files to clean up the code based on clang-tidy suggestions
- Removed strdup function in favor of strcpy function in global.cpp, because strdup could cause problems on some architectures
- Added define of M_PI in global.h in case it is not defined on some architectures

## LiDAR
- Checks were added to addScan() function to avoid specifying invalid scan angle ranges.

# [1.2.18] - 2021-09-19

- The project creation script (utilities/create_project.sh), and default project CMakeLists.txt file (version 1.4), has been modified to make the executable name the same as the build target. This makes using Helios with IDEs easier.

## Context
- The functions getGlobalDataType() and getGlobalDataSize() were declared but never implemented.
- The functions string2int2, string2vec2, etc. have been updated to be more robust by using the stoi() and stof() functions to convert parsed strings into values.

## Canopy Generator
- Ability to generate the other canopy types from XML file has been implemented. Credit to Dario Guevara for finishing these.

## LiDAR
- Change made to synthetic waveform data generation to improve delineation of adjacent hit points.

# [1.2.17] - 2021-09-15

## Canopy Generator
- Visual improvements to VSP grapevine canopy.

## Visualizer
- If buildContextGeometry() is called and there is no geometry in the Context, it could mess with the camera view. This behavior was changed to simply skip the function call if there is no geometry to build.
- A version of plotUpdate() has been added to not open the graphics window.

# [1.2.16] - 2021-09-07

## Context
- Header file for pugi XML library (pugixml.hpp) was moved to global.h (was previously just included in Context.cpp).
- Functions added to read and convert a value from a pugi XML node (see, e.g., XMLloadfloat, XMLloadvec3, etc.)
- string2vec4 and string2int4 functions added in global.cpp

## Canopy Generator
- loadXML() function added to allow for setting of canopy geometry parameters from an XML file. Currently, this is only implemented for the homogeneous and VSP grapevine canopies.

## LiDAR
- calculateSyntheticGtheta() and calculateSyntheticLeafArea() functions now outputs the synthetic G(theta) values as a vector and writes primitive data rather than writing them to file.
- Function added to add a grid programmatically rather than just reading from an XML file (see addGrid()).
- Function added to add a wireframe of the grid to the visualizer (see addGridWireframeToVisualizer())
- Rays for synthetic full-waveform beams are now sampled according to a radial Gaussian distribution, rather than uniformly across the beam diameter. This is more consistent with the radial distribution of a real LiDAR beam.
- The syntheticScan() function no longer takes an XML file as an argument, but rather the parameters of the scan are now set using the normal loadXML() function.
- Option added to synthetic scans to record "miss" points.
- calculateLeafAreaGPU_synthetic() function added to allow for more in-depth analysis of synthetic LiDAR data processing.
- Hit points can be labeled according to primitive data 'object_label'
- exportPointCloud() function was upgraded to allow more control over the format using the <ASCII_format> tag in XML file.

# [1.2.15] - 2021-07-28
## Context
- Errror in copyPrimitive() function was fixed in which the primitive parent object ID, primitive texture color override, and object transformation matrix were not copied.
- Fixed issue with tubes, cones, and voxels in which the radii/size/center may have been incorrect if a rotation was applied.

## Visualizer
- There were some potential issues with aliasing_samples set to 0 or 1 on Linux systems that would still do multisampling. A fix for this was implemented.
- There was an error when using colorPrimitivesByObjectData() when the object data was not of type float.

## Voxel Intersection
- Bug fixes and corrections for cases where primitives lie on corners or exactly on the edges of voxels.
- Overloaded version of approxSame() function added for vec3's.
- Two new self-tests added.

# [1.2.14] - 2021-07-21

## Radiation
- Correction in the normalization of anisotropic diffuse distribution. For a horizontal, unobstructed patch, it should always give a normalized diffuse flux of 1 regardless of the value of K.

## Canopy Generator
- The 'spherical crowns' canopy has been generalized to include ellipsoidal crowns with different principal radii.

## Visualizer
- There is apparently an issue with the printWindow() function on Linux that causes a segmentation fault. A work-around has been implemented to remove the window "decorations", which seems to fix the problem. A new overloaded constructor has been added to allow for disabling of the window decorations. When a fix for the issue is eventually found, this constructor will likely be removed.

# [1.2.13] - 2021-07-13

## Context
- There was an error in the vecmult function, causing incorrect values.
- There were errors with the getSize() functions for sphere, box, and disk compound objects that caused them to return incorrect values when rotation was applied.
*Credit to Eric Kent for implementing the updates below
- Order of (u,v) texture coordinates for patches changed to be consistent with documentation.
- Function added to copy all primitive data from one primitive to another (see copyPrimitiveData()).
- Changed the way solid fraction was calculated for triangles so that the order of vertices doesn't matter - otherwise solid fraction would get set to zero erroneously for some triangles because the vertices were not always specified in a counterclockwise direction.
- Function added to get the solid fraction of a texture masked triangle (see Triangle::getSolidFraction()).
- Overloaded function to crop the domain based on a subset of UUIDs (see cropDomain()).
- Operators added for to test whether vec2, vec3, and vec4 vectors are equal.

## Radiation
- Anisotropic diffuse radiation capability was added (see setDiffuseRadiationExtinctionCoeff()).

## Voxel Intersection
*Credit to Eric Kent for implementing these updates
- Numerous functions added to slice primitives into two sub-elements when they land on the edge of a voxel. This is useful for calculating primitive area within a voxel when the primitives intersect the walls of the voxel.

## Canopy Generator
*Credit to Eric Kent for implementing these updates
- Option added for homogeneous canopy to change behavior related to the buffer on the edge of the domain to ensure leaves are completely inside the specified canopy volume.

# [1.2.12] - 2021-06-30

## Canopy Generator
- The file walnut.cpp was not added to the repository, so it has been missing for the past two versions.

## Radiation
- There was an error in the selfTest() function, causing the compile to fail.

# [1.2.11] - 2021-06-30

## Context
- Documentation added for Compound Objects

## Radiation
- Radiation model adapted to more efficiently handle sub-divided patches via Tile Objects. When tile objects are used to represent sub-divided patches, there is now a dramatic reduction in the amount of GPU memory used, and ray-tracing computations are more efficient.

# [1.2.10] - 2021-06-21

## Visualizer
- An error was corrected that caused shadows to not be rendered when using plotUpdate().

## Canopy Generator
- Walnut tree model added with documentation.

## Stomatal Conductance
- There was not actually an error with the units of Em - they were changed back as before.

# [1.2.9] - 2021-06-17

## Context
- Fix to cone objects to use more stable acos_safe() function.
- Error corrected with Tube Objects that caused translation to be applied twice.
- The warning was removed when calling Primitive::setColor() or Primitive::overrideTextureColor() for primitives part of an object. This was removed because a warning would be issued whenever changing the color or texture override from an object.

## Radiation
- An error was fixed that would apparently cause rays to intersect the primitive from which they were launched in some instances.
- There seemed to be a problem when rays would intersect the periodic boundaries 10 or more times, which would cause a large amount of energy to accumulate in the first primitive added to the Context. This may have been associated with an inherent recursion depth limit in OptiX. The maxumum ray recursion depth was limited to 9, which appeared to fix the problem.

## Energy Balance
- A variable associated with the net radiation was not explicitly initiallized to 0, which could cause anomalous behavior.

## Weber-Penn Tree
- Checks were added to throw an error if UUIDs are requested for a tree ID that does not exist.

## Visualizer
- addCoordinateAxes() function was added to label coordinate axes (credit to Eric Kent).
- Added capability to disable messaged to the command line (see disableMessages(), enableMessages())
- Added capability to color context primitives based on compound object data (see colorContextPrimitivesByObjectData())

## Canopy Generator
- Functions added to get UUIDs for all primitives of a given type (see getLeafUUIDs(), getTrunkUUIDs(), getBranchUUIDs(), getFruitUUIDs()).

## Stomatal Conductance
- There was a correction to the units of Em in the documentation, which should be mol/m^2/s.

# [1.2.8] - 2021-04-26

## Context
- Added texture mapping for spheres and sphere compound objects.
- Added "Cone" compound object and self-test.

# [1.2.7] - 2021-04-09

+++++ PLUG-IN RELEASE ++++++
- Boundary-Layer Conductance Model: The Boundary-Layer Conductance plug-in provides several models to calculate the primitive boundary-layer conductance. Currently, 4 models are available, and more will be added periodically.
- Added selftest in samples directory.
- Added selftest to utilities/run_samples.sh script.

## Context
- Issues corrected with transformations and compound objects, where things like the whole-object size, nodes, etc. were not being transformed.
- Functions added to get the whole-object center position of compound objects Tiles, Spheres, Boxes, and Disks.

## Energy Balance
- Minor modification to avoid getting wind speed or object length if boundary-layer conductance is specified through primitive data.

# [1.2.6] - 2021-03-02

## Context
- Improvements made to writeOBJ() function for cases with multiple materials (acknowledgement to Clark Zha)
- Capability to set/get compound object data. This allows data to be associated with a given compound object, similar to how primitive data is associated with a given primitive.
- Added selfTest() routines for testing compound object data functions.

## Solar Position Model
- Functions were added to calculate just the PAR or NIR component of incoming solar radiation (see getSolarFluxPAR() and getSolarFluxNIR()).

## Visualizer
- The default camera view calculation was improved to make a better guess of where to put the camera.
- An error was corrected that would cause the camera settings to be overwritten if buildContextGeometry() was called after setCameraPosition().

## Canopy Generator
- Added initial draft of strawberry model and documentation.

*Radiation, LiDAR, AerialLiDAR, Energy Balance, Voxel Intersection*
- Architecture-specific CUDA compiler flags were removed from CMakeLists.txt file, which could cause build failure depending on architecture.
- Upgraded OptiX to version 5.1.0.

## LiDAR
- Overloaded version of loadXML() function added that can allow for loading details of the grid only.

# [1.2.5] - 2021-01-20

## Context
- Updating to latest LLMV compiler on Mac now causes build of ZLIB to fail due to the 'LSEEK' function. Adding the header "#include <unistd.h>" to the file gzguts.h solved this problem.
- On Mac, ZLIB was giving a compiler warning related to shifting a negative signed value. This was corrected by changing line 1507 of inflate.c to -(1L<<16)

## Visualizer
- setColorbarFontsize() function was not properly setting the font size.
- The problem with the image only filling 1/4 of the window on Mac Retina displays has finally been fixed!
- New way of throwing errors for improved debugging was added to Visualizer.

## Canopy Generator
- The user can now set the leaf angle distribution for homogeneous and spherical crowns canopies.
- There was an error in the homogeneous and spherical crowns canopies where the specified leaf area index or leaf area density would not be correct if leaves had a transparency mask.

## Radiation
- Function created to add sun sphere radiation source with default sun direction (see addSunSphereRadiationSource( void ) ).

# [1.2.4] - 2020-12-10

## Context
- Error handling has been improved. Errors in the Context no longer call "exit(EXIT_FAILURE)", but rather call "throw(1)". This allows for catching of errors in a debugger to provide a stack trace and line numbers for the errors. Future releases will throw more specific and informative error codes, but for now "1" is always thrown.

## Visualizer
- An error was corrected related to window sizing on a Mac, which could result in a segmentation faullt.

# [1.2.3] - 2020-12-02

## Context
- Function was added to get the normal vector (getNormal()) of a compound tile object.

## Canopy Generator
- The canopy generator now uses compound tile objects for leaves.
- Leaves are now created by copying a prototype element, which greatly improves efficiency when building in the case that leaves are transparency masked.
- There was an error in the spherical crowns canopy causing the leaf angle distribution to be non-spherical.
- There was an error in the "split" vineyard canopy in which the UUIDs for cross-arms were not being stored.

## Weber Penn Tree
- Leaves are now represented by compound tile objects.

# [1.2.2] - 2020-11-25

## Canopy Generator
- An initial tomato model was added to the canopy generator in v1.2.1, but the file src/tomato.cpp was not added to the git repository, which will cause an error while building the canopy generator.

# [1.2.1] - 2020-11-18

## Context
- addTile() function will automatically delete sub-patches with zero solid area due to transparency mask.
- An error was corrected in the getVertices() function for a Tile object.

## Canopy Generator
- Fixed issue in which seeding the random generator still resulted in inconsistent random generaton of the grape clusters.
- Fixed issue with "Split" vineyard canopy that resulted in odd behavior if the canopy was rotated.

## Visualizer
- The size/with of pixels is now actually set when passed as an argument to addPoint(). However, one limitation is that the size of points is constant within a scene and set based on the last value passed to addPoint(). Hopefully a future release will allow for variable point size within a scene.

## Energy Balance
- There was a discrepancy between the documentation and source code behavior for setting the storage heat flux, which has been made consistent.

## LiDAR
- Fixed an error that could cause out of bounds indexing if primitives have been deleted from the Context.

## Aerial LiDAR
- Fixed an error that could cause out of bounds indexing if primitives have been deleted from the Context.

# [1.2.0] - 2020-09-11

+++++ NEW FEATURE ++++++
- Compound Objects: Functionality to group primitives into compound object has been added (tiles, spheres, tubes, boxes, disks). When a compound object is added, information about the object as a whole is retained, rather than just adding each primitive separately. For example, when a tile object is added (see Context::addTileObject() function), the original dimension of the tile and subdivision resolution can be later queried. The current implementation is an initial draft with further development needed. It is not yet documented in the User's Guide.

+++++ PLUG-IN RELEASE ++++++
- Canopy Generator: The Canopy Generator plug-in has been tested by several users, and appears to be relatively stable. The base functionality has been implemented, and documentation is relatively thorough.

## Context
- Function added to add a "default" patch to the Context (see Context::addPatch( void ))
- Function added to clear the primitive data for a given primitive (see Primitive::clearPrimitiveData() and Context::clearPrimitiveData()).
- Error corrected in which Triangle::getVertices() returned a 4-element vector, with the last element equal to (0,0,0).
- deletePrimitive() function now clears primitive data for the primitive(s) to free up the memory.
- Copying a primitive now also copies the primitive data for that primitive.

## Energy Balance
- Error in selfTest() causing failure of Case #5 (actual source code was fine).

## Canopy Generator
- samples/canopygenerator_selftest had not been added to git control, and thus was missing in the repository.
- Added capability to change fruit color.
- Added capability to change the number of triangles used to make fruit spheres.

## Radiation
- CMakeLists.txt modified to be more robust - it was possible if there was an erroneous file in the src/ directory with a .cu extension, CMake would try to build it and fail.

## Visualizer
- Upgraded GLEW library to v2.2.0
- Upgraded GLFW library to v3.3.2
- Fixed issue in which writing an image to file (printWindow()) would render a blank image.

# [1.1.7] - 2020-08-24

## Context
- Functions added to crop the domain based on some axis-aligned bounding box. This is especially helpful when using periodic boundaries with the radiation model to delete any primitives that may accidentally lie beyond the ground surface.

## Canopy Generator
- canopygenerator_selftest case added to 'samples' directory, and is now included in the run_samples.sh script.
- Added variable for grapevine canopies to change the color of the grapes.
- Corrected error in getBranchUUIDs(), getLeafUUIDs(), and getFruitUUIDs(), which could incorrectly throw an error if a trunk does not exist.
- If primitives created by CanopyGenerator are deleted from the context, their UUIDs will now not be returned by getTrunkUUIDs(), getBranchUUIDs(), getLeafUUIDs(), getFruitUUIDs(), and getAllUUIDs() functions.

*Energy Balance Model*
- Documentation added for unsteady energy balance model.
- Input primitive data for unsteady energy balance model changed. Users now specify the object heat capacity instead of the object heat capacity.

# [1.1.6] - 2020-08-19

## Context
- Overloaded functions added to set primitive data based on a 2D or 3D vector of UUIDs (see setPrimitiveData() functions).
- If a patch is created with size of 0, an explicit error message is thrown rather than triggering an ambiguous "assert".
- Functions added to flatten a 2D or 3D vector into a 1D vector (see "flatten" function).

## Weber-Penn Tree
- Issue with leaf rotations from v1.1.5 was not completed fixed, but appears to be working now.

## Radiation
- If the user mistakenly sets emissivity<1 but keeps scattering iterations at 0, the model would not satisfy the second law of thermodynamics because there would be missing energy. This has been changed such that the model will default to emisssivity=1 if scattering iterations is 0.
- If the user sets emissivity<1 but keeps the default reflectivity and transmissivity for the band, it is now automatically assumed that reflectivity=1-emissivity and transmissivity=0.

## Visualizer
- Issue fixed in which there could be white "speckles" on the edges of texture-mappped primitives with transparency.

## Canopy Generator
- Function added to get UUIDs for ground primitives.
- Error in grapevine geometries corrected that caused the radius of the end of each shoot to be very large.
- Default shoot radius changed for grapevine plants.

# [1.1.5] - 2020-08-07

🚨+ NEW PLUG-IN + 🚨
- Canopy Generator: Initial testing version of Canopy Generator plug-in added.

## LiDAR
- Files were not properly copied to allow running the selfTest() function from a directory other than samples/lidar_selftest. You should now be able to run the selfTest() from any directory in which the lidar plug-in is built.
- Error corrected in which sine weighting of G(theta) in calculateLeafAreaGPU() was not performed correctly.

## Radiation
- There was a problem with the periodic boundary condition with diffuse radiation that could cause unexpected results. This was due to rare instances when a ray would hit the periodic boundaries many times and apparently cause a stack overflow (although no error is actually thrown). This was corrected by limiting the maximum number of times a ray could hit the periodic boundary.

## Photosynthesis
- Error corrected in FvCB photosynthesis model solution.

## Visualizer
- Helios watermark corrected to scale properly as aspect ratio of visualizer window is changed.

## Weber-Penn Tree
- Issue corrected in which leaves not positioned correctly with respect to parent branch.

# [1.1.4] - 2020-06-18

## Aerial LiDAR
- Functions added to get the beam mean free path and numerator and denominator of the probability of interception calculated in calculateLeafAreaGPU(). See functions getCellTransmissionProbability() and getCellRbar().

# [1.1.3] - 2020-06-16

## Context
- Further problems with patch texturing corrected. A lingering error was causing patches with custom (u,v) coordinates to have zero surface area. This was likely introduced in v1.1.0 in correcting a similar error with triangles.

## LiDAR
- For full-waveform scans, leaf area calculations now use equal weighting of hit points.
- Function added to gap fill missing scan points due to "sky" hit points (see function gapfillMisses()). This function is only incorporated within the "testing" leaf area calculation function calculateLeafAreaGPU_testing().

## Aerial LiDAR
- Aerial LiDAR sample was not compiling because of an error in the CMakeLists.txt file.

# [1.1.2] - 2020-04-14

## Radiation
- Periodic boundary condition added. See function RadiationModel::enforcePeriodicBoundary().

## Aerial LiDAR
- Documentation page added, but still under construction.

# [1.1.1] - 2020-04-10

## Visualizer
- Correction was not picked up in previous version that caused Helios watermark to be flipped.

# [1.1.0] - 2020-02-07

🚨+ NEW PLUG-IN + 🚨
- Aerial LiDAR was separated from the terrestrial LiDAR plug-in and moved to its own plug-in.

## Context
- Error corrected in which textures became flipped about x- and y-axes.
- Voxels can now be texture-mapped.
- Error corrected in which the area of texture-mapped triangles could potentially be calculated incorrectly.

## Visualizer
- Error corrected in which textures became flipped about x- and y-axes.
- Visualization of voxels was temporarily disabled due to an error, which has been fixed.

## LiDAR
- Stability improvements for terrestrial LiDAR leaf reconstruction.
- Added capability to perform synthetic scans of texture-mapped patches and triangles.

## Photosynthesis
- Optional outputs added to allow writing C_i and photosynthesis limitation state to primitive data.
- An error was corrected that resulted in no response of Vc,max to temperature variation.

## Radiation
-Error corrected in which textures became flipped about x- and y-axes.

## Energy Balance
- Capability added to solve unsteady energy balance equation with heat storage.

# [1.0.18] - 2019-11-14

## Context
- addBox() functions added to allow for texture mapping of boxes.
- useTextureColor() function added, which can be used to reverse a previous call to overrideTextureColor().

## Radiation
- Previously, the maximum total number of rays for a scene could not exceed ~50 billion, otherwise the radiation model would not actually launch any rays. If a ray launch exceeds 50 billion rays, the launch is now segmented into multiple launches to avoid this problem.
- There was some inconsistency between references for the "twosided flag" primitive data, where in some instances the primitive data 'twosided-flag' was referenced or 'twosided_flag' in others. It is now always 'twosided_flag'.

## Weber-Penn Tree
- Added selfTest() function, which builds all trees in the default library.
- Option to manually seed the random number generator for reproducable trees.

## Visualizer
- Stability improvements.

# [1.0.17] - 2019-11-08

## Context
- "Swizzle" capability for vec3 removed.
- Error corrected in getDomainBoundingBox() that could cause an error if primitives are deleted from the Context.

## Weber Penn Tree
- Re-implemented leaf sub-patch tiling to be much faster.

## LiDAR
- Re-implemented leaf sub-patch tiling to be much faster.

# [1.0.16] - 2019-11-07

## Context
- Primitives with a texture can now be colored based on the R-G-B color set in the Context, but have its shape masked using the transparency channel of the texture. This is accomplished with the new Context::overrideTextureColor() function.
- Functions added to calculate bounding box (getDomainBoundingBox()) or bounding sphere (getDomainBoundingSphere()) of a subset of primitives given a vector of their UUIDs.

## Visualizer
- Minor bug fixed that would not update colorbar ticks if buildContextGeometry() was never called.
- Performance enhancements when rendering a subset of primitives based on a UUID vector.

## Weber-Penn Tree
- Leaf UUIDs were not properly assigned when leaves are segmented with sub-patches.

## LiDAR
- First attempt to add several new features to aerial LiDAR data processing:
	+ Use RANSAC to determine the ground height and effective canopy height
	+ Calculate maximum canopy height
	+ Shift grid in vertical direction to line up with ground (see alignGridToGround() funciton)
	+ selfTest() case to check these calculations
- Added option to addLeafReconstructionToContext() to all for sub-patch distretization (tile) of leaves.
- If the total number of grid cells (aerial LiDAR) was larger than 2,097,120 then leaf area calculation would error out without any useful error message. A catch for this has been implemented.

# [1.0.15] - 2019-10-04

## Context
- Minor changes to standard CMakeLists.txt file to allow for custom CXX compiler flags.

## Radiation Model
- Freeing GPU memory was previously accomplished via the finalize() function. Failing to call the finalize() function, say inside a loop, results in a GPU memory leak. This function has been removed, and now GPU memory is automatically done in the RadiationModel class destructor.
- selfTest() cases added for an enclosure (furnace) filled with a non-scattering participating medium, and infinite parallel plates filled with a purely scattering participating medium.

## Visualizer
- Very minor change to the command-line output messages (easier to read).

## Weber Penn Tree
- Option to set the the branch, trunk, and leaf subdivision resolutions (see functions setBranchSegmentResolution(), setTrunkSegmentResolution(), and setLeafSubdivisions()).
- Option to dynamically modify the architectural parameters for a tree in the library (see functions getTreeParameters() and setTreeParameters()).

# [1.0.14] - 2019-09-14

## Context
- Minor change to randu() functions for case when the minimum range and maximum range arguments are equal.
- calculateTriangleArea() function added to calculate area of a triangle given its three vertices (in global.h/global.cpp).
- Copying texture-mapped triangles is much faster (similar implementation as for patches added.
- Functions added to translate, rotate, and scale primitives or groups of primitives directly from the Context without having to get their individual pointers (see translatePrimitive(), rotatePrimitive(), scalePrimitive()).

## Radiation Model
- Calculations for diffuse radiation in a canopy were not correct, causing the flux on leaves to be under predicted (but the flux reaching the ground was correct).
- Self-tests added based on a homogeneous "canopy" of patches and comparing against the exact Beer's law solution for collimated and diffuse radiation.

*Energy Balance Model*
- Some changes were needed based on the above changes to the radiation model.
- Functions added to disable or enable command-line output messages.

## Visualizer
- Error corrected to function colorContextPrimitivesByData() with a UUID vector argument, which did not properly separate primitives by UUID.

# [1.0.13] - 2019-08-09

## Context
- Error corrected causing incorrect rotation of tile sub-patches.
- Additional selfTest() cases added for rotated and texture-masked tiles.

# [1.0.12] - 2019-08-08

## Context
- Adding texture-masked tiles with a transparency channel was previously excessively slow. A new implementation was added such that there is no slow-down when texturing a tile.

## Radiation
- Error fixed that caused errors in absorbed radiation when the scence contains two different texture masks of different size.

## LiDAR
- Stability improvements.

# [1.0.11] - 2019-07-24

## Context
- Error fixed with texture mapping of tiles.

## Radiation
- Error fixed that could cause an infinite loop in certain cases where the primitive has a texture mask.

# [1.0.10] - 2019-05-30

## Context
- Error fixed when calling addTile() with a non-zero spherical rotation.

## LiDAR
- Certain compiler versions would cause a compiler error with the 'fmin' function, which has been corrected.

# [1.0.9] - 2019-05-24

## Radiation
- Having a radiation band name longer than about 8 characters would cause a segmentation fault. You can now have names of up to 80 characters.

## Energy Balance
- There is now a function optionalOutputPrimitiveData() that allows you to output the calculated boundary-layer conductance and vapor pressure deficit to primitive data.

## LiDAR
- Added new scheme for inversion of LAD from aerial LiDAR data. When vegetation in a voxel is very dense, a method is used that fits to the hit point distance PDF.
- Added aerial LiDAR self-test and sample to run the self-test.

# [1.0.8] - 2019-05-09

## LiDAR
- Aerial LiDAR reverted to before v1.0.6, except that acos_safe() function is still implemented. There are still apparently problems with the changes implemented in v1.0.6.

# [1.0.7] - 2019-04-03

## Context
- Implemented acos_safe() and asin_safe() functions to catch instances where round-off errors cause normal acos() and asin() to return NaN. The new functions were implemented with the LiDAR and solarposition plug-ins where acos() or asin() was used previously.
- Error was corrected from v1.0.6 in which voxels sizes were not properly set when using addVoxel().

# [1.0.6] - 2019-04-02

## Context
- Added file core/lib/libpng/pnglibconf.h. Not having this file causes problems on some systems.
- Error fixed with Patch::getNormal() function.
- selfTest() tests added for rotate patches, and boxes.

## LiDAR
- Aerial LiDAR scan can now have a coneangle of zero without causing problems
- Aerial LiDAR updated to use advanced method for inverting Beer's law

# [1.0.5] - 2019-1-24

## Photosynthesis
- Added temperature response functions to Farquhar model following Bernacchi et al. (2001)
- Error corrected in where PAR was not converted from W/m^2 to umol/m^2/s

## Energy Balance
- Error corrected which caused a segmentation fault in the energy balance model if any primitives are deleted from the Context.

## Weber-Penn Tree
- Default tree library updated. Currently contains nine trees: almond, apple, avocado, lemon, olive, orange, peach, pistachio, and walnut.
- Error fixed that caused tree height to vary with "Shape" parameter if "BaseSplits">0.

## Voxel Intersection
- Error corrected that caused compilation to fail if voxel intersection plugin and lidar plugin are both used in the same build.

# [1.0.4] - 2018-12-17

## Context
- Further errors corrected in timeseries data query due to precision issues near beginning/end of timeseries
- Errors corrected in calculating the area of primitives. Areas were not properly calculated for patches with custom (u,v) coordinates, and for primitives where a scaling transformation is applied, or when primitives were read from an xml file.

# [1.0.3] - 2018-12-13

## Context
- Errors in timeseries data querying were corrected in which some date/time combinations did not work correctly. Also, if a time/date is queried that is outside the range of all the data in the timeseries, the error will be caught rather than producing a segmentation fault.

## Visualizer
- colorPrimitivesByData() now supports primitive data types of int, uint, and double. Note: it will convert these data types to float.

## LiDAR
- Functionality added to be able to visualize triangulated fill groups used to create the leaf reconstruction: see function addReconstructedTriangleGroupsToContext().
- Calling addLeafReconstructionToContext() now creates primitive data for each leaf called ``directFlag" which equals 1 if the leaf came from the direct reconstruction, and equal to 0 if the leaf was backfilled.
- An initial implementation of functions to deal with aerial LiDAR data has been implemented, but has not been fully tested.

# [1.0.2] - 2018-11-26

## Visualizer
- Error corrected with adding texture-mapped triangles in buildContextGeometry() function.

# [1.0.1] - 2018-11-26

## Radiation Model
- Running radiation model for only a subset of UUIDs was not working properly (not implemented correctly).
- Texture-masked patches were causing an OptiX error under certain cases. Cause was an indexing typo in rayGeneration.cu

## Visualizer
- Visualizing texture-masked patches by primitive data was not working properly
- File needed in selfTest() function was missing (Helios_logo.jpg)

# [1.0.0] - 2018-11-15

**** Initial commit ****
