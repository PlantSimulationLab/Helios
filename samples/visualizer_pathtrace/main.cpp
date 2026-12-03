// Path-traced rendering with the Visualizer: a small bean canopy rendered by OpenGL and by path tracing under a physical sky.
//
// Build and run it from its build directory, as other Helios projects (cd build; cmake ..; make; ./visualizer_pathtrace), so that the
// plug-ins find their assets. It takes about a minute and a half on a 10-core computer and writes, in the build directory:
//   canopy_opengl.jpeg            the Visualizer's OpenGL view, for comparison
//   canopy_pathtraced.png         the same view path traced under a physical (Nishita) sky
//   canopy_glossy_leaves.png      the same, with glossier leaves set through Context material data
//   canopy_pathtraced.exr         linear radiance, with albedo, normal, depth and primitive channels for compositing

#include "PlantArchitecture.h"
#include "Visualizer.h"

using namespace helios;

int main() {

    Context context;

    // A 5 x 5 canopy of 45-day-old bean plants, 30 cm apart. Leaves built by the plant architecture plug-in carry the path tracer's leaf
    // defaults (they pass light through and have a slightly glossy surface).
    PlantArchitecture plantarchitecture(&context);
    plantarchitecture.loadPlantModelFromLibrary("bean");
    plantarchitecture.buildPlantCanopyFromLibrary(make_vec3(0, 0, 0), make_vec2(0.3f, 0.3f), make_int2(5, 5), 45.f);

    // A field of soil reaching far enough toward the horizon that the camera sees ground, not the edge of the scene: 40 x 40 patches of
    // 1.5 m, each showing the whole soil image
    const float soil_patch = 1.5f;
    for (int row = -20; row < 20; row++) {
        for (int column = -20; column < 20; column++) {
            context.addPatch(make_vec3((column + 0.5f) * soil_patch, (row + 0.5f) * soil_patch, 0), make_vec2(soil_patch, soil_patch), nullrotation, "plugins/visualizer/textures/dirt.jpg");
        }
    }

    // A headless Visualizer renders without opening a window, so the program also runs where there is no display
    Visualizer visualizer(1200, 675, 8, false, true);
    visualizer.buildContextGeometry(&context);
    visualizer.setCameraPosition(make_vec3(2.0f, -2.4f, 1.3f), make_vec3(0, 0, 0.15f));
    // The light direction points toward the sun: here 50 degrees above the horizon. The path tracer uses it too.
    visualizer.setLightDirection(sphere2cart(make_SphericalCoord(1.f, deg2rad(50.f), deg2rad(215.f))));
    visualizer.setLightingModel(Visualizer::LIGHTING_PHONG_SHADOWED);

    // 1. The OpenGL view
    visualizer.plotUpdate(true);
    visualizer.printWindow("canopy_opengl.jpeg");

    // 2. The same view path traced: light from a physical sky (blue overhead, bright around the sun, with its own sun), reflected and
    // transmitted between leaves and the soil. The sky's radiance is in physical units, so a negative exposure brings it into range.
    visualizer.setPathTraceSkyNishita();
    Visualizer::PathTraceSettings settings;
    settings.samples_per_pixel = 64; // more samples, less noise; the denoiser (on by default) removes much of what remains
    settings.max_bounces = 4;
    settings.exposure_stops = -5.f;
    visualizer.renderPathTraced("canopy_pathtraced.png", settings);

    // 3. Materials are set through Context material data. Here the leaves' coat is made smoother, which gives sharper highlights.
    for (const std::string &leaf_material: [&] {
             std::set<std::string> labels;
             for (const uint UUID: plantarchitecture.getAllLeafUUIDs()) {
                 labels.insert(context.getPrimitiveMaterialLabel(UUID));
             }
             return labels;
         }()) {
        context.setMaterialData(leaf_material, "render_roughness", 0.25f);
    }
    visualizer.renderPathTraced("canopy_glossy_leaves.png", settings);

    // 4. An EXR image holds the linear radiance for tone mapping or analysis elsewhere; write_aovs adds the albedo, shading normal,
    // depth and primitive UUID of each pixel.
    settings.write_aovs = true;
    visualizer.renderPathTraced("canopy_pathtraced.exr", settings);

    std::cout << "Wrote canopy_opengl.jpeg, canopy_pathtraced.png, canopy_glossy_leaves.png and canopy_pathtraced.exr" << std::endl;

    return 0;
}
