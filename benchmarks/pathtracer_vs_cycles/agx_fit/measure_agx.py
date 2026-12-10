# Run with Blender's Python: pass linear Rec.709 samples through Blender's colour management (view AgX, look None, exposure 0, display
# sRGB) and record the display-encoded output, for fitting Helios' own AgX approximation. Also measures the Standard view as a check of
# the method (it should give the clipped sRGB encoding exactly, to 16-bit quantization).
#   blender -b --factory-startup --python measure_agx.py -- <output_dir>
import os, sys, bpy, numpy

out_dir = sys.argv[sys.argv.index("--") + 1]
os.makedirs(out_dir, exist_ok=True)
rng = numpy.random.default_rng(20261201)

# 1. Neutral ramp: grey 0.18 * 2^k, k from -14 to +10 stops
neutral = 0.18 * numpy.exp2(numpy.linspace(-14.0, 10.0, 2401))
neutral_rgb = numpy.repeat(neutral[:, None], 3, axis=1)
# 2. Coloured samples: luminance spread over the formation range, hue and saturation random, half of them strongly saturated
count = 40000
exposure = 0.18 * numpy.exp2(rng.uniform(-11.0, 7.0, count))
weights = rng.dirichlet([0.6, 0.6, 0.6], count)  # random chromaticity in the RGB triangle, many near the edges
saturation = numpy.where(rng.uniform(size=count) < 0.5, rng.uniform(0.0, 1.0, count), 1.0)
colour = (1.0 - saturation[:, None]) * (1.0 / 3.0) + saturation[:, None] * weights
luminance = colour @ numpy.array([0.2126, 0.7152, 0.0722])
coloured_rgb = colour / numpy.maximum(luminance, 1e-6)[:, None] * exposure[:, None]
samples = numpy.concatenate([neutral_rgb, coloured_rgb], axis=0).astype(numpy.float32)
numpy.save(os.path.join(out_dir, "input_linear_rec709.npy"), samples)

n = samples.shape[0]
width = 512
height = (n + width - 1) // width
padded = numpy.zeros((height * width, 4), dtype=numpy.float32)
padded[:n, :3] = samples
padded[:, 3] = 1.0

image = bpy.data.images.new("agx_input", width=width, height=height, alpha=True, float_buffer=True)
image.colorspace_settings.name = "Linear Rec.709"
image.pixels.foreach_set(padded.ravel())

scene = bpy.context.scene
scene.display_settings.display_device = "sRGB"
scene.view_settings.look = "None"
scene.view_settings.exposure = 0.0
scene.view_settings.gamma = 1.0
scene.render.image_settings.file_format = "PNG"
scene.render.image_settings.color_mode = "RGB"
scene.render.image_settings.color_depth = "16"

for view in ["AgX", "Standard"]:
    scene.view_settings.view_transform = view
    path = os.path.join(out_dir, "output_" + view + ".png")
    image.save_render(filepath=path, scene=scene)
    result = bpy.data.images.load(path)
    result.colorspace_settings.name = "Non-Color"
    pixels = numpy.empty(width * height * 4, dtype=numpy.float32)
    result.pixels.foreach_get(pixels)
    numpy.save(os.path.join(out_dir, "output_" + view + ".npy"), pixels.reshape(-1, 4)[:n, :3])
    print("measured", view, n, "samples")
print("blender", bpy.app.version_string)
