# Leaf class maps

Scripts that make a class map of a leaf texture photograph and its class definitions, which LeafOptics turns into a spectral
texture (see the LeafOptics documentation, "Leaves with a Class Map"). This is how
`plugins/plantarchitecture/assets/textures/SorghumLeaf_classes.png` and `SorghumLeaf_classes.xml` were made.

A photograph's colours mix the leaf's reflectance with its lighting: the relief of veins and the leaf's curvature shade it, and
those shadows would otherwise be fitted as darker, greener tissue. So the photograph is first split into albedo and shading, and the
classes are fitted to the albedo.

## 1. Remove the lighting: `flatten.py`

    python flatten.py [--detail F] [--strength G] OUTPUT_DIR TEXTURE.png [TEXTURE.png ...]

is for the leaf of a broadleaf plant. It keeps detail narrower than a fraction F (default 0.05) of the leaf's width, which is its veins
and mottling, and removes what is broader, which is gloss, shadow and colour casts, in each colour channel. `--strength` below 1 weakens
the detail that is left, for a puckered or glossy leaf whose fine relief is shaded as well. It writes `<stem>_albedo.png`. It needs numpy,
scipy and Pillow.

It cannot be used where tissues differ broadly, as the midrib of a grass leaf or of lettuce does from the blade.

## 2. For bark and grass leaves: `decompose.py`

Uses the intrinsic decomposition of Careaga & Aksoy, "Colorful Diffuse Intrinsic Image Decomposition in the Wild" (ACM TOG 2024,
<https://github.com/compphoto/Intrinsic>, models `v2`), which needs PyTorch and a GPU is advisable. Install it in its own environment,
for example (the package does not work with PyTorch versions that lack `torch.jit.script`; 2.6.0 does):

    python -m venv intrinsic-env && . intrinsic-env/bin/activate
    pip install torch==2.6.0 torchvision==0.21.0       # for your CUDA version
    pip install https://github.com/compphoto/Intrinsic/archive/main.zip

then

    python decompose.py [--scale N] OUTPUT_DIR TEXTURE.png [TEXTURE.png ...]

writes `<stem>_albedo.png` (with the texture's transparency), `<stem>_shading.png` and `<stem>_residual.png`. `--scale N` decomposes an
enlarged copy, which helps thin features survive.

The decomposition takes thin pale features, such as the midrib of a grass leaf or the veins of a broadleaf one, for highlights, and removes
them with the shading. It also tends to turn glossy leaves grey. Use `flatten.py` for broadleaf leaves.

## 3. For grass leaves, restore the midrib: `midrib.py`

    python midrib.py TEXTURE.png ALBEDO.png OUTPUT_PREFIX

traces the midrib as a pale, unsaturated ridge along the leaf with a smooth centre line and a tapering width. It writes
`OUTPUT_PREFIX_hybrid_albedo.png`, which is the albedo for the blade and, inside the midrib, the neighbouring blade's albedo times the
photograph's local midrib-to-blade colour ratio. It also writes a mask and an overlay of the traced midrib for checking. It expects the
leaf to run along the image's columns. It needs numpy, scipy and Pillow.

## 4. Fit the classes: `fit_classes`

A Helios program (it uses LeafOptics). Build it like any Helios project:

    cd fit_classes && mkdir build && cd build && cmake .. && make
    ./fit_classes [--preview IMAGE.ppm] TEXTURE.png SOURCE.png SPECIES CLASS_COUNT OUTPUT.png

It clusters the colours of SOURCE (the albedo, or the hybrid albedo) into CLASS_COUNT classes, from darkest to lightest. It then fits each
class relative to the LeafOptics library leaf SPECIES, as an RGB camera sees it under the sun: a factor on its chlorophyll
(`chlorophyll_scale`, which multiplies chlorophyll and carotenoids) and one on its visible reflectance (`visible_reflectance_scale`). A
colour alone does not decide between the two. A pale vein could hold little pigment, or much pigment under several times the reflectance
of a leaf, so the fit takes the tissue that differs least from the leaf as a whole, and lets none reflect more than 0.6. The program
writes the class map `OUTPUT.png` and its definitions `OUTPUT.xml`, and with `--preview` an image of the source beside what the camera sees
of the classes.

The photograph gives only the pattern. Its mean colour is put on the library leaf's, by a gain per channel, and the classes are last
scaled so that together they are as bright as that leaf. So a leaf given other properties keeps its overall colour, and its tissues differ
from it as in the photograph.

After adding or changing a class map of a library leaf, run `plugins/leafoptics/utilities/make_default_organ_spectra.py`, which calculates
the spectra of its classes for the spectral library, so that they can be used without LeafOptics.

## The sorghum leaf

    python decompose.py albedo plugins/plantarchitecture/assets/textures/SorghumLeaf.png
    python midrib.py plugins/plantarchitecture/assets/textures/SorghumLeaf.png albedo/SorghumLeaf_albedo.png albedo/SorghumLeaf
    ./fit_classes plugins/plantarchitecture/assets/textures/SorghumLeaf.png albedo/SorghumLeaf_hybrid_albedo.png corn 24 \
        plugins/plantarchitecture/assets/textures/SorghumLeaf_classes.png

The midrib runs from the base to about 96% of the leaf's length, 5.5 to 0.8 texels wide on each side, and covers 7.8% of the leaf. The
24 classes are used because the albedo's colour varies smoothly, so a few classes would show as patches. LeafOptics had no sorghum
entry when it was made, so the fit is relative to its corn leaf of that time. It was made with an earlier version of `fit_classes`, which
did not limit the factors.

To use a class map with a PlantArchitecture leaf, set `LeafPrototype::leaf_class_map_file` alongside `leaf_texture_file`.

## Surfaces that are not leaves: `fit_classes --surface`

    ./fit_classes --surface [--scale-exponent G] [--max-reflectance R] [--reflectance-factor F] [--layer N] TEXTURE SOURCE REFLECTIVITY_LABEL[,TRANSMISSIVITY_LABEL] CLASS_COUNT OUTPUT.png

fits a class map for bark, a fruit skin, or any other textured surface, relative to the spectra of the radiation plugin's spectral
library named by the labels (a texture without transparency gets a class on every texel). SOURCE is the image the classes are fitted
to: the albedo from `decompose.py`, as for a leaf, so that the relief of bark is not fitted as darker tissue, or TEXTURE itself for a
texture without shading. The source's colours are clustered as for a leaf, and each class is defined by a `reflectance_scale`, the
ratio of its luminance to the source's mean luminance in linear RGB: only the brightness differences across the surface are used, and
the surface keeps its spectrum's colour. The definitions are a `<surface_class_map>`, which `RadiationModel::applySpectralClassMaps()`
reads (see the radiation plugin documentation, "Spectral Textures"). `--scale-exponent G` raises each luminance ratio to the power
G before it is written (default 1), compressing the range of the classes: a photograph's brightness mixes reflectance with curvature
and gloss, and scaling a coloured spectrum up by the full ratio desaturates it, so a value such as 0.5 keeps the pattern while holding
the classes nearer the spectrum. Whatever the exponent, no class may reflect more than `--max-reflectance R` (default 0.6) at any
wavelength from 400 to 700 nm: the brightest parts of a photograph of a matte natural surface are gloss and lit curvature, not a
reflectance a diffuse surface can have, and a class scaled past this renders washed out. A class that would exceed it is held at the
cap, and the program says so. Expect this on any coloured fruit: the apple's two lightest classes were held before the exponent was
added. `--reflectance-factor F` multiplies every class by F, for a surface darker overall than the spectrum it is fitted relative to.

`--layer N` fits the classes of a surface with a specular surface layer of refractive index N, such as a waxy fruit skin. The layer
reflects a(1) at normal incidence over every class, so each class's `reflectance_scale` s scales only the body under the layer, and
the definitions are marked `scales="body"`: a class's total reflectance is a(1) + s (rho - a(1)), and s gives it the luminance the
scale above would give. A dark part of the photograph is then dark pigment under a glossy layer rather than a surface darker than its
own layer could be. A class darker than the layer alone is held at s = 0, and the program says so. The fit takes a(1) as the Fresnel
reflectance ((N - 1)/(N + 1))^2, and the spectrum must reflect at least that everywhere; `RadiationModel::applySpectralClassMaps()`
uses the layer the primitives actually have.

## The broadleaf textures

    python flatten.py flat T/<leaf>.png
    ./fit_classes T/<leaf>.png flat/<leaf>_albedo.png SPECIES 12 T/<leaf>_classes.png

with `T` = `plugins/plantarchitecture/assets/textures`, and

| Textures | SPECIES |
|---|---|
| AlmondLeaf, AppleLeaf, PistachioLeaf, WalnutLeaf, GrapeLeaf, RedbudLeaf | almond, apple, pistachio, english_walnut, wine_grape, western_redbud |
| BeanLeaf_tip, and the _centered left, right and unifoliate bean leaves | common_bean |
| the _centered cowpea leaves (`--strength 0.6`) | cowpea |
| CapsicumLeaf, TomatoLeaf_blade | bell_pepper, tomato |
| SoybeanLeaf, SugarbeetLeaf (`--strength 0.6`) | soybean, sugar_beet |
| StrawberryLeaf, OliveLeaf_upper (`--strength 0.6`), GroundCherryLeaf | default |
| RomaineLettuceLeaf, fitted to the photograph itself, since its white midrib is broad | garden_lettuce |
| PuncturevineLeaf, a drawing of two tones, fitted to itself with 2 classes | default |

## Bark and strawberry

    python decompose.py albedo T/<bark>.jpg
    ./fit_classes --surface --scale-exponent 0.7 T/<bark>.jpg albedo/<bark>_albedo.png SPECTRUM 8 T/<bark>_classes.png
    ./fit_classes --surface --scale-exponent 0.5 --reflectance-factor 1.35 T/StrawberryFruitTexture.jpg T/StrawberryFruitTexture.jpg strawberry_reflectivity_0000 8 T/StrawberryFruitTexture_classes.png

with SPECTRUM `bark_reflectivity_0000` for AlmondBark, GrapeBark and WesternRedbudBark, and `pistachio_trunk_reflectivity_0000` for OliveBark.
The factor of 1.35 makes up for the white cap of the strawberry image, which raises its mean above that of the red flesh. The pistachio
hull has no class map: it is part red and part green, and a surface's classes differ only in brightness.

## The apple textures

    python decompose.py albedo T/AppleBark.jpg
    ./fit_classes --surface T/AppleBark.jpg albedo/AppleBark_albedo.png bark_reflectivity_0000 8 T/AppleBark_classes.png
    ./fit_classes --surface --scale-exponent 0.5 --layer 1.45 T/AppleFruit.jpg T/AppleFruit.jpg apple_fruit_reflectivity_0000 8 T/AppleFruit_classes.png

with `T` = `plugins/plantarchitecture/assets/textures`. The fruit skin is photographed evenly lit, so it is fitted from
the photograph itself. The bark photograph is shaded by its own relief, so it is decomposed first and fitted to its albedo. The library
fruit is fitted relative to the fruit spectrum its prototype is given, with the class range compressed (exponent 0.5: at the full range
the lit side of an apple rendered pink), and as body scales under its waxy layer of refractive index 1.45, which the prototype also
sets. The "apple" and "apple_fruitingwall" models set
`LeafPrototype::leaf_class_map_file`, `InternodeParameters::image_class_map_file` and `InflorescenceParameters::fruit_class_map_file`
to these maps.
