#!/usr/bin/env python3
"""Write the default spectra of the plant organs of the PlantArchitecture library.

    python make_default_organ_spectra.py

writes plant_organ_default_spectral_library.xml, and plant_leaf_class_spectral_library.xml with the spectra of the tissues of the leaves
whose texture has a class map, in plugins/radiation/spectral_data. Run it again after changing the species library in LeafOptics.cpp or a
class map. The LeafOptics self-test checks that the leaf spectra in the file are those LeafOptics calculates. Needs numpy and scipy.

Every entry has a comment saying where it comes from and a "grade" attribute:

    measured   measured on that organ, of the species the comment names. Most stand in for other species
    modelled   calculated by PROSPECT-D from properties fitted to measured leaves of that species
    judged     calculated from properties chosen to look right, with no measurement behind them
"""
import pathlib
import re
from xml.etree import ElementTree

import numpy as np

from fit_prospect_RT import PLUGIN, Prospect, load_spectra

RADIATION = PLUGIN.parent / "radiation" / "spectral_data"
OUTPUT = RADIATION / "plant_organ_default_spectral_library.xml"
CLASS_OUTPUT = RADIATION / "plant_leaf_class_spectral_library.xml"
TEXTURES = PLUGIN.parent / "plantarchitecture" / "assets" / "textures"
WAVELENGTHS = np.arange(400, 2501, 5)
LOPEX = "Hosgood B. et al. (1994), Leaf Optical Properties Experiment 93 (LOPEX93), EUR 16095 EN"
UC_DAVIS = "measured at UC Davis (plugins/leafoptics/spectral_data/measured_leaf_spectra.xml)"

LEAVES = {
    "default": ("judged", "Generic green leaf: the default LeafOpticsProperties"),
    "garden_lettuce": ("modelled", "Lettuce (Lactuca sativa), sample 0021 of " + LOPEX),
    "corn": ("modelled", "Corn (Zea mays), the 20 fresh green leaves of " + LOPEX),
    "english_walnut": ("modelled", "English walnut (Juglans regia), sample 0091 of " + LOPEX),
    "rice": ("modelled", "Rice (Oryza sativa), sample 0106 of " + LOPEX),
    "soybean": ("modelled", "Soybean (Glycine max), sample 0116 of " + LOPEX),
    "wine_grape": ("modelled", "Wine grape (Vitis vinifera), sample 0276 of " + LOPEX),
    "tomato": ("modelled", "Tomato (Solanum lycopersicum), sample 0316 of " + LOPEX),
    "common_bean": ("modelled", "Common bean (Phaseolus vulgaris), 150 field leaves, 2022, " + UC_DAVIS),
    "cowpea": ("modelled", "Cowpea (Vigna unguiculata), 74 field leaves, 2026, " + UC_DAVIS),
    "sorghum": ("modelled", "Sorghum (Sorghum bicolor), 98 field leaves, 2026, " + UC_DAVIS),
    "almond": ("modelled", "Almond (Prunus dulcis), 4 leaves, 2023, " + UC_DAVIS + ", with water and dry mass near the means of 741 leaves (Chakraborty 2025, PhD thesis, UC Davis)"),
    "sugar_beet": ("modelled", "Beet (Beta vulgaris), 5 leaves of " + LOPEX),
    "bell_pepper": ("modelled", "Bell pepper (Capsicum annuum), 119 plants, Herrmann I. et al. (2014), EcoSIS, doi:10.21232/C2RP4W"),
    "western_redbud": ("modelled", "Western redbud (Cercis occidentalis), " + UC_DAVIS),
    "bindweed": ("modelled", "Field bindweed (Convolvulus arvensis), 2022, " + UC_DAVIS),
    "apple": ("modelled", "Apple (Malus domestica), 420 scans, reflectance only, Braun A. et al. (2026), Zenodo, doi:10.5281/zenodo.24761801"),
    "pistachio": ("modelled", "Pistachio (Pistacia vera), 4 leaves, 2024, " + UC_DAVIS),
}

CHESS = "Kanaley K. et al. (2025), Leaf clip spectra for the 2025 Colorado Headwaters Ecological Spectroscopy Study (CHESS), EcoSIS, CC BY"
PETALS = {
    "white": "White petals of a daisy (Erigeron speciosus). " + CHESS,
    "yellow": "Yellow flowers of a cinquefoil (Potentilla subjuga). " + CHESS,
    "pink": "Pink-purple flowers of a legume, American vetch (Vicia americana). " + CHESS,
}

# Reflectance measured at UC Davis: the share of the light that missed the sample (see fit_prospect_RT.py), as found for bean and cowpea leaves
MISSED = 0.048
# What the surface of a leaf reflects by itself where the tissue under it absorbs everything
SURFACE = 0.042


def species_library():
    """The entries of LeafOptics::initializeSpeciesLibrary()"""
    source = (PLUGIN / "src" / "LeafOptics.cpp").read_text(encoding="utf8")
    fields = ("numberlayers", "chlorophyllcontent", "carotenoidcontent", "anthocyancontent", "brownpigments", "watermass", "drymass")
    values, library = {}, {}
    for match in re.finditer(r'props\.(\w+) = ([0-9.eE+-]+)f;|species_library\["(\w+)"\] = props;', source):
        if match.group(3):
            library[match.group(3)] = (values["numberlayers"], [values[field] for field in fields[1:]])
        else:
            values[match.group(1)] = float(match.group(2))
    return library


def petal_transmittance(model, reflectance):
    """The transmittance of a petal from its reflectance: that of the PROSPECT layers which reflect as much, found at each wavelength by itself, so no pigment has to be named

    The number of layers is the one for which the petal absorbs 3% at 800 nm, where flowers have no pigment.
    """

    def layers(structure, absorption):
        coefficients = model.absorption
        try:
            model.absorption = absorption[None, :]
            return model(structure, np.array([1.0]))
        finally:
            model.absorption = coefficients

    def matched(structure):
        low, high = np.full(model.wavelength.size, 1e-6), np.full(model.wavelength.size, 50.0)
        target = np.interp(model.wavelength, WAVELENGTHS, reflectance)
        for _ in range(60):
            middle = np.sqrt(low * high)
            above = layers(structure, middle)[0] > target
            low, high = np.where(above, middle, low), np.where(above, high, middle)
        return layers(structure, np.sqrt(low * high))

    near_infrared = np.abs(model.wavelength - 800) <= 20
    structures = np.linspace(1.0, 4.0, 121)
    absorbed = [1 - sum(part[near_infrared].mean() for part in matched(structure)) for structure in structures]
    structure = structures[np.argmin(np.abs(np.array(absorbed) - 0.03))]
    return np.interp(WAVELENGTHS, model.wavelength, matched(structure)[1])


def corrected(spectrum, reference):
    """Reflectance of green tissue measured at UC Davis before 2026, without the light that missed the sample, with the shape of a reference spectrum below 500 nm, and constant beyond 2400 nm"""
    values = (np.interp(WAVELENGTHS, *spectrum.T) - MISSED) / (1 - MISSED)
    blue = WAVELENGTHS < 500
    shape = np.interp(WAVELENGTHS, *reference.T) / np.interp(500, *reference.T)
    values[blue] = values[WAVELENGTHS == 500] * shape[blue]
    values[WAVELENGTHS > 2400] = values[(WAVELENGTHS >= 2350) & (WAVELENGTHS <= 2400)].mean()  # only noise beyond
    return np.maximum(values, SURFACE)


def continued(spectrum, tail):
    """Reflectance of a berry measured from 400 to 1000 nm: constant below 420 nm, where the camera has only noise, and beyond 1000 nm with the shape of another fruit"""
    values = np.interp(WAVELENGTHS, *spectrum.T)
    values[WAVELENGTHS < 420] = values[WAVELENGTHS == 420]
    beyond = WAVELENGTHS > 1000
    values[beyond] = values[WAVELENGTHS == 1000] * np.interp(WAVELENGTHS[beyond], *tail.T) / np.interp(1000, *tail.T)
    return np.maximum(values, SURFACE)


# Class maps of the leaf textures of the plant models, and the species whose leaves wear them where that is not (only) the one the class map was fitted to
CLASS_MAP_SPECIES = {
    "CapsicumLeaf_classes": ["bell_pepper", "default"],  # capsicum and bougainvillea
    "SorghumLeaf_classes": ["sorghum", "corn", "rice"],  # sorghum, maize and wheat
    **{f"CucumberLeaf_{k}_classes": ["tomato"] for k in range(4)},  # a tomato leaf stands in for the cucumber's
}


def write_class_spectra(model, library):
    """The spectra of each class of each leaf class map, by the rule of LeafOptics::assignClassMapSpectra()"""
    w = model.wavelength
    blend = np.clip((750 - w) / 50, 0, 1)
    grid = np.concatenate([np.arange(400, 760, 5), np.arange(760, 2501, 20)])
    lines = [
        "<helios>",
        "",
        "    <!-- Default spectra of the tissues of the leaves of the PlantArchitecture library, used by RadiationModel::applySpectralClassMaps(): for each species and class map of a leaf",
        "         texture, the spectra LeafOptics gives the classes of the map on a leaf of that species. Written by plugins/leafoptics/utilities/make_default_organ_spectra.py: change that",
        "         script, the class map or the species library rather than this file. -->",
    ]
    for definitions in sorted(TEXTURES.glob("*_classes.xml")):
        root = ElementTree.parse(definitions).getroot().find("leaf_class_map")
        if root is None:
            continue
        for species in CLASS_MAP_SPECIES.get(definitions.stem, [root.get("species")]):
            structure, contents = library[species]
            lines.extend(["", f"    <!-- Classes of {definitions.stem} on a {species} leaf -->"])
            for element in root.findall("class"):
                scaled = np.array(contents)
                scaled[:2] *= float(element.get("chlorophyll_scale"))
                reflectivity, transmissivity = model(structure, scaled)
                factor = 1 + blend * (float(element.get("visible_reflectance_scale")) - 1)
                bright = factor > 1
                reflectivity = reflectivity * factor
                reflectivity[bright] = np.minimum(reflectivity[bright], 0.98 - transmissivity[bright])
                for quantity, values in (("reflectivity", reflectivity), ("transmissivity", transmissivity)):
                    lines.append(f'    <globaldata_vec2 label="default_leaf_{quantity}_{species}_{definitions.stem}_class{element.get("id")}">')
                    lines.extend(f"        {x} {y:.4f}" for x, y in zip(grid, np.interp(grid, w, values)))
                    lines.append("    </globaldata_vec2>")
    lines.extend(["", "</helios>"])
    CLASS_OUTPUT.write_text("\n".join(lines) + "\n", encoding="utf8")
    print(f"Wrote {CLASS_OUTPUT}")


def main():
    model = Prospect()
    lines = [
        "<helios>",
        "",
        "    <!-- Default spectra of the plant organs of the PlantArchitecture library, used by RadiationModel for organs with no optical properties of their own.",
        "         Written by plugins/leafoptics/utilities/make_default_organ_spectra.py: change that script rather than this file.",
        "         Other organs use spectra of the bark and fruit libraries. grade: measured (on that organ, of the species named), modelled (PROSPECT-D fitted to measured leaves of",
        "         the species, or a petal's transmissivity calculated from its measured reflectivity) or judged (no measurement behind it). -->",
    ]

    def add(label, values, grade, comment=None):
        if comment:
            lines.extend(["", f"    <!-- {comment} -->"])
        lines.append(f'    <globaldata_vec2 label="{label}" grade="{grade}">')
        lines.extend(f"        {w} {v:.5f}" for w, v in zip(WAVELENGTHS, values))
        lines.append("    </globaldata_vec2>")

    def add_layer(kind, name, structure, contents, grade, comment):
        for quantity, values in zip(("reflectivity", "transmissivity"), model(structure, np.array(contents))):
            add(f"default_{kind}_{quantity}_{name}", np.interp(WAVELENGTHS, model.wavelength, values), grade, comment if quantity == "reflectivity" else None)

    library = species_library()
    for name, (grade, source) in LEAVES.items():
        structure, contents = library[name]
        add_layer("leaf", name, structure, contents, grade, f'{source}. PROSPECT-D with the properties of "{name}" in the LeafOptics species library')
    organs = load_spectra(PLUGIN / "spectral_data" / "measured_organ_spectra.xml")
    for name, source in PETALS.items():
        reflectance = np.interp(WAVELENGTHS, *organs[f"petal_{name}_reflectance_measured"].T)
        add(f"default_petal_reflectivity_{name}", reflectance, "measured", source)
        add(f"default_petal_transmissivity_{name}", petal_transmittance(model, reflectance), "modelled")

    correction = f"Corrected for light that missed the sample ({MISSED}), and below 500 nm, where the instrument was at fault, given the shape measured on lupine pods. {CHESS}"
    lupine = organs["pod_lupine_reflectance_measured"]
    add("default_stem_reflectivity_green", corrected(organs["peduncle_cowpea_reflectance_measured"], lupine), "measured", "Green stalk: cowpea peduncle, UC Davis, 2024. " + correction)
    add("default_fruit_reflectivity_green_pod", corrected(organs["pod_bean_reflectance_measured"], lupine), "measured", "Fresh green bean pod, Davis CA, 4 August 2022. " + correction)
    fruit = load_spectra(PLUGIN.parent / "radiation" / "spectral_data" / "fruit_surface_spectral_library.xml")
    berries = "Ryckewaert M., Feilhes C. (2022), Mendeley Data, doi:10.17632/gjwx64sgkp.2, CC BY 4.0. Measured to 1000 nm; beyond that an estimate with the shape of cucumber_fruit_reflectivity"
    for color, variety in (("red", "Syrah"), ("white", "Mauzac")):
        add(f"default_fruit_reflectivity_grape_{color}", continued(organs[f"berry_{color}_reflectance_measured"], fruit["cucumber_fruit_reflectivity"]), "measured", f"Ripe {color} grape berries ({variety}). {berries}")

    lines.extend(["", "</helios>"])
    OUTPUT.write_text("\n".join(lines) + "\n", encoding="utf8")
    print(f"Wrote {OUTPUT}")
    write_class_spectra(model, library)


if __name__ == "__main__":
    main()
