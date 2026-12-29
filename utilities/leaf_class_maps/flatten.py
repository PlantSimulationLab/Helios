"""Remove the lighting from a leaf texture photograph, for fitting spectral-texture classes to it.

Usage:  python flatten.py [--detail F] [--strength G] OUTPUT_DIR TEXTURE.png [TEXTURE.png ...]

A leaf photograph shows its tissues as fine detail (veins, mottling) and its lighting as broader patches: gloss on a curved or puckered
blade, shadows, and colour casts from the sky. This keeps detail narrower than the fraction F of the leaf's width (default 0.05) and
removes what is broader: the logarithm of each colour channel, less its Gaussian average over the leaf within that distance. The mean
colour is kept. --strength G (default 1) multiplies the detail that remains, below 1 for a photograph whose fine relief is shaded too.

Do not use it on a leaf whose tissues differ broadly, such as the white midrib of a lettuce leaf or of a grass; see midrib.py for the
latter. decompose.py, which was made for photographs of scenes, tends to turn glossy leaves grey and to take fine veins for highlights.

For each texture it writes <stem>_albedo.png, sRGB-encoded RGBA with the texture's own transparency. Needs numpy, scipy and Pillow.
"""
import os
import sys

import numpy as np
from PIL import Image
from scipy.ndimage import gaussian_filter

OPAQUE = 250  # Helios treats alpha >= 250 (of 255) as opaque


def to_linear(srgb):
    return np.where(srgb <= 0.04045, srgb / 12.92, ((srgb + 0.055) / 1.055) ** 2.4)


def to_srgb(linear):
    linear = np.clip(linear, 0.0, 1.0)
    return np.where(linear <= 0.0031308, 12.92 * linear, 1.055 * np.power(linear, 1 / 2.4) - 0.055)


def flatten(rgba, detail, strength):
    opaque = rgba[..., 3] >= OPAQUE
    linear = to_linear(rgba[..., :3] / 255.0)
    # The width of the leaf: the widest extent of the opaque texels across the image's shorter side
    width = opaque.sum(axis=0 if opaque.shape[0] < opaque.shape[1] else 1).max()
    sigma = detail * width
    weight = gaussian_filter(opaque.astype(float), sigma)
    result = np.zeros_like(linear)
    for c in range(3):
        logarithm = np.log(np.maximum(linear[..., c], 0.002))
        average = gaussian_filter(np.where(opaque, logarithm, 0.0), sigma) / np.maximum(weight, 1e-6)
        flat = np.exp(strength * (logarithm - average))
        result[..., c] = flat * linear[..., c][opaque].mean() / flat[opaque].mean()
    return np.dstack([np.round(255 * to_srgb(result)).astype(np.uint8), rgba[..., 3]])


def main():
    arguments = sys.argv[1:]
    options = {"--detail": 0.05, "--strength": 1.0}
    while arguments and arguments[0] in options:
        options[arguments[0]] = float(arguments[1])
        arguments = arguments[2:]
    if len(arguments) < 2:
        sys.exit(__doc__)
    output = arguments[0]
    os.makedirs(output, exist_ok=True)
    for path in arguments[1:]:
        rgba = np.asarray(Image.open(path).convert("RGBA"))
        stem = os.path.splitext(os.path.basename(path))[0]
        Image.fromarray(flatten(rgba, options["--detail"], options["--strength"]), mode="RGBA").save(os.path.join(output, stem + "_albedo.png"))


if __name__ == "__main__":
    main()
