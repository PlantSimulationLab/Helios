#!/usr/bin/env python3
"""Fit PROSPECT-D to the reflectance and transmittance of a leaf measured with an integrating sphere.

    python fit_prospect_RT.py [SPECTRA.xml] [--species NAME]

With no arguments, repeats the fits of the LeafOptics library species in spectral_data/measured_leaf_spectra.xml. Needs numpy and scipy.

Differences from fit_prospect_visrobust.py, which fits reflectance alone:

- Reflectance and transmittance are fitted together, which separates scattering (the structure parameter N) from absorption.
- A fraction f of the light is taken to miss the leaf and hit the white wall of the sphere when reflectance is measured, so that
  the reading is R (1 - f) + f. The UC Davis spectra need it: where a leaf absorbs almost everything (blue, 670 nm, 1930 nm) they
  read 0.07-0.10 instead of the 0.04-0.05 the leaf surface alone reflects, while the transmittance there is close to 0 as it
  should be. This is an inference from the spectra, not a measurement of the instrument. An excess that is the same at every
  wavelength fits as well, but leaves the leaf absorbing 9-13% at 800 nm, which is then fitted as two to three times too much dry
  mass. f belongs to the measurement, so it is not part of the leaf's properties.
- The fit starts at the wavelength given for each data set. Spectra measured before 2026 read increasingly high below about
  500 nm, so they are fitted from 500 nm, which leaves carotenoids undetermined; they are then a fixed ratio of chlorophyll.
- Where only reflectance was measured (apple), it is fitted alone. The transmittance is then an inference, not a check.
- Where the contents of the measured leaves are known, priors hold the fit near them. For corn this changes the misfit little
  (transmittance 0.011 instead of 0.009), but gives 55 ug/cm2 of chlorophyll where the spectra alone give 72 and 47 was measured.
- Dry mass is only weakly determined by these spectra, because a small loss of light in the near infrared looks the same, so it is
  drawn towards a typical value by a weak log-normal prior. Where water and dry mass were measured on many leaves of the species
  the priors are narrow and centred on those values.

Olive leaves (measured_leaf_spectra.xml) are not fitted: thick, with a felt of scales on the lower side, they reflect 0.70 and
transmit 0.21 at 800 nm, and no PROSPECT leaf does (every parameter ends at its bound).

Check on LOPEX93 leaves whose contents were measured chemically: see --check.
"""
import argparse
import pathlib
import re

import numpy as np
from scipy.optimize import least_squares
from scipy.special import exp1

PLUGIN = pathlib.Path(__file__).resolve().parent.parent
TYPICAL_DRY_MASS = 0.0055  # g/cm^2, near the mean of the ANGERS and LOPEX93 leaves PROSPECT was calibrated with

# label prefix: (first wavelength of the fit, carotenoid/chlorophyll ratio or None to fit it, priors: content -> (value, its log standard deviation))
DATASETS = {
    "corn": (450, None, {"chlorophyll": (46.7, 0.05), "carotenoid": (9.49, 0.05), "water": (0.01205, 0.05), "dry": (0.00392, 0.05)}),  # means measured on the same 20 leaves (lopex1993metadata.xlsx)
    "cowpea": (450, None, {"dry": (TYPICAL_DRY_MASS, 0.35)}),
    "sorghum": (450, None, {"dry": (TYPICAL_DRY_MASS, 0.35)}),
    "common_bean": (500, 0.24, {"dry": (TYPICAL_DRY_MASS, 0.35)}),
    "almond": (500, 0.24, {"dry": (0.0074, 0.03), "water": (0.0111, 0.03)}),  # measured on 741 almond leaves in 2022: Chakraborty 2025, PhD thesis, UC Davis (Fig. 3.2)
    "pistachio": (500, 0.24, {"dry": (TYPICAL_DRY_MASS, 0.35)}),
    "sugar_beet": (450, None, {"dry": (TYPICAL_DRY_MASS, 0.35)}),
    "bell_pepper": (450, None, {"dry": (TYPICAL_DRY_MASS, 0.35)}),
    "western_redbud": (500, 0.24, {"dry": (TYPICAL_DRY_MASS, 0.35)}),
    "bindweed": (500, 0.24, {"dry": (TYPICAL_DRY_MASS, 0.35)}),
    "apple": (500, 0.24, {"dry": (0.0070, 0.25), "water": (0.0103, 0.25)}),  # reflectance only; priors: means of the apricot and black cherry leaves of LOPEX93
}


def load_spectra(path):
    text = pathlib.Path(path).read_text(encoding="utf8", errors="replace")
    spectra = {}
    for match in re.finditer(r'<globaldata_vec2\s+label="([^"]+)"[^>]*>(.*?)</globaldata_vec2>', text, re.S):
        numbers = re.sub(r"<!--.*?-->", "", match.group(2), flags=re.S).split()
        spectra[match.group(1)] = np.array(numbers, float).reshape(-1, 2)
    return spectra


class Prospect:
    """PROSPECT-D as LeafOptics::PROSPECT() calculates it, from the same coefficients"""

    def __init__(self):
        table = load_spectra(PLUGIN / "spectral_data" / "prospect_spectral_library.xml")
        self.wavelength = table["refraction_index"][:, 0]
        self.n = table["refraction_index"][:, 1]
        names = ("chlorophyll", "carotenoid", "anthocyanin", "brown", "water", "drymass")
        self.absorption = np.array([table["absorption_" + name][:, 1] for name in names])
        self.t_alpha = self._interface(40.0)
        self.t_90 = self._interface(90.0)

    def _interface(self, half_angle):
        edges = np.linspace(0, np.radians(half_angle), 2001)
        theta = ((edges[1:] + edges[:-1]) / 2)[:, None]
        cos_in, sin_in = np.cos(theta), np.sin(theta)
        cos_out = np.sqrt(1 - (sin_in / self.n) ** 2)
        r_s = ((cos_in - self.n * cos_out) / (cos_in + self.n * cos_out)) ** 2
        r_p = ((self.n * cos_in - cos_out) / (self.n * cos_in + cos_out)) ** 2
        weight = sin_in * cos_in
        return ((1 - 0.5 * (r_s + r_p)) * weight).sum(0) / weight.sum()

    def __call__(self, structure, contents):
        k = np.maximum(np.asarray(contents) @ self.absorption / structure, 1e-9)
        theta = (1 - k) * np.exp(-k) + k * k * exp1(k)
        n2, t2, ta, t9 = self.n**2, theta**2, self.t_alpha, self.t_90
        denominator = n2 * n2 - t2 * (n2 - t9) ** 2
        r_top = (1 - ta) + t9 * ta * t2 * (n2 - t9) / denominator
        t_top = t9 * ta * theta * n2 / denominator
        r = (1 - t9) + t9 * t9 * t2 * (n2 - t9) / denominator
        t = t9 * t9 * theta * n2 / denominator
        d = np.sqrt(np.maximum((1 + r + t) * (1 + r - t) * (1 - r + t) * (1 - r - t), 0))
        a = (1 + r * r - t * t + d) / (2 * r)
        b = ((1 - r * r + t * t + d) / (2 * t)) ** (structure - 1)
        r_stack = a * (b * b - 1) / (a * a * b * b - 1)
        t_stack = b * (a * a - 1) / (a * a * b * b - 1)
        between = 1 - r * r_stack
        return r_top + t_top * t * r_stack / between, t_top * t_stack / between


CONTENTS = ("chlorophyll", "carotenoid", "anthocyanin", "brown", "water", "dry")


def fit(model, reflectance, transmittance, first, carotenoid_ratio, priors):
    w = model.wavelength
    used = (w >= first) & (w <= min(2400, reflectance[-1, 0])) & (w % 5 == 0)
    r = np.interp(w[used], *reflectance.T)
    t = None if transmittance is None else np.interp(w[used], *transmittance.T)
    # Neighbouring wavelengths are not independent observations: count them as about 30, each uncertain by 0.01
    weight = np.sqrt(30 / used.sum()) / 0.01 * np.where(w[used] < 750, 1.6, 1.0)

    def unpack(x):
        structure, chlorophyll, carotenoid, anthocyanin, brown, water, dry, missed = x * SCALE
        if carotenoid_ratio is not None:
            carotenoid = carotenoid_ratio * chlorophyll
        return structure, np.array([chlorophyll, carotenoid, anthocyanin, brown, water, dry]), missed

    def residual(x):
        structure, contents, missed = unpack(x)
        r_model, t_model = model(structure, contents)
        penalties = [np.log(contents[CONTENTS.index(name)] / value) / deviation for name, (value, deviation) in priors.items()]
        misfits = [(r_model[used] * (1 - missed) + missed - r) * weight]
        if t is not None:
            misfits.append((t_model[used] - t) * weight)
        return np.concatenate([*misfits, penalties])

    SCALE = np.array([1.0, 40.0, 10.0, 1.0, 0.1, 0.01, 0.005, 0.05])
    lower = np.array([1.0, 1.0, 0.5, 0.0, 0.0, 0.001, 0.0005, 0.0]) / SCALE
    upper = np.array([3.0, 120.0, 35.0, 5.0, 1.5, 0.06, 0.03, 0.15]) / SCALE
    solution = least_squares(residual, np.array([1.6, 1, 1, 1, 0.3, 1.2, 1.1, 0.5]), bounds=(lower, upper))
    structure, contents, missed = unpack(solution.x)
    r_model, t_model = model(structure, contents)
    rmse_r = np.sqrt(np.mean((r_model[used] * (1 - missed) + missed - r) ** 2))
    rmse_t = np.nan if t is None else np.sqrt(np.mean((t_model[used] - t) ** 2))
    return structure, contents, missed, rmse_r, rmse_t


def report(name, result, measured=""):
    structure, c, missed, rmse_r, rmse_t = result
    print(f"{name:16s} {structure:6.3f} {c[0]:6.2f} {c[1]:6.2f} {c[2]:6.3f} {c[3]:6.3f} {c[4]:8.5f} {c[5]:8.5f} {missed:8.4f}    {rmse_r:.4f}  {rmse_t:.4f}  {measured}")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("spectra", nargs="?", default=PLUGIN / "spectral_data" / "measured_leaf_spectra.xml")
    parser.add_argument("--species", choices=sorted(DATASETS))
    parser.add_argument("--check", action="store_true", help="fit the LOPEX93 spectra of LeafOptics, and print the contents measured on the same leaves")
    options = parser.parse_args()
    model = Prospect()
    print(f"{'':16s}      N    Cab    Car    Ant    brown    Cw       Cm       f       RMSE_R  RMSE_T")
    if options.check:
        # measured chlorophyll a+b (ug/cm^2), equivalent water thickness and dry mass (g/cm^2): means of the first 5 leaves of each species in lopex1993metadata.xlsx
        measured = {
            "garden_lettuce": (27.2, 0.0231, 0.0019),
            "alfalfa": (43.7, 0.0113, 0.0031),
            "corn": (48.1, 0.0131, 0.0037),
            "sunflower": (41.0, 0.0191, 0.0036),
            "english_walnut": (57.7, 0.0124, 0.0066),
            "rice": (33.5, 0.0104, 0.0042),
            "soybean": (32.2, 0.0087, 0.0027),
            "wine_grape": (35.7, 0.0116, 0.0049),
            "tomato": (52.3, 0.0184, 0.0026),
        }
        spectra = load_spectra(PLUGIN / "spectral_data" / "lopex93_spectral_library.xml")
        for name, values in measured.items():
            r, t = (np.mean([spectra[f"{name}_leaf_{quantity}_{leaf:04d}"] for leaf in range(5)], axis=0) for quantity in ("reflectivity", "transmissivity"))
            report(name, fit(model, r, t, 450, None, {"dry": (TYPICAL_DRY_MASS, 0.35)}), "measured Cab %.1f Cw %.4f Cm %.4f" % values)
        return
    spectra = load_spectra(options.spectra)
    for name, settings in DATASETS.items():
        if options.species in (None, name):
            report(name, fit(model, spectra[name + "_leaf_reflectance_measured"], spectra.get(name + "_leaf_transmittance_measured"), *settings))


if __name__ == "__main__":
    main()
