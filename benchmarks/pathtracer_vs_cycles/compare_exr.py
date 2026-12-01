# Compare two linear EXR renders of the same view region by region. Run with Blender's Python, which can read EXR files:
#
#   blender -b --factory-startup --python compare_exr.py -- <helios.exr> <cycles.exr> [--grid N] [--expected R G B]
#                                                            [--region X0 Y0 X1 Y1]
#
# Prints, for the whole image and for each cell of an N x N grid (default 4), the mean linear radiance of both images and their
# relative difference, and the per-cell difference in units of a "standard error" estimated from the pixel-to-pixel scatter of
# both images. That scatter includes the structure of the image, not only Monte Carlo noise, so it is a rough scale and not a
# test of significance; estimate the noise by rendering with two seeds. With --expected, also compares the whole-image means with a
# known radiance (for a scene of uniform radiance). With --region, only the pixel rectangle from column X0 and row Y0 up to (not
# including) X1 and Y1 is compared, rows counted from the top of the image; cells are numbered [row, column] from the top left.
# Writes the same as JSON on a line starting "COMPARE_EXR ".

import argparse
import json
import math
import os
import sys

import bpy
import numpy


def load(path):
    if not os.path.exists(path):
        raise SystemExit(f"ERROR (compare_exr.py): {path} does not exist.")
    image = bpy.data.images.load(os.path.abspath(path))
    image.colorspace_settings.name = "Non-Color"
    width, height = image.size
    # Blender stores rows from the bottom of the image up; flip them so that row 0 is the top
    pixels = numpy.array(image.pixels[:], dtype=numpy.float64).reshape(height, width, 4)[::-1, :, :3]
    return pixels


def statistics(pixels):
    count = pixels.shape[0] * pixels.shape[1]
    mean = pixels.reshape(-1, 3).mean(axis=0)
    standard_error = pixels.reshape(-1, 3).std(axis=0) / math.sqrt(max(count - 1, 1))
    return mean, standard_error


def main():
    if "--" not in sys.argv:
        raise SystemExit("ERROR (compare_exr.py): pass arguments after '--'.")
    parser = argparse.ArgumentParser(prog="compare_exr.py")
    parser.add_argument("helios_exr")
    parser.add_argument("cycles_exr")
    parser.add_argument("--grid", type=int, default=4)
    parser.add_argument("--expected", type=float, nargs=3, default=None)
    parser.add_argument("--region", type=int, nargs=4, default=None, metavar=("X0", "Y0", "X1", "Y1"))
    arguments = parser.parse_args(sys.argv[sys.argv.index("--") + 1:])

    helios = load(arguments.helios_exr)
    cycles = load(arguments.cycles_exr)
    if helios.shape != cycles.shape:
        raise SystemExit(f"ERROR (compare_exr.py): the images are {helios.shape[1]}x{helios.shape[0]} and {cycles.shape[1]}x{cycles.shape[0]}; render both at the same resolution.")
    if arguments.region is not None:
        x0, y0, x1, y1 = arguments.region
        if not (0 <= x0 < x1 <= helios.shape[1] and 0 <= y0 < y1 <= helios.shape[0]):
            raise SystemExit(f"ERROR (compare_exr.py): the region {arguments.region} does not lie within the {helios.shape[1]}x{helios.shape[0]} image.")
        helios = helios[y0:y1, x0:x1]
        cycles = cycles[y0:y1, x0:x1]

    result = {"resolution": [helios.shape[1], helios.shape[0]]}
    helios_mean, helios_error = statistics(helios)
    cycles_mean, cycles_error = statistics(cycles)
    result["whole_image"] = {"helios_mean": helios_mean.tolist(), "cycles_mean": cycles_mean.tolist(), "relative_difference": ((helios_mean - cycles_mean) / numpy.maximum(cycles_mean, 1e-12)).tolist()}
    if arguments.expected is not None:
        expected = numpy.array(arguments.expected)
        result["whole_image"]["helios_vs_expected"] = ((helios_mean - expected) / expected).tolist()
        result["whole_image"]["cycles_vs_expected"] = ((cycles_mean - expected) / expected).tolist()

    cells = []
    height, width = helios.shape[0], helios.shape[1]
    for row in range(arguments.grid):
        for column in range(arguments.grid):
            rows = slice(row * height // arguments.grid, (row + 1) * height // arguments.grid)
            columns = slice(column * width // arguments.grid, (column + 1) * width // arguments.grid)
            h_mean, h_error = statistics(helios[rows, columns])
            c_mean, c_error = statistics(cycles[rows, columns])
            combined_error = numpy.sqrt(h_error ** 2 + c_error ** 2)
            cells.append({"cell": [row, column], "helios_mean": h_mean.tolist(), "cycles_mean": c_mean.tolist(),
                          "relative_difference": ((h_mean - c_mean) / numpy.maximum(c_mean, 1e-12)).tolist(),
                          "difference_in_standard_errors": ((h_mean - c_mean) / numpy.maximum(combined_error, 1e-12)).tolist()})
    result["cells"] = cells

    print("whole image: Helios " + " ".join(f"{v:.5g}" for v in helios_mean) + ", Cycles " + " ".join(f"{v:.5g}" for v in cycles_mean)
          + ", relative difference " + " ".join(f"{v:+.4f}" for v in result["whole_image"]["relative_difference"]))
    if arguments.expected is not None:
        print("  vs expected: Helios " + " ".join(f"{v:+.4f}" for v in result["whole_image"]["helios_vs_expected"]) + ", Cycles " + " ".join(f"{v:+.4f}" for v in result["whole_image"]["cycles_vs_expected"]))
    for cell in cells:
        print(f"  cell {cell['cell']}: relative difference " + " ".join(f"{v:+.4f}" for v in cell["relative_difference"]) + "  (" + " ".join(f"{v:+.1f}" for v in cell["difference_in_standard_errors"]) + " SE)")
    print("COMPARE_EXR " + json.dumps(result))


main()
