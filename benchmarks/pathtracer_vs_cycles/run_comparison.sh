#!/bin/bash
#
# Build the pathtracer_vs_cycles benchmark, measure CollisionDetection ray throughput on each reference scene, export the
# scenes, and render them with Blender Cycles for comparison.
#
# Usage:
#   ./run_comparison.sh [--scenes "bean_canopy almond_tree leaf_field"] [--samples N] [--devices "CPU METAL"]
#                       [--resolution-percent P] [--work-dir DIR] [--blender PATH] [--no-throughput] [--help]
#
# Defaults: all three scenes plus leaf_field_nomask for throughput, 128 samples, CPU and METAL (METAL only on macOS),
# 100 percent of 1920x1080, work directory utilities/.scratch/pathtracer_vs_cycles (git-ignored), Blender from
# $BLENDER or /Applications/Blender.app.
#
# Results (in <work-dir>/results):
#   ray_throughput.csv                    one row per ray wave and traversal method (see main.cpp)
#   <scene>_<device>_<N>spp.png / .exr    Cycles renders (AgX PNG, scene-linear EXR)
#   <scene>_<device>_<N>spp_timing.json   Cycles timings (1-sample overhead run, total, seconds per sample)
#
# Timings are only meaningful on an otherwise idle machine; the script warns when the load average exceeds the number
# of cores.

set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" &> /dev/null && pwd)"
HELIOS_DIR="$(cd -- "${SCRIPT_DIR}/../.." &> /dev/null && pwd)"

SCENES="bean_canopy almond_tree leaf_field"
SAMPLES=128
if [[ "${OSTYPE}" == "darwin"* ]]; then
    DEVICES="CPU METAL"
else
    DEVICES="CPU"
fi
RESOLUTION_PERCENT=100
WORK_DIR="${HELIOS_DIR}/utilities/.scratch/pathtracer_vs_cycles"
BLENDER="${BLENDER:-/Applications/Blender.app/Contents/MacOS/Blender}"
RUN_THROUGHPUT=1

usage() {
    sed -n '3,22p' "$0"
    exit "${1:-0}"
}

while [ $# -gt 0 ]; do
    case "$1" in
        --scenes) SCENES="$2"; shift 2 ;;
        --samples) SAMPLES="$2"; shift 2 ;;
        --devices) DEVICES="$2"; shift 2 ;;
        --resolution-percent) RESOLUTION_PERCENT="$2"; shift 2 ;;
        --work-dir) WORK_DIR="$2"; shift 2 ;;
        --blender) BLENDER="$2"; shift 2 ;;
        --no-throughput) RUN_THROUGHPUT=0; shift ;;
        --help) usage 0 ;;
        *) echo "ERROR: unknown option $1"; usage 1 ;;
    esac
done

if [ ! -x "${BLENDER}" ]; then
    echo "ERROR: Blender executable not found at '${BLENDER}'. Pass --blender PATH or set BLENDER."
    exit 1
fi

if command -v nproc > /dev/null 2>&1; then
    CORES=$(nproc)
else
    CORES=$(sysctl -n hw.ncpu)
fi
LOAD=$(uptime | sed -E 's/.*load averages?: *([0-9.]+).*/\1/')
if awk -v load="${LOAD}" -v cores="${CORES}" 'BEGIN { exit !(load > cores) }'; then
    echo "WARNING: 1-minute load average is ${LOAD} on ${CORES} cores; timings will be inflated and noisy."
fi

BUILD_DIR="${WORK_DIR}/build"
RESULTS_DIR="${WORK_DIR}/results"
mkdir -p "${BUILD_DIR}" "${RESULTS_DIR}"

echo "Building pathtracer_vs_cycles in ${BUILD_DIR}..."
cmake -S "${SCRIPT_DIR}" -B "${BUILD_DIR}" -DCMAKE_BUILD_TYPE=Release -DENABLE_OPENMP=ON > "${BUILD_DIR}/cmake.log" 2>&1
cmake --build "${BUILD_DIR}" --target pathtracer_vs_cycles -j "${CORES}" > "${BUILD_DIR}/build.log" 2>&1

THROUGHPUT_SCENES="${SCENES}"
if [ "${RUN_THROUGHPUT}" -eq 1 ] && [[ " ${SCENES} " == *" leaf_field "* ]]; then
    THROUGHPUT_SCENES="${SCENES} leaf_field_nomask"
fi

# The executable resolves plug-in assets relative to its build directory, so run it from there.
cd "${BUILD_DIR}"
for scene in ${THROUGHPUT_SCENES}; do
    arguments=("${scene}")
    if [[ " ${SCENES} " == *" ${scene} "* ]]; then
        arguments+=(--export "${WORK_DIR}/export_${scene}")
    fi
    if [ "${RUN_THROUGHPUT}" -eq 1 ]; then
        arguments+=(--throughput --results "${RESULTS_DIR}/ray_throughput.csv")
    fi
    if [ ${#arguments[@]} -eq 1 ]; then
        continue
    fi
    echo "Helios: ${arguments[*]}"
    ./pathtracer_vs_cycles "${arguments[@]}" | grep -v "^Elapsed"
done

for scene in ${SCENES}; do
    for device in ${DEVICES}; do
        echo "Cycles: ${scene} on ${device}, ${SAMPLES} spp"
        "${BLENDER}" -b --factory-startup --python "${SCRIPT_DIR}/blender_render.py" -- "${WORK_DIR}/export_${scene}" "${RESULTS_DIR}" \
            --device "${device}" --samples "${SAMPLES}" --resolution-percent "${RESOLUTION_PERCENT}" > "${RESULTS_DIR}/${scene}_${device}_blender.log" 2>&1
        grep "BLENDER_RENDER_TIMING" "${RESULTS_DIR}/${scene}_${device}_blender.log" | sed 's/^BLENDER_RENDER_TIMING /  /'
    done
done

echo "Results in ${RESULTS_DIR}"
