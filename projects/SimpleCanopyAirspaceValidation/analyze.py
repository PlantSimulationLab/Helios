"""Summarize airspace_benchmark.csv written by SimpleCanopyAirspaceValidation.

Usage: python3 analyze.py results/airspace_benchmark.csv

For each scene and condition, compares simplecanopy's proxies (S*) with the leaf-resolved canopy (R*):
  dTac      canopy air temperature excess T_ac - T_ref, S1 vs R1 (and the old weighting S1w, the old ground R1lowest)
  feedback  the change the airspace makes, (S1 - S0) vs (R1 - R0), for transpiration E, photosynthesis A, leaf T
  absolute  S1 vs R1 and S0 vs R0 errors in E and A
  wind      S1star* - R1: the proxies' leaf exchange in R1's canopy air, with the proxies' own wind (crown-center
            profile), the plant's effective leaf wind, and the sunlit/shaded effective leaf wind
and checks the proposed acceptance criteria:
  feedback (S1 - S0) within +/-20% of (R1 - R0) for E and A (when the airspace changes R by at least 1%),
  |dTac(S1) - dTac(R1)| < max(0.3 K, 15% of dTac(R1)),
  coupling does not worsen the absolute E or A error by more than 2 percentage points.
"""

import csv
import sys
from collections import defaultdict

T_REF = 303.0


def pct(value, reference):
    return 100.0 * (value - reference) / reference


def main(path):
    rows = defaultdict(dict)
    with open(path) as f:
        for row in csv.DictReader(f):
            key = (row["model"], int(float(row["hour"])), float(row["wind_speed"]), float(row["air_humidity"]))
            rows[key][row["variant"]] = {k: (float(v) if k not in ("model", "variant") else v) for k, v in row.items()}

    failures = []
    wind_summary = defaultdict(list)
    for key in sorted(rows):
        v = rows[key]
        R0, R1, R1l, S0, S1, S1w = (v[n] for n in ("R0", "R1", "R1lowest", "S0", "S1", "S1w"))
        Ss, Sp, Sc = (v[n] for n in ("S1star", "S1star_windplant", "S1star_windclass"))
        model, hour, wind, rh = key
        print(f"\n{model} hour {hour}  u {wind} m/s  RH {rh}   LAI {R1['LAI']:.2f}  leaves {R1['lowest_leaf']:.2f}-{R1['canopy_height']:.2f} m")

        dT_R1, dT_S1 = R1["T_ac_K"] - T_REF, S1["T_ac_K"] - T_REF
        print(f"  dTac (K)        R1 {dT_R1:+.3f}  S1 {dT_S1:+.3f}  | old weighting S1w {S1w['T_ac_K'] - T_REF:+.3f}  | ground at lowest leaf R1lowest {R1l['T_ac_K'] - T_REF:+.3f}")
        print(f"  RH_ac           R1 {R1['RH_ac']:.3f}  S1 {S1['RH_ac']:.3f}  (ref {rh})   r_a R1 {R1['r_a_s_m']:.1f} S1 {S1['r_a_s_m']:.1f} s/m  zeta R1 {R1['zeta']:+.3f} S1 {S1['zeta']:+.3f}")

        for quantity, label, scale in (("E_mol_s", "E (mmol/s)", 1000.0), ("A_umol_s", "A (umol/s)", 1.0)):
            ref_feedback = R1[quantity] - R0[quantity]
            sc_feedback = S1[quantity] - S0[quantity]
            ratio = sc_feedback / ref_feedback if ref_feedback != 0 else float("nan")
            err_S0 = pct(S0[quantity], R0[quantity])
            err_S1 = pct(S1[quantity], R1[quantity])
            print(f"  {label:<14} feedback R1-R0 {scale * ref_feedback:+.4f} ({pct(R1[quantity], R0[quantity]):+.1f}%)  S1-S0 {scale * sc_feedback:+.4f} ({pct(S1[quantity], S0[quantity]):+.1f}%)  ratio {ratio:.2f}"
                  f" | abs error S0 {err_S0:+.1f}%  S1 {err_S1:+.1f}%  S1w {pct(S1w[quantity], R1[quantity]):+.1f}%  | R1lowest vs R1 {pct(R1l[quantity], R1[quantity]):+.1f}%")
            print(f"  {'':<14} in R1's air: proxy wind {pct(Ss[quantity], R1[quantity]):+.1f}%  plant leaf wind {pct(Sp[quantity], R1[quantity]):+.1f}%  sunlit/shaded leaf wind {pct(Sc[quantity], R1[quantity]):+.1f}%"
                  f"   (S0 vs R0, uniform wind: {err_S0:+.1f}%)")
            wind_summary[label].append((err_S0, pct(Ss[quantity], R1[quantity]), pct(Sp[quantity], R1[quantity]), pct(Sc[quantity], R1[quantity])))
            if abs(pct(R1[quantity], R0[quantity])) >= 1.0 and not (0.8 <= ratio <= 1.2):
                failures.append(f"{key}: {label} feedback ratio {ratio:.2f}")
            if abs(err_S1) - abs(err_S0) > 2.0:
                failures.append(f"{key}: {label} abs error {err_S0:+.1f}% -> {err_S1:+.1f}%")
        print(f"  T_leaf (K)      feedback R1-R0 {R1['T_leaf_K'] - R0['T_leaf_K']:+.3f}  S1-S0 {S1['T_leaf_K'] - S0['T_leaf_K']:+.3f} | S1 - R1 {S1['T_leaf_K'] - R1['T_leaf_K']:+.3f}")

        if abs(dT_S1 - dT_R1) > max(0.3, 0.15 * abs(dT_R1)):
            failures.append(f"{key}: dTac S1 {dT_S1:+.3f} vs R1 {dT_R1:+.3f}")

    print("\nWind test, mean error over all cases (%):  S0 vs R0 (uniform wind) | in R1's air with: proxy wind | plant leaf wind | sunlit/shaded leaf wind")
    for label, values in wind_summary.items():
        n = len(values)
        means = [sum(v[i] for v in values) / n for i in range(4)]
        print(f"  {label:<12} " + " | ".join(f"{m:+.2f}" for m in means))

    print("\nAcceptance:", "all criteria met" if not failures else f"{len(failures)} failure(s)")
    for failure in failures:
        print("  " + failure)


if __name__ == "__main__":
    main(sys.argv[1])
