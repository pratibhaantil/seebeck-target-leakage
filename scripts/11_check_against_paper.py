"""Compare regenerated results with the values printed in the paper."""
import sys

import pandas as pd

from common import RESULTS


def main():
    cv = pd.read_csv(RESULTS / "nested_cv_scores.csv").groupby(["inputs", "model", "target"]).R2.mean()
    two = pd.read_csv(RESULTS / "leakage_routes_2d.csv").set_index(["test", "target"]).R2.sort_index()
    bulk = pd.read_csv(RESULTS / "independent_bulk_test.csv").set_index(["set", "test", "target"]).R2.sort_index()
    rob = pd.read_csv(RESULTS / "robustness.csv").set_index(["test", "target"]).R2.sort_index()
    aug = pd.read_csv(RESULTS / "bulk_augmentation_differences.csv")
    lime = pd.read_csv(RESULTS / "lime_vs_shap.csv").set_index("target")
    leaky, gap = "leaky (sigma, kappa_0, PF)", "composition + structure + gap"
    kappa, clean = "formula sqrt(kappa_0/(sigma T) - L0)", "RF: composition, structure, gap"
    # (description, regenerated Sn, Sp, paper Sn, Sp)
    checks = [("formula sqrt(PF/sigma)", cv["formula sqrt(PF/sigma)", "none"], 0.84, 0.86),
              ("formula from kappa_0", two[kappa], 0.82, 0.85),
              ("leaky random forest", cv[leaky, "Random forest"], 0.72, 0.81),
              ("leaky ridge, log inputs", two["Ridge, log: sigma, kappa_0, PF"], 0.86, 0.90),
              ("random forest, with gap", cv[gap, "Random forest"], 0.27, 0.26),
              ("XGBoost, with gap", cv[gap, "XGBoost"], 0.22, 0.28),
              ("Ridge, with gap", cv[gap, "Ridge"], 0.22, 0.15),
              ("SVR, with gap", cv[gap, "SVR"], 0.14, 0.12),
              ("random forest, no gap", cv["composition + structure", "Random forest"], 0.25, 0.19),
              ("band gap only", cv["band gap only", "Random forest"], -0.12, 0.03),
              ("RF: sigma, kappa_0", two["RF: sigma, kappa_0"], 0.69, 0.77),
              ("bulk: formula", bulk["all", "formula sqrt(PF/sigma)"], 0.96, 0.94),
              ("bulk: leaky RF", bulk["all", "RF: sigma, kappa_0, PF"], 0.95, 0.93),
              ("bulk: leakage-free RF", bulk["all", clean], 0.59, 0.65),
              ("layered bulk: leakage-free RF", bulk["layered", clean], 0.42, 0.57),
              ("structure prototypes held out", rob["grouped by structure prototype"], 0.16, 0.11),
              ("anion families held out", rob["anion families held out, pooled"], 0.13, 0.02),
              ("gain, shared bulk formulas kept",
               aug[aug.comparison.str.startswith("(+ bulk, shared formulas kept")].set_index("target").delta_R2, 0.07, 0.07),
              ("SHAP-LIME rank correlation", lime.rank_correlation_with_shap, 0.95, 0.92)]
    tolerance, failed = 0.02, 0
    print(f"{'quantity':<34s}{'Sn':>8s}{'paper':>8s}{'Sp':>8s}{'paper':>8s}")
    for name, new, sn, sp in checks:
        ok = abs(new["Sn"] - sn) <= tolerance and abs(new["Sp"] - sp) <= tolerance
        failed += not ok
        print(f"{name:<34s}{new['Sn']:8.3f}{sn:8.2f}{new['Sp']:8.3f}{sp:8.2f}   {'ok' if ok else 'DIFFERS'}")
    print(f"\n{len(checks) - failed} of {len(checks)} agree within {tolerance}")
    sys.exit(bool(failed))


if __name__ == "__main__":
    main()
