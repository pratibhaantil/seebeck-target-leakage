"""Do bulk data improve 2D predictions? With and without shared formulas (Fig. 4b)."""
import numpy as np
import pandas as pd

from common import (RESULTS, TARGETS, FormulaBootstrap, Monolayers, cross_predict, forest,
                    load_bulk, r2, row)


def main():
    d = Monolayers()
    bulk, X_bulk, _ = load_bulk()
    shared = bulk.shares_formula_with_2d.values
    X = d.X_bulk_compatible
    boot = FormulaBootstrap(d.groups, seed=3)
    print(f"{shared.sum()} bulk materials share a formula with the 2D data; "
          f"{np.isin(d.groups, bulk.formula).sum()} of {len(X)} monolayers have a bulk match")
    scores, differences, average = [], [], {}
    for t in TARGETS:
        y, y_bulk = d.y[t], bulk[t].values
        clean = forest(0).fit(X_bulk[~shared], y_bulk[~shared]).predict(X)
        leaky = forest(0).fit(X_bulk, y_bulk).predict(X)
        print(f"{t} bulk model alone: R2={r2(y, clean):.2f}, r={np.corrcoef(clean, y)[0, 1]:.2f}, "
              f"mean offset={np.mean(clean - y):.0f} uV/K")
        for label, Z in (("2D only", X), ("+ bulk, shared formulas removed", np.c_[X, clean]),
                         ("+ bulk, shared formulas kept", np.c_[X, leaky])):
            p = [cross_predict(Z, y, d.groups, s) for s in range(3)]
            average[t, label] = np.mean(p, 0)
            scores.append(row(t, label, [r2(y, q) for q in p], len(y)))
        for a, b in (("+ bulk, shared formulas removed", "2D only"),
                     ("+ bulk, shared formulas kept", "+ bulk, shared formulas removed")):
            pa, pb = average[t, a], average[t, b]
            lo, hi = boot.interval(lambda i: r2(y[i], pa[i]) - r2(y[i], pb[i]))
            differences.append(dict(target=t, comparison=f"({a}) minus ({b})",
                                    delta_R2=r2(y, pa) - r2(y, pb), low=lo, high=hi))
    pd.DataFrame(scores).to_csv(RESULTS / "bulk_augmentation.csv", index=False)
    pd.DataFrame(differences).to_csv(RESULTS / "bulk_augmentation_differences.csv", index=False)
    np.savez_compressed(RESULTS / "bulk_augmentation_predictions.npz",
                        **{f"{t}|{k}": v for (t, k), v in average.items()})
    print(pd.DataFrame(differences).round(3).to_string())


if __name__ == "__main__":
    main()
