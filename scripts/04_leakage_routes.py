"""How transport-derived inputs reveal S (Fig. 3, Table S4)."""
import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from common import (LORENZ_0, PROCESSED, RESULTS, TARGETS, FormulaBootstrap, Monolayers,
                    abs_seebeck_from_power_factor, cross_predict, cv_scores, forest,
                    formula_predictions, group_folds, load_bulk, lorenz_ratio, r2, row,
                    transport_inputs)

RIDGE = "Ridge, log: sigma, kappa_0, PF"
PENALTIES = (1e-4, 1e-3, 1e-2, 0.1, 1, 10)


def kappa_identity(table, label, rows):
    """Regress kappa/(sigma T) on PF/sigma: slope 1 is expected for kappa_0."""
    for c in ("n", "p"):
        s2 = table[f"PF_{c}"] / (table[f"sigma_{c}"] * 1e-6) * 1e-12       # V^2/K^2
        ratio = lorenz_ratio(table[f"kappa_{c}"], table[f"sigma_{c}"])
        ok = np.isfinite(ratio) & (ratio < 1e-6)
        slope, intercept = np.polyfit(s2[ok], ratio[ok], 1)
        S = table["Sn" if c == "n" else "Sp"]
        anisotropy = table[f"PF_{c}"] / (S ** 2 * table[f"sigma_{c}"] * 1e-6)
        over = abs_seebeck_from_power_factor(table[f"PF_{c}"], table[f"sigma_{c}"]) - S.abs()
        rows.append(dict(set=label, carrier=c, n=int(ok.sum()), slope=slope, intercept=intercept,
                         correlation=np.corrcoef(s2[ok], ratio[ok])[0, 1],
                         median_PF_over_S2sigma=anisotropy.median(),
                         median_overestimate_uV_K=over.median()))


def calibrated_formula(estimate, y, groups, seed):
    """One scale factor fitted on the training folds."""
    f, out = group_folds(groups, seed), np.empty(len(y))
    for k in range(5):
        tr = f != k
        out[~tr] = (estimate[tr] @ y[tr]) / (estimate[tr] @ estimate[tr]) * estimate[~tr]
    return out


def log_ridge(P, y, groups, seed, folds=None):
    """Ridge on log10(sigma, kappa_0, PF); penalty chosen by an inner grouped 3-fold loop.

    log|S| = (log PF - log sigma)/2, so a linear model can use these inputs directly.
    """
    folds = group_folds(groups, seed) if folds is None else folds
    out = np.empty(len(y))
    make = lambda a: make_pipeline(StandardScaler(), Ridge(alpha=a))
    for k in range(5):
        train = np.where(folds != k)[0]
        inner = group_folds(groups[train], 100 + seed, 3)
        errors = [np.mean([((make(a).fit(P[train[inner != i]], y[train[inner != i]])
                             .predict(P[train[inner == i]]) - y[train[inner == i]]) ** 2).mean() for i in range(3)])
                  for a in PENALTIES]
        best = PENALTIES[int(np.argmin(errors))]
        out[folds == k] = make(best).fit(P[train], y[train]).predict(P[folds == k])
    return out


def leaky_ridge_2d(d, P):
    """Scores, difference from the formula, and the influence of the most extreme material."""
    rows, saved, forests = [], {}, np.load(RESULTS / "nested_cv_predictions.npz")
    for t in TARGETS:
        y, formula = d.y[t], formula_predictions(d.table, t)[0]
        repeats = np.array([log_ridge(P, y, d.groups, s) for s in range(3)])
        mean = repeats.mean(0)
        rf = np.mean([forests[f"{t}|leaky (sigma, kappa_0, PF)|Random forest|{s}"] for s in range(3)], 0)
        low, high = FormulaBootstrap(d.groups, 1).interval(lambda i: r2(y[i], mean[i]) - r2(y[i], formula[i]))
        extreme = np.argmax(np.abs(y - np.median(y)))
        rest = np.arange(len(y)) != extreme
        scores = [r2(y, p) for p in repeats]
        rows.append(dict(target=t, R2=np.mean(scores), SD=np.std(scores, ddof=1), MAE=np.abs(repeats - y).mean(),
                         RMSE=np.mean(np.sqrt(((repeats - y) ** 2).mean(1))),
                         ridge_minus_formula=r2(y, mean) - r2(y, formula), low=low, high=high,
                         most_extreme=f"{d.table.jid[extreme]} {d.table.formula[extreme]} ({y[extreme]:.0f})",
                         formula_without_it=r2(y[rest], formula[rest]), forest_without_it=r2(y[rest], rf[rest]),
                         ridge_without_it=r2(y[rest], mean[rest])))
        saved.update({f"{t}|{s}": p for s, p in enumerate(repeats)})
        print(rows[-1])
    pd.DataFrame(rows).to_csv(RESULTS / "leaky_ridge.csv", index=False)
    np.savez_compressed(RESULTS / "leaky_ridge_predictions.npz", **saved)
    return {r["target"]: r for r in rows}


def main():
    d = Monolayers()
    P = transport_inputs(d.table)
    n = len(d.table)

    print("--- 2D semiconductors")
    ridge, rows = leaky_ridge_2d(d, P), []
    for t in TARGETS:
        y = d.y[t]
        by_pf, by_kappa = formula_predictions(d.table, t)
        rows.append(row(t, "formula sqrt(PF/sigma)", r2(y, by_pf), n))
        rows.append(row(t, "formula sqrt(kappa_0/(sigma T) - L0)", r2(y, by_kappa), n))
        rows.append(row(t, "formula sqrt(PF/sigma), one fitted scale",
                        [r2(y, calibrated_formula(by_pf, y, d.groups, s)) for s in range(3)], n))
        for label, cols in (("RF: sigma", [0, 1]), ("RF: PF", [4, 5]), ("RF: sigma, kappa_0", [0, 1, 2, 3]),
                            ("RF: sigma, PF", [0, 1, 4, 5]), ("RF: sigma, kappa_0, PF", list(range(6)))):
            rows.append(row(t, label, cv_scores(P[:, cols], y, d.groups), n))
        rows.append(dict(target=t, test=RIDGE, n=n, R2=ridge[t]["R2"], SD=ridge[t]["SD"]))
    pd.DataFrame(rows).to_csv(RESULTS / "leakage_routes_2d.csv", index=False)

    share = {c: float((lorenz_ratio(d.table[f"kappa_{c}"], d.table[f"sigma_{c}"]) > 2.6e-8).mean()) for c in "np"}
    print("share of monolayers with kappa/(sigma T) > 2.6e-8 V^2/K^2:", share)

    print("--- what is the tabulated thermal conductivity?")
    bulk, _, X_ind = load_bulk()
    identity = []
    kappa_identity(d.table, "2D", identity)
    kappa_identity(bulk, "bulk", identity)
    identity = pd.DataFrame(identity)
    identity.to_csv(RESULTS / "kappa_identity.csv", index=False)
    print(identity.to_string())
    metals = pd.read_csv(PROCESSED / "bulk_metals_lorenz.csv").lorenz_ratio
    print(f"bulk metals: median {metals.median():.3e}, Sommerfeld value {LORENZ_0:.2e} V^2/K^2")

    print("--- independent bulk semiconductors (no shared formula)")
    use = (~bulk.shares_formula_with_2d & (bulk.Sn < 0) & (bulk.Sp > 0)).values
    b, X = bulk[use].reset_index(drop=True), X_ind[use]
    layered = (b.dimensionality == "2D-bulk").values
    folds = group_folds(b.formula.values, 0)
    rows = []
    for t in TARGETS:
        y = b[t].values
        by_pf, by_kappa = formula_predictions(b, t)
        predictions = {
            "formula sqrt(PF/sigma)": by_pf, "formula sqrt(kappa_0/(sigma T) - L0)": by_kappa,
            "RF: sigma, kappa_0, PF": cross_predict(
                transport_inputs(b), y, None, 0, lambda s: forest(s, 150), folds),
            RIDGE: log_ridge(transport_inputs(b), y, b.formula.values, 0, folds),
            "RF: composition, structure, gap": cross_predict(
                X, y, None, 0, lambda s: forest(s, 150, max_features=0.25), folds)}
        for label, p in predictions.items():
            for name, m in (("all", np.ones(len(y), bool)), ("layered", layered)):
                rows.append(row(t, label, r2(y[m], p[m]), int(m.sum()), set=name))
    pd.DataFrame(rows).to_csv(RESULTS / "independent_bulk_test.csv", index=False)


if __name__ == "__main__":
    main()
