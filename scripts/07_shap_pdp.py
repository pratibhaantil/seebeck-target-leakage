"""SHAP values and partial dependence, on held-out materials only (Figs. 5 and 6)."""
import numpy as np
import shap

from common import RESULTS, TARGETS, Monolayers, forest, group_folds


def main():
    d = Monolayers()
    folds, out = group_folds(d.groups, 0), {}
    for t in TARGETS:
        y = d.y[t]
        models = [forest(0).fit(d.X[folds != k], y[folds != k]) for k in range(5)]
        values, per_fold = np.zeros(d.X.shape), []
        for k, m in enumerate(models):
            v = shap.TreeExplainer(m).shap_values(d.X[folds == k], check_additivity=False)
            values[folds == k] = v
            per_fold.append(np.abs(v).mean(0))
        out[f"shap|{t}"] = values
        ranks = np.argsort(np.argsort(per_fold, axis=1), axis=1)
        stability = np.corrcoef(ranks)[np.triu_indices(5, 1)].mean()
        importance = np.abs(values).mean(0)
        order = np.argsort(-importance)
        print(f"{t}: rank stability across folds {stability:.2f}")
        for j in order[:10]:
            print(f"   {d.names[j]:<28s}{importance[j]:6.2f} uV/K")
        for j in order[:3]:
            grid = np.linspace(*np.percentile(d.X[:, j], [5, 95]), 25)
            curves = []
            for k, m in enumerate(models):
                Z, curve = d.X[folds == k].copy(), []
                for value in grid:
                    Z[:, j] = value
                    curve.append(m.predict(Z).mean())
                curves.append(curve)
            out[f"pdp|{t}|{d.names[j]}|grid"] = grid
            out[f"pdp|{t}|{d.names[j]}|curves"] = np.array(curves)
    np.savez_compressed(RESULTS / "shap_pdp.npz", **out)


if __name__ == "__main__":
    main()
