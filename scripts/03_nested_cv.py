"""Nested, formula-grouped cross-validation (Table 2, Figs. 2 and 4a). About 20 min on 2 cores.

Finished parts are kept in results/checkpoints/, so a stopped run continues where it left off.
Delete that folder to start again, for example after changing the data or the settings.
"""
import json

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVR
from sklearn.ensemble import RandomForestRegressor
from xgboost import XGBRegressor

from common import RESULTS, TARGETS, Monolayers, formula_predictions, group_folds, r2

GRID = {
    "Ridge": [dict(alpha=a) for a in (1, 10, 30, 100, 300, 1000)],
    "SVR": [dict(C=c, gamma=g, epsilon=5) for c in (30, 100, 300) for g in (0.001, 0.003, 0.01)],
    "Random forest": [dict(max_features=f, min_samples_leaf=m) for f in (0.2, 0.5) for m in (1, 3, 6)],
    "XGBoost": [dict(max_depth=d, learning_rate=0.04, min_child_weight=w, reg_lambda=l)
                for d, w, l in ((2, 1, 1), (3, 1, 1), (3, 5, 5), (4, 3, 3), (5, 5, 5), (6, 3, 3))]}


def leaky_inputs(t):
    """sigma on a log scale; kappa_0/tau (in 1e14) and PF as tabulated."""
    return np.c_[np.log10(t.sigma_n), np.log10(t.sigma_p), t.kappa_n / 1e14, t.kappa_p / 1e14, t.PF_n, t.PF_p]


def make(name, params, seed):
    if name == "Ridge":
        return make_pipeline(StandardScaler(), Ridge(**params))
    if name == "SVR":
        return make_pipeline(StandardScaler(), SVR(**params))
    if name == "Random forest":
        return RandomForestRegressor(200, n_jobs=-1, random_state=seed, **params)
    return XGBRegressor(n_estimators=300, subsample=0.8, colsample_bytree=0.4, n_jobs=-1,
                        random_state=seed, verbosity=0, **params)


def nested(name, X, y, groups, seed):
    """Outer loop: 5 folds for scoring. Inner loop: 3 folds for choosing settings."""
    outer, out, chosen = group_folds(groups, seed, 5), np.empty(len(y)), []
    for k in range(5):
        train, test = np.where(outer != k)[0], np.where(outer == k)[0]
        inner = group_folds(groups[train], 100 + seed, 3)
        errors = []
        for p in GRID[name]:
            fold_errors = []
            for i in range(3):
                a, b = train[inner != i], train[inner == i]
                pred = make(name, p, seed).fit(X[a], y[a]).predict(X[b])
                fold_errors.append(((pred - y[b]) ** 2).mean())
            errors.append(np.mean(fold_errors))
        best = GRID[name][int(np.argmin(errors))]
        chosen.append(best)
        out[test] = make(name, best, seed).fit(X[train], y[train]).predict(X[test])
    return out, chosen


def nested_saved(target, label, name, X, y, groups, seed):
    """nested(), or its stored result if this part was already finished."""
    folder = RESULTS / "checkpoints"
    folder.mkdir(exist_ok=True)
    slug = "".join(c if c.isalnum() else "_" for c in f"{target}_{label}_{name}_{seed}")
    path = folder / f"{slug}.json"
    if path.exists():
        saved = json.loads(path.read_text())
        return np.array(saved["prediction"]), saved["settings"]
    prediction, chosen = nested(name, X, y, groups, seed)
    path.write_text(json.dumps(dict(prediction=prediction.tolist(), settings=chosen)))
    return prediction, chosen


def main():
    d = Monolayers()
    inputs = {"composition + structure": d.X[:, :-1], "composition + structure + gap": d.X,
              "band gap only": d.X[:, -1:], "leaky (sigma, kappa_0, PF)": leaky_inputs(d.table)}
    rows, settings, preds = [], [], {}
    for name in GRID:
        for label, X in inputs.items():
            if name != "Random forest" and label in ("band gap only", "leaky (sigma, kappa_0, PF)"):
                continue
            for t in TARGETS:
                for seed in range(3):
                    p, chosen = nested_saved(t, label, name, X, d.y[t], d.groups, seed)
                    preds[f"{t}|{label}|{name}|{seed}"] = p
                    settings += [dict(target=t, inputs=label, model=name, repeat=seed, **c) for c in chosen]
                    e = d.y[t] - p
                    rows.append(dict(target=t, inputs=label, model=name, repeat=seed, R2=r2(d.y[t], p),
                                     MAE=np.abs(e).mean(), RMSE=np.sqrt((e ** 2).mean())))
                print(t, label, name, round(np.mean([x["R2"] for x in rows[-3:]]), 3), flush=True)
    for t in TARGETS:
        p = formula_predictions(d.table, t)[0]
        e = d.y[t] - p
        rows.append(dict(target=t, inputs="formula sqrt(PF/sigma)", model="none", repeat=0, R2=r2(d.y[t], p),
                         MAE=np.abs(e).mean(), RMSE=np.sqrt((e ** 2).mean())))
    pd.DataFrame(rows).to_csv(RESULTS / "nested_cv_scores.csv", index=False)
    pd.DataFrame(settings).to_csv(RESULTS / "nested_cv_settings.csv", index=False)
    np.savez_compressed(RESULTS / "nested_cv_predictions.npz", **preds)
    print(pd.DataFrame(rows).groupby(["target", "inputs", "model"])[["R2", "MAE", "RMSE"]].mean().round(3))


if __name__ == "__main__":
    main()
