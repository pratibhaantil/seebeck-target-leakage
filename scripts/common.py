"""Shared constants and helpers for all analysis scripts."""
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import r2_score

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
PROCESSED = ROOT / "data" / "processed"
RESULTS = ROOT / "results"
FIGURES = ROOT / "figures"
for folder in (RAW, PROCESSED, RESULTS, FIGURES):
    folder.mkdir(parents=True, exist_ok=True)

TEMPERATURE = 600.0        # K, condition of the tabulated coefficients
TAU = 1e-14                # s, constant relaxation time
LORENZ_0 = 2.44e-8         # V^2 K^-2, Sommerfeld value
KB_EV = 8.617333e-5        # eV K^-1
KB_OVER_E = 86.17          # microvolt K^-1
MIN_GAP = 0.05             # eV
TARGETS = ("Sn", "Sp")
SIGN = {"Sn": -1, "Sp": 1}
CARRIER = {"Sn": "n", "Sp": "p"}
# Setting chosen most often by the inner loop of the nested cross-validation
RF_FIXED = dict(max_features=0.5, min_samples_leaf=1)


def r2(y, pred):
    return float(r2_score(y, pred))


def group_folds(groups, seed, k=5):
    """Assign whole groups (e.g. reduced formulas) to k folds."""
    unique = np.unique(groups)
    fold = dict(zip(unique, np.random.RandomState(seed).permutation(len(unique)) % k))
    return np.array([fold[g] for g in groups])


def forest(seed, n_estimators=200, **params):
    settings = {**RF_FIXED, **params}
    return RandomForestRegressor(n_estimators, n_jobs=-1, random_state=seed, **settings)


def cross_predict(X, y, groups, seed, make_model=forest, folds=None):
    """Held-out predictions from grouped five-fold cross-validation."""
    folds = group_folds(groups, seed) if folds is None else folds
    out = np.empty(len(y))
    for k in np.unique(folds):
        test = folds == k
        out[test] = make_model(seed).fit(X[~test], y[~test]).predict(X[test])
    return out


def cv_scores(X, y, groups, seeds=range(3), make_model=forest):
    return [r2(y, cross_predict(X, y, groups, s, make_model)) for s in seeds]


def row(target, test, values, n, **extra):
    """One line of a results table; SD is the sample SD over repeats."""
    v = np.atleast_1d(np.asarray(values, float))
    sd = v.std(ddof=1) if len(v) > 1 else np.nan
    print(f"{target}  {test:<62s} n={n:<5d} R2={v.mean():.3f}"
          + (f" +/- {sd:.3f}" if len(v) > 1 else ""), flush=True)
    return dict(target=target, test=test, n=n, R2=v.mean(), SD=sd, **extra)


class FormulaBootstrap:
    """Bootstrap that resamples whole reduced formulas."""

    def __init__(self, groups, seed=0, n_boot=2000):
        unique, inverse = np.unique(groups, return_inverse=True)
        self.members = [np.where(inverse == i)[0] for i in range(len(unique))]
        self.rng = np.random.RandomState(seed)
        self.n_boot = n_boot

    def interval(self, statistic):
        draws = []
        for _ in range(self.n_boot):
            pick = self.rng.randint(0, len(self.members), len(self.members))
            draws.append(statistic(np.concatenate([self.members[k] for k in pick])))
        return np.nanpercentile(np.array(draws, float), [2.5, 97.5], axis=0)


# --- untrained formulas (Eq. 3 of the paper) -------------------------------
def abs_seebeck_from_power_factor(pf, sigma):
    """|S| in microvolt/K from PF (microwatt/m K^2) and sigma (S/m)."""
    return np.sqrt(pf / (sigma * 1e-6))


def lorenz_ratio(kappa_over_tau, sigma):
    """kappa_0 / (sigma T) in V^2 K^-2."""
    return kappa_over_tau * TAU / (sigma * TEMPERATURE)


def abs_seebeck_from_kappa(kappa_over_tau, sigma):
    """|S| in microvolt/K from the zero-field thermal conductivity."""
    return 1e6 * np.sqrt(np.clip(lorenz_ratio(kappa_over_tau, sigma) - LORENZ_0, 0, None))


def formula_predictions(table, target):
    c, s = CARRIER[target], SIGN[target]
    return (s * abs_seebeck_from_power_factor(table[f"PF_{c}"], table[f"sigma_{c}"]).values,
            s * abs_seebeck_from_kappa(table[f"kappa_{c}"], table[f"sigma_{c}"]).values)


def transport_inputs(table):
    """log10 of sigma, kappa_0 and PF, for the leaky models."""
    cols = ["sigma_n", "sigma_p", "kappa_n", "kappa_p", "PF_n", "PF_p"]
    return np.log10(np.maximum(table[cols].values, 1e-3))


# --- data written by 02_prepare_data.py -------------------------------------
class Monolayers:
    """The 572 monolayer semiconductors; `main` selects the 558 of the main set."""

    def __init__(self, main=True):
        table = pd.read_csv(PROCESSED / "monolayers_572.csv")
        data = np.load(PROCESSED / "features_2d.npz")
        keep = ~table.unexpected_sign.values if main else np.ones(len(table), bool)
        self.table = table[keep].reset_index(drop=True)
        self.names = [str(n) for n in data["names"]]
        self.X = data["X"][keep]                 # last column: band gap
        self.groups = self.table.formula.values
        self.y = {t: self.table[t].values for t in TARGETS}
        self.X_bulk_compatible = data["X_bulk_compatible"][keep]

    def col(self, name):
        return self.X[:, self.names.index(name)]


def load_bulk():
    """Bulk semiconductors: table, features for augmentation, features for the independent test."""
    # Exact parsing: last-digit differences can change ties between tree splits
    table = pd.read_csv(PROCESSED / "bulk_semiconductors.csv.gz", float_precision="round_trip")
    data = np.load(PROCESSED / "features_bulk.npz")
    return table, data["X_augment"], data["X_independent"]
