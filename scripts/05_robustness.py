"""Robustness of the leakage-free model (Table 3, Table S3, Fig. 4c)."""
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.ensemble import ExtraTreesRegressor, HistGradientBoostingRegressor
from sklearn.kernel_ridge import KernelRidge
from sklearn.neighbors import KNeighborsRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from common import (KB_OVER_E, RESULTS, SIGN, TARGETS, Monolayers, cross_predict, cv_scores,
                    forest, formula_predictions, group_folds, r2, row, transport_inputs)

FAMILIES = {"halide": "F Cl Br I", "chalcogenide": "S Se Te", "oxide": "O", "pnictide": "N P As Sb Bi"}
ALGORITHMS = {
    "extra trees": lambda s: ExtraTreesRegressor(300, max_features=0.5, min_samples_leaf=2,
                                                 n_jobs=-1, random_state=s),
    "histogram gradient boosting": lambda s: HistGradientBoostingRegressor(
        max_iter=150, learning_rate=0.05, max_leaf_nodes=8, min_samples_leaf=10,
        l2_regularization=5, random_state=s),
    "kernel ridge regression": lambda s: make_pipeline(
        StandardScaler(), KernelRidge(kernel="rbf", alpha=1, gamma=0.002)),
    "k nearest neighbours": lambda s: make_pipeline(
        StandardScaler(), KNeighborsRegressor(10, weights="distance"))}


def anion_family(d):
    share = np.zeros((len(d.X), len(FAMILIES)))
    for i, members in enumerate(FAMILIES.values()):
        for e in members.split():
            if f"fraction of {e}" in d.names:
                share[:, i] += d.col(f"fraction of {e}")
    names = np.array(list(FAMILIES))
    return np.where(share.max(1) > 0, names[share.argmax(1)], "other")


def chemical_system(formula):
    return "-".join(sorted(x.rstrip("0123456789") for x in formula.split()))


def prototype(space_group, formula):
    return f"{space_group}|" + "-".join(sorted("".join(filter(str.isdigit, x)) for x in formula.split()))


def robustness(d):
    rows, n, gap = [], len(d.X), d.X[:, -1]
    t_ = d.table
    system = np.array([chemical_system(f) for f in d.groups])
    proto = np.array([prototype(s, f) for s, f in zip(t_.space_group, d.groups)])
    family = anion_family(d)
    dense = [i for i, c in enumerate(d.names) if not c.startswith("fraction of")]
    cluster = KMeans(10, n_init=10, random_state=0).fit_predict(StandardScaler().fit_transform(d.X[:, dense]))
    print(f"{len(set(system))} chemical systems, {len(set(proto))} prototypes")
    for t in TARGETS:
        y = d.y[t]

        def subset(label, m, X=d.X):
            rows.append(row(t, label, cv_scores(X[m], y[m], d.groups[m]), int(m.sum())))

        every = np.ones(n, bool)
        rows.append(row(t, "main set, ten repeats", cv_scores(d.X, y, d.groups, range(10)), n))
        rows.append(row(t, "main set, three repeats", cv_scores(d.X, y, d.groups), n))
        subset("without magnetic materials", ~t_.magnetic.values)
        subset("without rare earths and actinides", ~t_.rare_earth_or_actinide.values)
        for g in (0.1, 0.25, 0.5, 1.0):
            subset(f"band gap > {g} eV", gap > g)
        clipped = np.clip(y, *np.percentile(y, [1, 99]))
        rows.append(row(t, "target clipped at 1st and 99th percentiles", cv_scores(d.X, clipped, d.groups), n))
        for name, make in ALGORITHMS.items():
            mu = y.mean()
            rows.append(row(t, name, [r2(y, cross_predict(d.X, y - mu, d.groups, s, make) + mu)
                                      for s in range(3)], n))
        subset("ln(cell height) added", every, np.c_[d.X, np.log(t_.cell_height)])
        rows.append(row(t, "random split, formulas not grouped",
                        [r2(y, cross_predict(d.X, y, None, s, folds=np.random.RandomState(s).permutation(n) % 5))
                         for s in range(3)], n))
        rows.append(row(t, "grouped by chemical system", cv_scores(d.X, y, system), n))
        rows.append(row(t, "grouped by structure prototype", cv_scores(d.X, y, proto), n))
        rows.append(row(t, "descriptor clusters held out", r2(y, cross_predict(d.X, y, None, 0, folds=cluster)), n))
        p = cross_predict(d.X, y, None, 0, folds=family)
        rows.append(row(t, "anion families held out, pooled", r2(y, p), n))
        for f in FAMILIES:
            m = family == f
            rows.append(row(t, f"anion family held out: {f}", r2(y[m], p[m]), int(m.sum())))
    pd.DataFrame(rows).to_csv(RESULTS / "robustness.csv", index=False)


def exclusion_rules():
    a, rows = Monolayers(main=False), []
    for t in TARGETS:
        y, formula, leaky = a.y[t], formula_predictions(a.table, t)[0], transport_inputs(a.table)
        for rule, m in (("none removed", np.ones(len(y), bool)), ("gap <= 0.25 eV removed", a.X[:, -1] > 0.25),
                        ("14 unexpected signs removed", ~a.table.unexpected_sign.values)):
            n, g = int(m.sum()), a.groups[m]
            rows.append(row(t, f"{rule} | formula", r2(y[m], formula[m]), n))
            rows.append(row(t, f"{rule} | leaky RF", cv_scores(leaky[m], y[m], g), n))
            rows.append(row(t, f"{rule} | leakage-free RF", cv_scores(a.X[m], y[m], g), n))
    pd.DataFrame(rows).to_csv(RESULTS / "exclusion_rules.csv", index=False)


def doping_conventions(d):
    """Shift all targets to one sheet density (upper bound, Eq. 6) and retrain."""
    rows = []
    heights = {"full cell height": d.table.cell_height.values,
               "layer thickness + 3.4 A": d.table.layer_thickness.values + 3.4}
    for label, h in heights.items():
        sheet = h * 1e-8 * 1e20 / 1e13
        print(f"{label}: median sheet density {np.median(sheet):.2f}e13 cm^-2, "
              f"5-95% {np.percentile(sheet, 5):.2f}-{np.percentile(sheet, 95):.2f}")
        for t in TARGETS:
            y = d.y[t] + SIGN[t] * KB_OVER_E * np.log(h / np.median(h))
            rows.append(row(t, f"common sheet density, {label}", cv_scores(d.X, y, d.groups), len(y)))
    pd.DataFrame(rows).to_csv(RESULTS / "doping_conventions.csv", index=False)


# InSe, CdInGaS4, TbH2Br, AgInP2Se6, CuBr and KAgSe; see direction_across_vacuum() in step 9
REVERSED_BY_VACUUM = ["JVASP-6079", "JVASP-28112", "JVASP-28115", "JVASP-75089", "JVASP-60261", "JVASP-8867"]


def in_plane_target(d):
    """Replace the tabulated mean over three directions by the conductivity-weighted value.

    The tabulated S averages both in-plane directions and the one across the vacuum.
    sqrt(PF/sigma) weights each direction by its conductivity, so it is close to the in-plane S.
    """
    rows = []
    for t in TARGETS:
        rows.append(row(t, "conductivity-weighted target", cv_scores(d.X, formula_predictions(d.table, t)[0], d.groups), len(d.X)))
        # The six materials whose sign is reversed only by the direction across the vacuum
        full = Monolayers(main=False)
        keep = (~full.table.unexpected_sign | full.table.jid.isin(REVERSED_BY_VACUUM)).values
        rows.append(row(t, "conductivity-weighted target, six materials restored",
                        cv_scores(full.X[keep], formula_predictions(full.table, t)[0][keep], full.groups[keep]), int(keep.sum())))
    pd.DataFrame(rows).to_csv(RESULTS / "in_plane_target.csv", index=False)


def learning_curve(d):
    rows = []
    for t in TARGETS:
        for s in range(3):
            fold = group_folds(d.groups, s)
            for fraction in (0.2, 0.4, 0.6, 0.8, 1.0):
                out, sizes = np.empty(len(fold)), []
                for k in range(5):
                    train = np.where(fold != k)[0]
                    unique = np.unique(d.groups[train])
                    order = np.random.RandomState(s * 10 + k).permutation(unique)
                    chosen = set(order[:int(round(fraction * len(unique)))])
                    use = np.array([i for i in train if d.groups[i] in chosen])
                    sizes.append(len(use))
                    out[fold == k] = forest(s).fit(d.X[use], d.y[t][use]).predict(d.X[fold == k])
                rows.append(dict(target=t, fraction=fraction, n_train=np.mean(sizes), repeat=s, R2=r2(d.y[t], out)))
    rows = pd.DataFrame(rows)
    rows.to_csv(RESULTS / "learning_curve.csv", index=False)
    print(rows.groupby(["target", "fraction"])[["n_train", "R2"]].mean().round(3))


def permutation_test(d, n_permutations=99):
    rows = []
    small = lambda s: forest(s, 60)
    for t in TARGETS:
        observed = r2(d.y[t], cross_predict(d.X, d.y[t], d.groups, 0, small))
        null = []
        for r in range(n_permutations):
            y = d.y[t][np.random.RandomState(1000 + r).permutation(len(d.y[t]))]
            null.append(r2(y, cross_predict(d.X, y, d.groups, 0, small)))
        p = (1 + np.sum(np.array(null) >= observed)) / (n_permutations + 1)
        rows.append(dict(target=t, observed_R2=observed, largest_shuffled_R2=max(null), p_value=p))
        print(rows[-1], flush=True)
    pd.DataFrame(rows).to_csv(RESULTS / "permutation_test.csv", index=False)


if __name__ == "__main__":
    data = Monolayers()
    robustness(data)
    exclusion_rules()
    doping_conventions(data)
    in_plane_target(data)
    learning_curve(data)
    permutation_test(data)
