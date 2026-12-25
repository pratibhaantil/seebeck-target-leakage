"""LIME for every held-out material, compared with SHAP (Fig. 7). About 10 min; needs 07 first."""
import numpy as np
import pandas as pd
from lime.lime_tabular import LimeTabularExplainer
from scipy.stats import spearmanr

from common import RESULTS, TARGETS, Monolayers, forest, group_folds

SAMPLES = 5000


def explain(X, y, folds, names, seed, every=1):
    """Signed LIME weights and local fidelity. In LIME's regression mode the
    key 1 of local_exp holds the weights with the natural sign (0 holds the negative)."""
    weights, fidelity = np.zeros(X.shape), np.full(len(y), np.nan)
    for k in range(5):
        model = forest(0).fit(X[folds != k], y[folds != k])
        model.n_jobs = 1
        lime = LimeTabularExplainer(X[folds != k], feature_names=names, mode="regression",
                                    random_state=seed, discretize_continuous=True)
        for i in np.where(folds == k)[0]:
            if i % every:
                continue
            e = lime.explain_instance(X[i], model.predict, num_features=X.shape[1], num_samples=SAMPLES)
            for j, w in e.local_exp[1]:
                weights[i, j] = w
            fidelity[i] = e.score
    return weights, fidelity


def top(v, n):
    return set(np.argsort(-np.abs(v))[:n])


def main():
    d = Monolayers()
    folds, shap = group_folds(d.groups, 0), np.load(RESULTS / "shap_pdp.npz")
    # Atomic fractions are mostly zero and give unstable LIME weights
    dense = np.array([not n.startswith("fraction of") for n in d.names])
    rows, out = [], {}
    for t in TARGETS:
        w, fidelity = explain(d.X, d.y[t], folds, d.names, seed=0)
        repeat, _ = explain(d.X, d.y[t], folds, d.names, seed=1, every=5)
        s = shap[f"shap|{t}"]
        out[f"lime|{t}"] = w
        L, S, again = w[:, dense], s[:, dense], repeat[:, dense]
        gl, gs, sample = np.abs(L).mean(0), np.abs(S).mean(0), np.arange(0, len(L), 5)
        rows.append(dict(
            target=t, rank_correlation_with_shap=spearmanr(gl, gs).statistic,
            shared_top10=len(top(gl, 10) & top(gs, 10)), median_local_R2=np.nanmedian(fidelity),
            top5_recovered_with_new_seed=np.mean([len(top(L[i], 5) & top(again[i], 5)) for i in sample]),
            sign_agreement_top5=np.mean([np.mean([np.sign(L[i, j]) == np.sign(S[i, j]) for j in top(S[i], 5)])
                                         for i in range(len(L))]),
            shap_share_of_atomic_fractions=np.abs(s).mean(0)[~dense].sum() / np.abs(s).mean(0).sum()))
        print(rows[-1], flush=True)
    pd.DataFrame(rows).to_csv(RESULTS / "lime_vs_shap.csv", index=False)
    np.savez_compressed(RESULTS / "lime.npz", dense=dense, **out)


if __name__ == "__main__":
    main()
