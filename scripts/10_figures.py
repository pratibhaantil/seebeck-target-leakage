"""Draw all figures from the files in results/ and data/processed/."""
from importlib import import_module

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.lines import Line2D
from matplotlib.patches import FancyBboxPatch, Patch, Rectangle

from common import (CARRIER, FIGURES, KB_EV, LORENZ_0, RESULTS, TARGETS, TEMPERATURE,
                    FormulaBootstrap, Monolayers, cross_predict, formula_predictions, load_bulk,
                    lorenz_ratio, r2)

BLUE, RED, GREEN, PURPLE, YELLOW = "#0057FF", "#FF3300", "#00A83A", "#B400E0", "#FFC400"
COLOR = {"Sn": BLUE, "Sp": RED}
MARK = {"Sn": "o", "Sp": "s"}
LABEL = {"Sn": "$S_n$", "Sp": "$S_p$"}
plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 9, "axes.labelsize": 9, "axes.titlesize": 9,
    "legend.fontsize": 8, "xtick.labelsize": 7, "ytick.labelsize": 7, "axes.spines.top": False,
    "axes.spines.right": False, "axes.titlelocation": "left", "legend.frameon": False,
    "axes.axisbelow": True, "savefig.dpi": 400, "savefig.bbox": "tight", "pdf.fonttype": 42})


def letter(ax, s, dx=-0.15, dy=1.02):
    ax.text(dx, dy, s, transform=ax.transAxes, fontsize=10, fontweight="bold", va="bottom")


def save(fig, name):
    fig.savefig(FIGURES / name)
    plt.close(fig)
    print("wrote", name)


def workflow():
    fig = plt.figure(figsize=(6.95, 2.9))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set(xlim=(0, 100), ylim=(0, 42))
    ax.axis("off")
    boxes = [
        (1, 24, 16.5, 13, "JARVIS-DFT\n802 monolayers\nwith Seebeck data", "#FFE873", "#E0A800"),
        (22.5, 24, 17.5, 13, "558 semiconductors\ngap > 0.05 eV,\nexpected signs", "#FFE873", "#E0A800"),
        (1, 4, 39, 12, "Independent test: 8,493 bulk semiconductors\nwith no formula in common with the 2D set",
         "#8CF5A8", GREEN),
        (45.5, 29, 26, 12, "Leaky inputs: σ, κ₀, PF\nfrom the same\ntransport calculation", "#FFB199", RED),
        (45.5, 15, 26, 12, "Admissible inputs:\ncomposition, structure,\nband gap", "#8FC7FF", BLUE),
        (45.5, 1, 26, 12, "Bulk augmentation:\nshared formulas\nremoved or kept", "#8CF5A8", GREEN),
        (77.5, 22, 21.5, 17, "Nested cross-validation\ngrouped by formula,\nwith formula and\nband-gap baselines",
         "#EBA8FF", PURPLE),
        (77.5, 2, 21.5, 13, "SHAP, LIME, partial\ndependence and\ntransport physics", "#EBA8FF", PURPLE)]
    for x, y, w, h, s, fc, ec in boxes:
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.3,rounding_size=1", fc=fc, ec=ec, lw=1.5))
        ax.text(x + w / 2, y + h / 2, s, ha="center", va="center", fontsize=7)
    for a, b in (((18, 30.5), (22, 30.5)), ((40.6, 10), (45, 7)), ((88.2, 21.5), (88.2, 15.6)),
                 ((40.6, 30.5), (45, 35)), ((40.6, 30.5), (45, 21)), ((72, 35), (77, 33)),
                 ((72, 21), (77, 29)), ((72, 7), (77, 25))):
        ax.annotate("", b, a, arrowprops=dict(arrowstyle="-|>", color="black", lw=1.1, shrinkA=0, shrinkB=0))
    save(fig, "fig1_workflow.png")


def mean_prediction(npz, target, inputs, model="Random forest"):
    return np.mean([npz[f"{target}|{inputs}|{model}|{s}"] for s in range(3)], 0)


def parity(d, cv):
    fig, axs = plt.subplots(2, 3, figsize=(6.9, 4.7), layout="constrained")
    for i, t in enumerate(TARGETS):
        lo, hi = (-850, 60) if t == "Sn" else (-20, 560)
        panels = (("Untrained formula √(PF/σ)", formula_predictions(d.table, t)[0]),
                  ("Leaky random forest", mean_prediction(cv, t, "leaky (sigma, kappa_0, PF)")),
                  ("Leakage-free random forest", mean_prediction(cv, t, "composition + structure + gap")))
        for j, (title, p) in enumerate(panels):
            a = axs[i, j]
            a.scatter(d.y[t], p, s=9, color=COLOR[t], alpha=0.75, lw=0, marker=MARK[t])
            a.plot([lo, hi], [lo, hi], "k--", lw=1.1)
            a.set(xlim=(lo, hi), ylim=(lo, hi), aspect="equal", xlabel=f"JARVIS {LABEL[t]} (µV/K)")
            a.text(0.04, 0.95, f"R² = {r2(d.y[t], p):.2f}", transform=a.transAxes, va="top", fontsize=8)
            a.locator_params(nbins=5)
            if i == 0:
                a.set_title(title)
            if j == 0:
                a.set_ylabel(f"Predicted {LABEL[t]} (µV/K)")
            letter(a, "abcdef"[i * 3 + j], dx=-0.2)
    save(fig, "fig2_parity.png")


def leakage_routes(d):
    two, bulk = pd.read_csv(RESULTS / "leakage_routes_2d.csv"), pd.read_csv(RESULTS / "independent_bulk_test.csv")
    fig, ax = plt.subplots(1, 3, figsize=(6.95, 3.1), width_ratios=[1, 1.05, 1.05], layout="constrained")
    for t in TARGETS:
        c = CARRIER[t]
        ax[0].scatter(d.table[f"PF_{c}"] / (d.table[f"sigma_{c}"] * 1e-6) * 1e-4,
                      lorenz_ratio(d.table[f"kappa_{c}"], d.table[f"sigma_{c}"]) * 1e8,
                      s=8, lw=0, alpha=0.7, color=COLOR[t], marker=MARK[t], label=LABEL[t])
    line = np.array([0, 30])
    ax[0].plot(line, line + LORENZ_0 * 1e8, "k--", lw=1.2)
    ax[0].set(xlim=(-0.6, 30), ylim=(0, 34), xlabel="PF/σ (10⁻⁸ V² K⁻²)", ylabel="κ₀/(σT) (10⁻⁸ V² K⁻²)")
    ax[0].text(0.05, 0.95, "line: S² + L₀", transform=ax[0].transAxes, va="top", fontsize=8)
    ax[0].legend(loc="lower right", markerscale=1.8)
    f1, f2 = ("formula sqrt(PF/sigma)", "√(PF/σ), untrained"), \
             ("formula sqrt(kappa_0/(sigma T) - L0)", "√(κ₀/σT − L₀), untrained")
    RIDGE = ("Ridge, log: sigma, kappa_0, PF", "Ridge: log σ, κ₀, PF")
    rows2 = [f1, f2, ("RF: sigma, kappa_0, PF", "RF: σ, κ₀, PF"), RIDGE,
             ("RF: sigma, PF", "RF: σ, PF"),
             ("RF: sigma, kappa_0", "RF: σ, κ₀"), ("RF: sigma", "RF: σ only"), ("RF: PF", "RF: PF only")]
    rows3 = [f1, f2, rows2[2], RIDGE, ("RF: composition, structure, gap", "RF: composition,\nstructure, gap")]
    for t, dy in zip(TARGETS, (-0.14, 0.14)):
        q = two[two.target == t].set_index("test").R2
        ax[1].plot([q[k] for k, _ in rows2], np.arange(8) + dy, MARK[t], color=COLOR[t], ms=5.5)
        for name, face in (("all", COLOR[t]), ("layered", "white")):
            q = bulk[(bulk.target == t) & (bulk.set == name)].set_index("test").R2
            ax[2].plot([q[k] for k, _ in rows3], np.arange(5) + dy, MARK[t], color=COLOR[t], mfc=face, ms=5.5, mew=1.4)
    ax[1].axvline(0, color="black", lw=0.8)
    ax[1].set_yticks(range(8), [s for _, s in rows2])
    ax[1].set(ylim=(7.5, -0.5), xlim=(-0.12, 1), xlabel="R², 2D semiconductors")
    ax[2].set_yticks(range(5), [s for _, s in rows3])
    ax[2].set(ylim=(5.3, -0.5), xlim=(0.25, 1.02), xlabel="R², bulk semiconductors")
    ax[2].legend(handles=[Line2D([], [], marker="o", ls="", color="k", mfc=c, label=s)
                          for c, s in (("k", "all"), ("white", "layered"))], loc="lower left")
    for a, s, dx in zip(ax, "abc", (-0.2, -0.1, -0.1)):
        letter(a, s, dx)
    for a in ax[1:]:
        a.grid(axis="x", color="0.88")
    save(fig, "fig3_leakage_routes.png")


def scores(d, cv):
    boot = FormulaBootstrap(d.groups, seed=7)
    family = import_module("05_robustness").anion_family(d)
    ridge = np.load(RESULTS / "leaky_ridge_predictions.npz")
    aug = np.load(RESULTS / "bulk_augmentation_predictions.npz")

    def interval(t, p):
        return (r2(d.y[t], p), *boot.interval(lambda i: r2(d.y[t][i], p[i])))

    left = [("Untrained formula √(PF/σ)", lambda t: formula_predictions(d.table, t)[0]),
            ("Leaky ridge: log σ, κ₀, PF", lambda t: np.mean([ridge[f"{t}|{s}"] for s in range(3)], 0)),
            ("Leaky RF: σ, κ₀, PF", lambda t: mean_prediction(cv, t, "leaky (sigma, kappa_0, PF)")),
            ("RF: composition + structure\n+ band gap", lambda t: mean_prediction(cv, t, "composition + structure + gap")),
            ("RF: composition + structure", lambda t: mean_prediction(cv, t, "composition + structure")),
            ("RF: band gap only", lambda t: mean_prediction(cv, t, "band gap only")),
            ("RF: unseen anion family\n(with band gap)", lambda t: cross_predict(d.X, d.y[t], None, 0, folds=family))]
    middle = [("2D only", lambda t: aug[f"{t}|2D only"]),
              ("+ bulk, shared\nformulas removed", lambda t: aug[f"{t}|+ bulk, shared formulas removed"]),
              ("+ bulk, shared\nformulas kept", lambda t: aug[f"{t}|+ bulk, shared formulas kept"])]
    fig, ax = plt.subplots(1, 3, figsize=(7.0, 3.0), width_ratios=[1.35, 0.9, 1], layout="constrained")
    table = []
    for a, items in ((ax[0], left), (ax[1], middle)):
        for t, dy in zip(TARGETS, (-0.15, 0.15)):
            v = np.array([interval(t, f(t)) for _, f in items])
            table += [dict(target=t, model=s.replace("\n", " "), R2=x[0], low=x[1], high=x[2])
                      for (s, _), x in zip(items, v)]
            a.errorbar(v[:, 0], np.arange(len(items)) + dy, xerr=np.abs(v[:, 1:].T - v[:, 0]), fmt=MARK[t],
                       color=COLOR[t], ms=5, lw=1.7, label=LABEL[t])
        a.set_yticks(range(len(items)), [s for s, _ in items])
        a.set(ylim=(len(items) - 0.5, -0.5), xlabel="R² (95% CI)")
        a.grid(axis="x", color="0.88")
    ax[0].set_xlim(-0.25, 1.02)
    ax[0].legend(loc="lower right")
    ax[1].set_xlim(0.15, 0.5)
    lc = pd.read_csv(RESULTS / "learning_curve.csv")
    for t, ls in zip(TARGETS, ("-", "--")):
        g = lc[lc.target == t].groupby("fraction").agg(n=("n_train", "mean"), m=("R2", "mean"), s=("R2", "std"))
        ax[2].errorbar(g.n, g.m, yerr=g.s, color=COLOR[t], marker=MARK[t], ms=5, lw=1.8, ls=ls, label=LABEL[t])
    ax[2].set(xlabel="Training materials", ylabel="R² (mean ± SD, 3 repeats)", ylim=(-0.03, 0.36))
    ax[2].grid(axis="y", color="0.88")
    ax[2].legend(loc="lower right")
    for a, s, dx in zip(ax, "abc", (-0.12, -0.12, -0.22)):
        letter(a, s, dx)
    pd.DataFrame(table).to_csv(RESULTS / "bootstrap_intervals.csv", index=False)
    save(fig, "fig4_scores.png")


def shap_summary(d, x):
    cmap = LinearSegmentedColormap.from_list("bright", ["#0080FF", "#8A2BFF", "#FF0055"])
    fig, ax = plt.subplots(1, 2, figsize=(6.9, 3.9), layout="constrained")
    rng = np.random.RandomState(0)
    for a, t, s in zip(ax, TARGETS, "ab"):
        v = x[f"shap|{t}"]
        order = np.argsort(-np.abs(v).mean(0))[:10]
        for i, j in enumerate(order):
            h, edges = np.histogram(v[:, j], 40)
            density = h[np.clip(np.digitize(v[:, j], edges) - 1, 0, 39)] / h.max()
            dots = a.scatter(v[:, j], i + rng.uniform(-0.38, 0.38, len(v)) * density, cmap=cmap, s=6, lw=0,
                             c=pd.Series(d.X[:, j]).rank(pct=True), vmin=0, vmax=1)
        a.axvline(0, color="black", lw=0.8, zorder=0)
        a.set_yticks(range(10), [d.names[j] for j in order])
        a.set(ylim=(9.6, -0.6), xlabel="SHAP value (µV/K)")
        a.set_title(LABEL[t], loc="center")
        letter(a, s, dx=-0.12)
    bar = fig.colorbar(dots, ax=ax, fraction=0.03, pad=0.01, ticks=[0, 0.5, 1])
    bar.ax.set_yticklabels(["low", "median", "high"])
    bar.set_label("Descriptor value (rank)")
    save(fig, "fig5_shap.png")


def partial_dependence(d, x):
    thin = {"Sn": "#5CC8FF", "Sp": "#FFB000"}
    pretty = {"band gap": "Band gap (eV)", "min group": "Minimum group number",
              "spread of group": "Spread of group number", "mean electronegativity": "Mean electronegativity",
              "max electronegativity": "Max. electronegativity"}
    fig, axs = plt.subplots(2, 3, figsize=(6.9, 4.3), sharey="row", layout="constrained")
    for i, t in enumerate(TARGETS):
        order = np.argsort(-np.abs(x[f"shap|{t}"]).mean(0))[:3]
        curves = [x[f"pdp|{t}|{d.names[j]}|curves"] for j in order]
        lo, hi = min(c.min() for c in curves), max(c.max() for c in curves)
        pad = 0.08 * (hi - lo)
        for j, (k, c) in enumerate(zip(order, curves)):
            a, name = axs[i, j], d.names[k]
            grid = x[f"pdp|{t}|{name}|grid"]
            a.plot(grid, c.T, color=thin[t], lw=1.1)
            a.plot(grid, c.mean(0), color=COLOR[t], lw=2.6)
            ticks = d.X[:, k][(d.X[:, k] >= grid[0]) & (d.X[:, k] <= grid[-1])]
            a.plot(ticks, np.full(len(ticks), lo - 1.6 * pad), "|", color="black", ms=4, mew=0.5, alpha=0.6)
            a.set(ylim=(lo - 2.2 * pad, hi + pad), xlabel=pretty.get(name, name))
            letter(a, "abcdef"[i * 3 + j], dx=-0.14 if j else -0.28)
        axs[i, 0].set_ylabel(f"Mean predicted {LABEL[t]} (µV/K)")
    save(fig, "fig6_pdp.png")


def shap_vs_lime(d, x):
    lime = np.load(RESULTS / "lime.npz")
    dense = np.where(lime["dense"])[0]
    fig, ax = plt.subplots(1, 2, figsize=(6.9, 3.6), layout="constrained")
    for a, t, s in zip(ax, TARGETS, "ab"):
        l, h = np.abs(lime[f"lime|{t}"]).mean(0)[dense], np.abs(x[f"shap|{t}"]).mean(0)[dense]
        order, y = np.argsort(-h)[:10], np.arange(10)
        a.hlines(y, np.minimum(l[order], h[order]), np.maximum(l[order], h[order]), color="black", lw=1)
        a.plot(h[order], y, "o", color=COLOR[t], ms=7, label="SHAP")
        a.plot(l[order], y, "D", mfc=YELLOW, mec="black", ms=5, label="LIME")
        a.set_yticks(y, [d.names[dense[j]] for j in order])
        a.set(ylim=(9.6, -0.6), xlabel="Mean absolute contribution (µV/K)")
        a.set_xlim(left=0)
        a.set_title(LABEL[t], loc="center")
        a.grid(axis="x", color="0.88")
        a.legend(loc="lower right")
        letter(a, s, dx=-0.12)
    save(fig, "fig7_shap_vs_lime.png")


def physics(d):
    bulk, _, _ = load_bulk()
    b = bulk[~bulk.shares_formula_with_2d & (bulk.Sn < 0) & (bulk.Sp > 0)]
    fig, ax = plt.subplots(1, 3, figsize=(7.0, 3.0), layout="constrained")
    group = d.col("min group")
    classes = (("1–2", lambda g: g <= 2), ("3–10", lambda g: (g > 2) & (g <= 10)), ("≥ 11", lambda g: g >= 11))
    for off, s, g, c in ((-0.19, d.y["Sn"], group, "#3D8BFF"), (0.19, b.Sn.values, b.min_group.values, YELLOW)):
        ax[0].boxplot([s[f(g)] for _, f in classes], positions=np.arange(3) + off, widths=0.33, showfliers=False,
                      patch_artist=True, medianprops=dict(color="black", lw=1.8), boxprops=dict(facecolor=c))
    ax[0].set_xticks(range(3), [s for s, _ in classes])
    ax[0].set(xlabel="Minimum group number", ylabel="$S_n$ (µV/K)", ylim=(ax[0].get_ylim()[0] - 190, None))
    ax[0].legend(handles=[Patch(fc="#3D8BFF", ec="k", label="2D"), Patch(fc=YELLOW, ec="k", label="independent bulk")],
                 loc="lower right")
    mass = d.table.mass_n.values
    has, metal = np.isfinite(mass) & (mass < 100), (group > 2) & (group <= 10)
    ax[1].scatter(mass[has & ~metal], np.abs(d.y["Sn"][has & ~metal]), s=11, lw=0, alpha=0.7, color="#FF8A00", label="other")
    ax[1].scatter(mass[has & metal], np.abs(d.y["Sn"][has & metal]), s=14, lw=0, alpha=0.85, marker="^", color=PURPLE,
                  label="groups 3–10")
    ax[1].set(xscale="log", ylim=(0, 560), xlabel="Electron mass, 300 K ($m_0$)", ylabel="|$S_n$| (µV/K)")
    ax[1].legend(loc="upper left")
    x, y = d.X[:, -1] / (KB_EV * TEMPERATURE), d.y["Sp"]
    ax[2].scatter(x, y, s=9, lw=0, alpha=0.6, color=RED, marker="s")
    bins = [(x >= a) & (x < c) for a, c in ((0, 5), (5, 10), (10, 20), (20, 40), (40, np.inf))]
    ax[2].plot([np.median(x[m]) for m in bins], [np.median(y[m]) for m in bins], "D-", color="black", mfc="#00E5FF",
               label="median per bin")
    ax[2].set(xscale="log", ylim=(0, 620), xlabel="Band gap / $k_BT$ at 600 K", ylabel="$S_p$ (µV/K)")
    ax[2].legend(loc="upper left")
    for a, s in zip(ax, "abc"):
        letter(a, s, dx=-0.24)
    save(fig, "fig8_physics.png")


def periodic_table(d):
    """Element classes of Section 3.6; the number is how many monolayers contain the element."""
    rows = ["H - - - - - - - - - - - - - - - - He", "Li Be - - - - - - - - - - B C N O F Ne",
            "Na Mg - - - - - - - - - - Al Si P S Cl Ar", "K Ca Sc Ti V Cr Mn Fe Co Ni Cu Zn Ga Ge As Se Br Kr",
            "Rb Sr Y Zr Nb Mo Tc Ru Rh Pd Ag Cd In Sn Sb Te I Xe", "Cs Ba * Hf Ta W Re Os Ir Pt Au Hg Tl Pb Bi Po At Rn",
            "Fr Ra ** Rf Db Sg Bh Hs Mt Ds Rg Cn Nh Fl Mc Lv Ts Og"]
    f_block = ["La Ce Pr Nd Pm Sm Eu Gd Tb Dy Ho Er Tm Yb Lu", "Ac Th Pa U Np Pu Am Cm Bk Cf Es Fm Md No Lr"]
    count = {n[12:]: int((d.col(n) > 0).sum()) for n in d.names if n.startswith("fraction of ")}
    group = d.col("min group")
    classes = [("Groups 1–2", 0, 2, "#FFD84D", "#B88A00", group <= 2),
               ("Groups 3–10", 2, 10, "#FF9A85", "#D43A1C", (group > 2) & (group <= 10)),
               ("Group 11 or beyond", 10, 18, "#8CC4FF", "#1F6FD0", group >= 11)]
    fig, ax = plt.subplots(figsize=(7.1, 4.3))
    fig.subplots_adjust(0.005, 0.005, 0.995, 0.995)

    def cell(x, y, e, g):
        _, _, _, fill, edge, _ = classes[0 if g <= 2 else 1 if g <= 10 else 2]
        star, used = e[0] == "*", count.get(e, 0) > 0
        ax.add_patch(Rectangle((x + 0.04, y + 0.04), 0.92, 0.92, fc=fill if used or star else "white",
                               ec=edge if used or star else "#B5B5B5", lw=0.9 if used else 0.6, ls="--" if star else "-"))
        if star:
            ax.text(x + 0.5, y + 0.5, "La–\nLu" if e == "*" else "Ac–\nLr", ha="center", va="center", fontsize=7, linespacing=0.95)
            return
        ax.text(x + 0.5, y + (0.36 if used else 0.5), e, ha="center", va="center", fontsize=9,
                color="black" if used else "#6B6B6B", fontweight="bold" if used else "normal")
        if used:
            ax.text(x + 0.5, y + 0.74, str(count[e]), ha="center", va="center", fontsize=7)

    for r, line in enumerate(rows):
        for g, e in enumerate(line.split(), 1):
            if e != "-":
                cell(g - 1, r, e, g)
        ax.text(-0.2, r + 0.5, str(r + 1), ha="right", va="center", fontsize=7)
    for r, (line, name) in enumerate(zip(f_block, ("La–Lu", "Ac–Lr"))):
        for i, e in enumerate(line.split()):
            cell(2 + i, 7.45 + r, e, 3)
        ax.text(1.85, 7.95 + r, name, ha="right", va="center", fontsize=8)
    for g in range(1, 19):
        ax.text(g - 0.5, -0.22, str(g), ha="center", va="center", fontsize=7)
    ax.text(-0.12, -0.22, "Group", ha="right", va="center", fontsize=7)
    ax.text(-1.02, 3.5, "Period", rotation=90, ha="center", va="center", fontsize=7)
    for name, a, b, _, edge, m in classes:
        ax.plot([a + 0.06, b - 0.06], [-0.62, -0.62], color=edge, lw=2.5, solid_capstyle="butt")
        ax.text((a + b) / 2, -0.85, f"{name}\n({m.sum()} monolayers)", ha="center", va="bottom", fontsize=8, linespacing=1.15)
    ax.set(xlim=(-1.4, 18.1), ylim=(9.55, -2.1))
    ax.axis("off")
    save(fig, "figS1_periodic_table.png")


if __name__ == "__main__":
    data = Monolayers()
    predictions = np.load(RESULTS / "nested_cv_predictions.npz")
    explained = np.load(RESULTS / "shap_pdp.npz")
    workflow()
    parity(data, predictions)
    leakage_routes(data)
    scores(data, predictions)
    shap_summary(data, explained)
    partial_dependence(data, explained)
    shap_vs_lime(data, explained)
    physics(data)
    periodic_table(data)
