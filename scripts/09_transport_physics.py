"""Link the learned trends to effective mass, band gap and doping (Section 3.6, 4.1, Fig. 8)."""
from importlib import import_module

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from common import (KB_EV, PROCESSED, RESULTS, TARGETS, TEMPERATURE, FormulaBootstrap, Monolayers,
                    abs_seebeck_from_power_factor, load_bulk)

anion_family = import_module("05_robustness").anion_family


def element_class(group):
    """Class of the leftmost element; materials without a tabulated group stay unlabelled."""
    return np.select([group <= 2, group <= 10, group >= 11], ["1-2", "3-10", ">=11"], default="")


def ols(X, y):
    return np.linalg.lstsq(X, y, rcond=None)[0]


def main():
    d, rows = Monolayers(), []

    def note(quantity, value, low=np.nan, high=np.nan, n=np.nan):
        rows.append(dict(quantity=quantity, value=value, low=low, high=high, n=n))
        print(f"{quantity:<70s}{value:9.2f}" + (f"  [{low:.2f}, {high:.2f}]" if np.isfinite(low) else ""))

    boot = FormulaBootstrap(d.groups, seed=11)
    gap, cls = d.X[:, -1], element_class(d.col("min group"))
    family = pd.get_dummies(anion_family(d)).values[:, 1:]
    base = np.c_[np.ones(len(gap)), cls == "1-2", cls == "3-10", np.clip(gap, 0, 4), family].astype(float)
    for t in TARGETS:
        y, mass = d.y[t], d.table["mass_n" if t == "Sn" else "mass_p"].values
        for c in ("1-2", "3-10", ">=11"):
            note(f"{t} median, leftmost element in group {c}", np.median(y[cls == c]), n=(cls == c).sum())
        coef, ci = ols(base, y), boot.interval(lambda i: ols(base[i], y[i])[1:3])
        for k, c in enumerate(("1-2", "3-10")):
            note(f"{t} group {c} minus >=11, adjusted for gap and anion", coef[k + 1], ci[0][k], ci[1][k])
        has = np.isfinite(mass) & (mass < 100)
        note(f"{t} Spearman |S| vs in-plane mass", spearmanr(mass[has], np.abs(y[has])).statistic, n=has.sum())
        for c in ("1-2", "3-10", ">=11"):
            note(f"{t} median mass, group {c}", np.median(mass[has & (cls == c)]))
        note(f"{t} group 3-10 effect, rows with a mass", ols(base[has], y[has])[2])
        note(f"{t} group 3-10 effect, ln(mass) added", ols(np.c_[base[has], np.log(mass[has])], y[has])[2])
    x = gap / (KB_EV * TEMPERATURE)
    for a, b in ((0, 5), (5, 10), (10, 20), (20, 40), (40, np.inf)):
        m = (x >= a) & (x < b)
        note(f"Sp median, {a} <= Eg/kT < {b}", np.median(d.y["Sp"][m]), n=m.sum())

    bulk, _, _ = load_bulk()
    b = bulk[~bulk.shares_formula_with_2d & (bulk.Sn < 0) & (bulk.Sp > 0)]
    c = element_class(b.min_group.values)
    for name in ("1-2", "3-10", ">=11"):
        note(f"bulk: Sn median, group {name}", b.Sn[c == name].median(), n=(c == name).sum())
    note("bulk: Spearman gap vs Sp", spearmanr(b.band_gap, b.Sp).statistic, n=len(b))

    # Monolayers against their bulk parents
    p = pd.read_csv(PROCESSED / "parent_pairs.csv")
    X = np.c_[np.ones(len(p)), np.log(p.volume / p.volume_bulk), p.band_gap - p.band_gap_bulk]
    pair_boot = FormulaBootstrap(p.formula.values, seed=0, n_boot=1000)
    for t in TARGETS:
        note(f"pairs: median |{t}| monolayer", p[t].abs().median(), n=len(p))
        note(f"pairs: median |{t}| bulk", p[f"{t}_bulk"].abs().median())
        diff = ((p[t] - p[f"{t}_bulk"]) * (-1 if t == "Sn" else 1)).values
        coef, ci = ols(X, diff), pair_boot.interval(lambda i: ols(X[i], diff[i]))
        for k, label in ((0, "intercept"), (1, "slope vs ln(V_cell/V_bulk)")):
            note(f"pairs: |{t}| difference, {label}", coef[k], ci[0][k], ci[1][k])
    pd.DataFrame(rows).to_csv(RESULTS / "transport_physics.csv", index=False)


def one_band_seebeck(sheet_density, mass):
    """|S| in uV/K of one spin-degenerate parabolic 2D band at constant relaxation time.

    sheet_density in 1/A^2, mass in free-electron masses; no fitted parameter.
    """
    kT = KB_EV * TEMPERATURE
    states = mass * kT / (np.pi * 7.6199)                       # hbar^2/m0 = 7.6199 eV A^2
    eta = np.log(np.expm1(sheet_density / states))              # reduced Fermi level
    x = np.linspace(0, max(eta, 0) + 60, 60001)
    weight = x / (4 * np.cosh((x - eta) / 2) ** 2)              # conductivity proportional to energy
    return abs(1e6 * KB_EV * ((x - eta) * weight).sum() / weight.sum())


def direction_across_vacuum():
    """Why seven monolayers with E_g > 5 kT have an unexpected sign.

    For a uniaxial monolayer with negligible conductivity across the vacuum,
    |S_in| = sqrt(PF/sigma) and S_mean = (2 S_in + S_across)/3.
    """
    table = pd.read_csv(PROCESSED / "monolayers_572.csv")
    main_set = table[~table.unexpected_sign]
    wide = table[table.unexpected_sign & (table.band_gap > 5 * KB_EV * TEMPERATURE)]
    rows = []
    for _, m in wide.iterrows():
        for t, c, sign in (("Sn", "n", -1), ("Sp", "p", 1)):
            if np.sign(m[t]) == sign:
                continue
            size = abs_seebeck_from_power_factor(m[f"PF_{c}"], m[f"sigma_{c}"])
            others = abs_seebeck_from_power_factor(main_set[f"PF_{c}"], main_set[f"sigma_{c}"])
            mass = m[f"mass_{c}"]
            rows.append(dict(jid=m.jid, formula=m.formula, space_group=m.space_group, target=t, S_tabulated=m[t],
                             S_in=sign * size, S_across=3 * m[t] - 2 * sign * size, mass=mass,
                             S_one_band=sign * one_band_seebeck(1e-4 * m.cell_height, mass) if mass > 0 else np.nan,
                             share_of_main_set_with_smaller_S_in=(others < size).mean(),
                             gap_limit=1e6 * m.band_gap / (2 * TEMPERATURE),
                             largest_share_of_conductivity=(size / m[t]) ** 2))
    out = pd.DataFrame(rows)
    out.to_csv(RESULTS / "direction_across_vacuum.csv", index=False)
    print(out.round(2).to_string())


if __name__ == "__main__":
    main()
    direction_across_vacuum()
