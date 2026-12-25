"""Filter the raw data and compute descriptors.

Writes to data/processed:
  monolayers_572.csv         2D semiconductors (gap > 0.05 eV) with flags
  features_2d.npz            descriptors of the monolayers
  bulk_semiconductors.csv.gz bulk semiconductors with transport data
  features_bulk.npz          descriptors of the bulk semiconductors
  bulk_metals_lorenz.csv     kappa/(sigma T) of bulk metals (unit check)
  parent_pairs.csv           monolayers matched to their bulk parents
"""
import ast
import gzip
import json
import math
from collections import Counter
from functools import reduce

import numpy as np
import pandas as pd
from jarvis.core.specie import Specie

from common import MIN_GAP, PROCESSED, RAW, lorenz_ratio

PROPERTIES = {
    "Z": "atomic number", "X": "electronegativity", "atom_mass": "atomic mass",
    "atom_rad": "atomic radius", "row": "period", "coulmn": "group",
    "first_ion_en": "ionization energy", "nsvalence": "s valence electrons",
    "npvalence": "p valence electrons", "ndvalence": "d valence electrons",
    "elec_aff": "electron affinity", "polzbl": "polarizability"}
# jarvis-tools does not follow the IUPAC group numbers for these elements (e.g. Tb 11, Yb 16)
F_BLOCK = set("La Ce Pr Nd Pm Sm Eu Gd Tb Dy Ho Er Tm Yb Lu "
              "Ac Th Pa U Np Pu Am Cm Bk Cf Es Fm Md No Lr".split())
RARE_EARTH_ACTINIDE = set("La Ce Pr Nd Sm Eu Gd Tb Dy Ho Er Tm Yb Lu Th U Np Pu".split())
NEIGHBOUR_CELLS = np.array([[i, j, k] for i in (-1, 0, 1) for j in (-1, 0, 1) for k in (-1, 0, 1)])


def load(path):
    with gzip.open(path, "rt", encoding="utf-8") as f:
        return json.load(f)


def parse(value):
    return ast.literal_eval(value) if isinstance(value, str) and value != "na" else value


def num(value):
    try:
        return float(value)
    except (TypeError, ValueError):
        return np.nan


def elements(entry):
    return [e.strip() for e in parse(entry["atoms"])["elements"]]


def reduced_formula(entry):
    """Alphabetical reduced formula such as 'Mo1 S2'; used as the grouping key."""
    count = Counter(elements(entry))
    g = reduce(math.gcd, count.values())
    return " ".join(f"{e}{n // g}" for e, n in sorted(count.items()))


def element_property(element, name):
    if name == "coulmn" and element in F_BLOCK:
        return 3.0                                    # all lanthanides and actinides: group 3
    try:
        x = float(Specie(element).element_property(name))
    except Exception:
        return np.nan
    return np.nan if x == -9999 else x


def property_matrix(element_list):
    p = pd.DataFrame([[element_property(e, k) for k in PROPERTIES] for e in element_list])
    return p.fillna(p.median()).fillna(0).values


def cell(entry):
    atoms = parse(entry["atoms"])
    lattice = np.array(atoms["lattice_mat"], float)
    coords = np.array(atoms["coords"], float)
    frac = coords @ np.linalg.inv(lattice) if atoms.get("cartesian", False) else coords
    return lattice, coords, frac, atoms.get("cartesian", False)


def descriptors(entry, element_list, props):
    """Composition statistics, atomic fractions and neighbour statistics."""
    index = {e: i for i, e in enumerate(element_list)}
    ids = np.array([index[e] for e in elements(entry)])
    fraction = np.bincount(ids, minlength=len(element_list)) / len(ids)
    present = np.unique(ids)
    p, w = props[present], fraction[present][:, None]
    mean = (p * w).sum(0)
    spread = np.sqrt(((p - mean) ** 2 * w).sum(0))
    lattice, coords, _, cartesian = cell(entry)
    x = coords if cartesian else (coords % 1) @ lattice
    d = np.linalg.norm(x[:, None, None] - x[None, :, None]
                       - (NEIGHBOUR_CELLS @ lattice)[None, None], axis=-1).reshape(len(x), -1)
    d[d < 0.1] = 99                                   # the atom itself
    nearest = d.min(1)
    coordination = (d < 1.25 * nearest[:, None]).sum(1)
    return np.r_[mean, spread, p.min(0), p.max(0), fraction, len(present),
                 nearest.mean(), nearest.std(), nearest.min(),
                 coordination.mean(), coordination.std()]


def descriptor_names(element_list):
    return ([f"{s} {p}" for s in ("mean", "spread of", "min", "max") for p in PROPERTIES.values()]
            + [f"fraction of {e}" for e in element_list]
            + ["number of elements", "mean bond length", "bond-length spread", "shortest bond",
               "mean coordination", "coordination spread"])


def geometry(entry):
    lattice, _, frac, _ = cell(entry)
    volume = abs(np.linalg.det(lattice))
    area = np.linalg.norm(np.cross(lattice[0], lattice[1]))
    height = volume / area
    z = np.sort(frac[:, 2] % 1)
    largest_gap = np.diff(np.r_[z, z[0] + 1]).max()   # vacuum, periodic
    return volume, area, height, height * (1 - largest_gap)


def in_plane_mass(entry, carrier):
    """Geometric mean of the two smaller components of the 300 K mass tensor."""
    try:
        m = np.sort([float(v) for v in parse(entry["effective_masses_300K"])[carrier]])
        return math.sqrt(m[0] * m[1]) if m[0] > 0 and m[1] > 0 else np.nan
    except Exception:
        return np.nan


def record(entry):
    return dict(jid=entry["jid"], reference=str(entry["reference"]), formula=reduced_formula(entry),
                space_group=int(entry["spg_number"]), dimensionality=entry["dimensionality"],
                band_gap=num(entry["optb88vdw_bandgap"]),
                Sn=num(entry["n-Seebeck"]), Sp=num(entry["p-Seebeck"]),
                PF_n=num(entry["n-powerfact"]), PF_p=num(entry["p-powerfact"]),
                sigma_n=num(entry["ncond"]), sigma_p=num(entry["pcond"]),
                kappa_n=num(entry["nkappa"]), kappa_p=num(entry["pkappa"]))


def min_group(formula):
    """Smallest periodic-table group in the compound (NaN if none is tabulated)."""
    groups = [element_property(x.rstrip("0123456789"), "coulmn") for x in formula.split()]
    return min((g for g in groups if np.isfinite(g)), default=np.nan)


def main():
    two_d = load(RAW / "jarvis_2d_seebeck.json.gz")
    three_d = load(RAW / "jarvis_3d_seebeck.json.gz")
    print(f"raw: {len(two_d)} monolayers, {len(three_d)} bulk materials")

    # --- monolayers --------------------------------------------------------
    semi = [r for r in two_d if num(r["optb88vdw_bandgap"]) > MIN_GAP]
    t = pd.DataFrame([record(r) for r in semi])
    geo = np.array([geometry(r) for r in semi])
    n_atoms = np.array([len(elements(r)) for r in semi])
    t["cell_height"], t["layer_thickness"] = geo[:, 2], geo[:, 3]
    t["mass_n"] = [in_plane_mass(r, "n") for r in semi]
    t["mass_p"] = [in_plane_mass(r, "p") for r in semi]
    t["unexpected_sign"] = (t.Sn > 0) | (t.Sp < 0)
    t["magnetic"] = [abs(num(r["magmom_oszicar"])) > 0.1 for r in semi]
    t["rare_earth_or_actinide"] = [bool(RARE_EARTH_ACTINIDE & set(elements(r))) for r in semi]
    t.to_csv(PROCESSED / "monolayers_572.csv", index=False)
    print(f"monolayers: {len(t)} semiconductors, {(~t.unexpected_sign).sum()} in the main set")

    # --- bulk ----------------------------------------------------------------
    b_all = pd.DataFrame([record(r) for r in three_d])
    valid = ((b_all.band_gap > MIN_GAP) & b_all.sigma_n.between(0, 1e8, inclusive="neither")
             & b_all.sigma_p.between(0, 1e8, inclusive="neither")
             & (b_all.Sn.abs() <= 1000) & (b_all.Sp.abs() <= 1000)).values
    bulk = [r for r, v in zip(three_d, valid) if v]
    b = b_all[valid].reset_index(drop=True)
    b["shares_formula_with_2d"] = b.formula.isin({reduced_formula(r) for r in two_d})
    b["min_group"] = [min_group(f) for f in b.formula]
    b.to_csv(PROCESSED / "bulk_semiconductors.csv.gz", index=False)
    print(f"bulk: {len(b)} semiconductors, {b.shares_formula_with_2d.sum()} share a 2D formula")

    # --- descriptors -----------------------------------------------------------
    els = sorted({e for r in semi for e in elements(r)})
    props = property_matrix(els)
    base = np.array([descriptors(r, els, props) for r in semi])
    X = np.c_[base, t.layer_thickness, geo[:, 1] / n_atoms, t.band_gap]
    names = descriptor_names(els) + ["layer thickness", "area per atom", "band gap"]

    # Augmentation: same descriptors for bulk and 2D, without layer quantities
    main_set = [r for r, s in zip(semi, t.unexpected_sign) if not s]
    els = sorted({e for r in bulk + main_set for e in elements(r)})
    props = property_matrix(els)
    keep = [i for i, r in enumerate(semi) if set(elements(r)) <= set(els)]
    X2 = np.full((len(semi), 4 * len(PROPERTIES) + len(els) + 7), np.nan)
    X2[keep] = [np.r_[descriptors(semi[i], els, props), t.band_gap[i]] for i in keep]
    X_aug = np.c_[[descriptors(r, els, props) for r in bulk], b.band_gap]

    # Independent test: as above, element list from the full raw data, plus space group
    els = sorted({e for r in two_d + three_d for e in elements(r)})
    props = property_matrix(els)
    X_ind = np.c_[[descriptors(r, els, props) for r in bulk], b.space_group, b.band_gap]

    np.savez_compressed(PROCESSED / "features_2d.npz", X=X, names=np.array(names), X_bulk_compatible=X2)
    np.savez_compressed(PROCESSED / "features_bulk.npz", X_augment=X_aug, X_independent=X_ind)

    # --- unit check on bulk metals --------------------------------------------
    m = b_all[(b_all.band_gap == 0) & (b_all.Sn.abs() < 10) & (b_all.sigma_n > 1e6)]
    lorenz = lorenz_ratio(m.kappa_n, m.sigma_n)
    pd.DataFrame(dict(jid=m.jid, lorenz_ratio=lorenz)).to_csv(PROCESSED / "bulk_metals_lorenz.csv", index=False)
    print(f"bulk metals: n = {len(m)}, median kappa/(sigma T) = {lorenz.median():.3e} V^2/K^2")

    # --- monolayers and their bulk parents -------------------------------------
    layer = t[["jid", "reference", "formula", "band_gap", "Sn", "Sp"]].copy()
    layer["volume"] = geo[:, 0] / [len(elements(r)) / sum(int("".join(filter(str.isdigit, x)))
                                   for x in f.split()) for r, f in zip(semi, t.formula)]
    layer["parent"] = layer.reference.str.extract(r"((?:mp|mvc)-\d+)")[0]
    gapped = [r for r in three_d if num(r["optb88vdw_bandgap"]) > MIN_GAP]
    parent = pd.DataFrame([dict(parent=str(r["reference"]), formula=reduced_formula(r), jid_bulk=r["jid"],
                                band_gap_bulk=num(r["optb88vdw_bandgap"]), Sn_bulk=num(r["n-Seebeck"]),
                                Sp_bulk=num(r["p-Seebeck"]), volume_bulk=geometry(r)[0] / (
                                    len(elements(r)) / sum(int("".join(filter(str.isdigit, x)))
                                                           for x in reduced_formula(r).split())))
                           for r in gapped])
    pairs = layer.merge(parent, on=["parent", "formula"])
    pairs.to_csv(PROCESSED / "parent_pairs.csv", index=False)
    print(f"parent pairs: {len(pairs)}")


if __name__ == "__main__":
    main()
