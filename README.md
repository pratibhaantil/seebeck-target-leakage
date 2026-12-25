# Target leakage in machine-learned Seebeck coefficients of 2D semiconductors

Code and derived data for the paper on target leakage in machine-learning models of the
Seebeck coefficient, using monolayers and bulk semiconductors from JARVIS-DFT.

**Main point.** The power factor PF = S²σ and the tabulated electronic thermal conductivity
κ₀ = κₑ + S²σT both contain the Seebeck coefficient S. Models that use them as inputs partly read
the answer back, and an untrained formula scores about as well as they do. Without them, prediction is much weaker.

| R² on 558 two-dimensional semiconductors | Sₙ | Sₚ |
|---|---|---|
| Untrained formula √(PF/σ) | 0.84 | 0.86 |
| Ridge regression on log σ, log κ₀ and log PF (leaky) | 0.86 | 0.90 |
| Tuned random forest with σ, κ₀ and PF (leaky) | 0.72 | 0.81 |
| Tuned random forest with composition, structure and band gap (leakage-free) | 0.27 | 0.26 |

All values are for 600 K and 10²⁰ cm⁻³. Model scores come from nested cross-validation grouped by
chemical formula.

## Quick start

Python 3.13 is recommended.

```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt

python run_all.py                  # everything, including the data download
python run_all.py --from 3         # skip the download and use the processed data in this repository
```

A full run takes about one hour on two CPU cores. No GPU is needed.

## What each script does

| Script | Purpose | Paper |
|---|---|---|
| `01_download_data.py` | Downloads JARVIS-DFT and keeps materials with Seebeck data | Section 2 |
| `02_prepare_data.py` | Filters materials and builds the 132 descriptors | Section 2 |
| `03_nested_cv.py` | Tunes and scores four model types in nested cross-validation | Table 2 |
| `04_leakage_routes.py` | Tests formulas and leaky models, in 2D and on independent bulk data (needs step 3) | Table 2, Fig. 3, Table S4 |
| `05_robustness.py` | Checks exclusions, grouping, target definition, models and doping convention | Tables 3 and S3 |
| `06_bulk_augmentation.py` | Adds bulk data to training, with shared formulas removed or kept | Fig. 4b |
| `07_shap_pdp.py` | SHAP values and partial dependence on held-out folds | Figs. 5 and 6 |
| `08_lime.py` | LIME explanations and comparison with SHAP | Fig. 7 |
| `09_transport_physics.py` | Group classes, effective mass, Eg/kT, monolayer-bulk pairs, origin of the unexpected signs | Fig. 8, Table S5 |
| `10_figures.py` | Draws all figures, including the periodic table of element classes | Figs. 1–8 and S1 |
| `11_check_against_paper.py` | Compares new results with the values in the paper | – |

`scripts/common.py` holds the shared settings, model definition and formulas.

## Folders

- `data/raw/`: the JARVIS download (not stored here; made by step 1)
- `data/processed/`: filtered tables and descriptors
- `results/`: scores, held-out predictions, SHAP and LIME values
- `figures/`: figures as PNG at 400 dpi

### Main columns in `data/processed/monolayers_572.csv`

| Column | Meaning |
|---|---|
| `Sn`, `Sp` | Seebeck coefficient, n- and p-type (µV/K), mean of three directions, including the one across the vacuum |
| `PF_n`, `PF_p` | power factor (10⁻⁶ W m⁻¹ K⁻²) |
| `sigma_n`, `sigma_p` | electrical conductivity (S/m) for τ = 10⁻¹⁴ s |
| `kappa_n`, `kappa_p` | electronic thermal conductivity as tabulated, divided by τ (W m⁻¹ K⁻¹ s⁻¹) |
| `band_gap` | OptB88vdW band gap (eV) |
| `cell_height`, `layer_thickness` | cell length along the vacuum direction, and layer thickness (Å) |
| `mass_n`, `mass_p` | geometric-mean in-plane effective mass at 300 K (free-electron masses) |
| `unexpected_sign` | True for the 14 materials left out of the main set |

## Reproducibility

- Random seeds are fixed. Small differences (up to about 0.02 in R²) can still occur between computers and
  library versions, because tree models break ties by the last digits of the inputs.
- All lanthanides and actinides are assigned to group 3 of the periodic table. The element table of
  jarvis-tools gives several of them other group numbers (for example Tb 11 and Yb 16), so
  `02_prepare_data.py` overrides these.
- ± values are sample standard deviations over repeats of the cross-validation.
- `11_check_against_paper.py` found all 19 main results within 0.02 of the paper with the versions in
  `requirements.txt`.
- For the independent bulk test, the forests have 150 trees, and the leakage-free model also uses the
  space group number and a quarter of the descriptors at each split.
- LIME draws random samples, so descriptors with nearly equal importance can swap places under other
  library versions.
- The JARVIS-DFT releases used were `dft_2d` of 12-12-2022 and `dft_3d` of 9-24-2025. A later release
  can change the number of materials.

## Data source

The data come from [JARVIS-DFT](https://jarvis.nist.gov/) (NIST), through
[jarvis-tools](https://github.com/usnistgov/jarvis). Please cite JARVIS when you use them. The MIT
license covers the code in this repository; the JARVIS data keep their own terms.

## Citation

See `CITATION.cff`. The paper's reference and DOI will be added after publication.
