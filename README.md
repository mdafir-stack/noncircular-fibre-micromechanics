# noncircular-fibre-micromechanics

Open-source Python toolkit for analytical micromechanics of continuous fibres with
non-circular cross-sections, with a reproducible benchmark against published
finite-element (FE) data.

## Contents
| File | Content |
|---|---|
| `noncircular_fiber_micromechanics.py` | Fourier cross-section geometry, perimeter, shape factor S, equivalent ellipse, Halpin–Tsai, rule of mixtures, Kelly–Tyson critical length |
| `mori_tanaka.py` | Eshelby tensor of the elliptic cylinder (Mura 1987, Eq. 11.22), Mori–Tanaka for aligned and in-plane randomly oriented fibres |
| `circle_references.py` | Circular fibres: Hashin bounds on k_T and G_T, generalised self-consistent G_T (Christensen & Lo 1979), E_T from k_T and G_T |
| `tests/` | 58 verification tests: `python -m pytest -q tests/` |
| `benchmarks/run_benchmarks.py` | Reproduces Table 1 and Figs. 2–4 of the paper |
| `benchmarks/figure1_geometry.py` | Reproduces Fig. 1 |
| `benchmarks/data/` | FE data of Nakka et al., Compos. Struct. 321 (2023) 117321: supplementary means/SDs and values read from its Fig. 10 |
| `tables/` | Output tables used in the paper |

## Reproducing the benchmark
1. Download `mpi_cnn_data_sets.7z` from https://doi.org/10.5281/zenodo.8035643 and extract it (folders `DS_1` ... `DS_4`).
2. `pip install numpy scipy pandas matplotlib`
3. `python benchmarks/run_benchmarks.py --zenodo PATH/TO/extracted_folder`
4. `python benchmarks/figure1_geometry.py`

## Scope and limitations
- Stiffness estimates see a cross-section only through its equivalent ellipse (equal area, equal ratio of principal second moments). Sections with n-fold symmetry, n ≥ 3, have AR = 1 and return circular-fibre stiffness; their shape enters only the Kelly–Tyson critical length.
- Against the FE data, Mori–Tanaka reproduces the shape effect of aligned elliptical fibres (AR ≤ 1.5) but not that of randomly oriented sections at AR < 3.4; FE results for different shapes with equal equivalent AR differ by up to 13 %. See the paper for the full benchmark.
- Contours that are not star-shaped about their centroid (e.g. C-shapes) are rejected.
- All non-circular entries of `SHAPE_PRESETS` are concave; use `FiberGeometry.ellipse()` for a true ellipse.

## Citation
Software: M. Dafir, noncircular-fibre-micromechanics v1.1.0, Zenodo, 2026.
Paper: M. Dafir, An open-source toolkit for analytical micromechanics of non-circular fibres, benchmarked against published finite-element data (submitted to Composites Communications).

## Licence
MIT
