# Non-circular fibre micromechanics toolkit

Analytical micromechanics for fibres with non-circular cross-sections.

- `noncircular_fiber_micromechanics.py`: cross-section geometry (radial Fourier descriptors at constant area; exact ellipse, stadium and rounded-rectangle constructors), shape factor S, equivalent ellipse (AR, principal angle), Halpin–Tsai with shape factors, rule of mixtures.
- `mori_tanaka.py`: closed-form Eshelby tensor of the elliptic cylinder (Mura 1987, Eq. 11.22), Mori–Tanaka for aligned and in-plane randomly oriented fibres, engineering constants.
- `tests/test_module0.py`: 44 verification tests (circle limit against Hashin–Rosen and Hashin–Shtrikman, Eshelby limits, geometry).

## Install and test

    pip install numpy pytest
    python -m pytest -q tests/

## Example

    import numpy as np
    from noncircular_fiber_micromechanics import FiberGeometry
    from mori_tanaka import mori_tanaka, engineering_constants
    g = FiberGeometry.stadium(4.0)                    # flat glass fibre, K = 4
    C = mori_tanaka(73.0, 0.22, 3.0, 0.35, 0.5, g.a_eq, g.b_eq)
    print(g.shape_factor, g.aspect_ratio, engineering_constants(C))

## Citation

Dafir M. An open-source toolkit for analytical micromechanics of non-circular fibres, benchmarked against published finite-element data. [journal, year, DOI]. Software archive: [Zenodo DOI].

## Licence

MIT, see LICENSE.
