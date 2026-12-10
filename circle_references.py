"""
Reference estimates for aligned continuous fibres of CIRCULAR cross-section
(isotropic phases), used to locate finite-element data in the circle limit.

  - Hashin (1965) bounds on the transverse (plane-strain) bulk modulus k_T and the
    transverse shear modulus G_T. The lower bound on k_T equals the exact
    composite-cylinder value (Hashin & Rosen 1964).
  - Generalised self-consistent (three-phase cylinder) estimate of G_T,
    Christensen & Lo, J. Mech. Phys. Solids 27 (1979) 315-330.
  - E_T from k_T, G_T, E_L and nu_L:  E_T = 4 k_T G_T / (k_T + m G_T),
    m = 1 + 4 k_T nu_L^2 / E_L  (E_L and nu_L from the composite-cylinder solution).
"""
from __future__ import annotations
import numpy as np


def _moduli(E, nu):
    G = E/(2*(1 + nu))
    k = E/(2*(1 + nu)*(1 - 2*nu))          # plane-strain bulk modulus
    return k, G


def composite_cylinder_axial(E_f, nu_f, E_m, nu_m, V_f):
    """Hashin-Rosen E_L and nu_L (exact for the composite-cylinder assemblage)."""
    k_f, G_f = _moduli(E_f, nu_f); k_m, G_m = _moduli(E_m, nu_m); V_m = 1 - V_f
    d = V_f/k_m + V_m/k_f + 1/G_m
    E_L = V_f*E_f + V_m*E_m + 4*V_f*V_m*(nu_f - nu_m)**2/d
    nu_L = V_f*nu_f + V_m*nu_m + V_f*V_m*(nu_f - nu_m)*(1/k_m - 1/k_f)/d
    return E_L, nu_L


def kT_bounds(E_f, nu_f, E_m, nu_m, V_f):
    k_f, G_f = _moduli(E_f, nu_f); k_m, G_m = _moduli(E_m, nu_m); V_m = 1 - V_f
    lo = k_m + V_f/(1/(k_f - k_m) + V_m/(k_m + G_m)) if k_f != k_m else k_m
    hi = k_f + V_m/(1/(k_m - k_f) + V_f/(k_f + G_f)) if k_f != k_m else k_m
    return min(lo, hi), max(lo, hi)


def GT_bounds(E_f, nu_f, E_m, nu_m, V_f):
    k_f, G_f = _moduli(E_f, nu_f); k_m, G_m = _moduli(E_m, nu_m); V_m = 1 - V_f
    if G_f == G_m:
        return G_m, G_m
    lo = G_m + V_f/(1/(G_f - G_m) + V_m*(k_m + 2*G_m)/(2*G_m*(k_m + G_m)))
    hi = G_f + V_m/(1/(G_m - G_f) + V_f*(k_f + 2*G_f)/(2*G_f*(k_f + G_f)))
    return min(lo, hi), max(lo, hi)


def GT_gsc(E_f, nu_f, E_m, nu_m, V_f):
    """Christensen-Lo generalised self-consistent transverse shear modulus."""
    _, G_f = _moduli(E_f, nu_f); _, G_m = _moduli(E_m, nu_m)
    g, c = G_f/G_m, V_f
    eta_m, eta_f = 3 - 4*nu_m, 3 - 4*nu_f
    t = (g - 1)*(g + eta_f)
    A = 3*c*(1 - c)**2*t + (g*eta_m + eta_f*eta_m - (g*eta_m - eta_f)*c**3)*(c*eta_m*(g - 1) - (g*eta_m + 1))
    B = (-3*c*(1 - c)**2*t
         + 0.5*(g*eta_m + (g - 1)*c + 1)*((eta_m - 1)*(g + eta_f) - 2*(g*eta_m - eta_f)*c**3)
         + 0.5*c*(eta_m + 1)*(g - 1)*(g + eta_f + (g*eta_m - eta_f)*c**3))
    C = 3*c*(1 - c)**2*t + (g*eta_m + (g - 1)*c + 1)*(g + eta_f + (g*eta_m - eta_f)*c**3)
    roots = np.roots([A, 2*B, C])                    # A x² + 2B x + C = 0
    roots = roots[np.isreal(roots)].real
    lo, hi = GT_bounds(E_f, nu_f, E_m, nu_m, V_f)
    ok = [r*G_m for r in roots if lo*(1 - 1e-9) <= r*G_m <= hi*(1 + 1e-9)]
    if len(ok) != 1:
        raise ArithmeticError("GSC: no unique root within the Hashin bounds")
    return ok[0]


def E_T_from(k_T, G_T, E_L, nu_L):
    m = 1 + 4*k_T*nu_L**2/E_L
    return 4*k_T*G_T/(k_T + m*G_T)


def transverse_estimates(E_f, nu_f, E_m, nu_m, V_f):
    """E_T of three reference estimates for circular fibres:
    'HS_lower' (= Mori-Tanaka in this limit), 'GSC', 'HS_upper' (from the upper
    bounds on k_T and G_T)."""
    E_L, nu_L = composite_cylinder_axial(E_f, nu_f, E_m, nu_m, V_f)
    k_lo, k_hi = kT_bounds(E_f, nu_f, E_m, nu_m, V_f)
    G_lo, G_hi = GT_bounds(E_f, nu_f, E_m, nu_m, V_f)
    G_g = GT_gsc(E_f, nu_f, E_m, nu_m, V_f)
    return dict(HS_lower=E_T_from(k_lo, G_lo, E_L, nu_L),
                GSC=E_T_from(k_lo, G_g, E_L, nu_L),
                HS_upper=E_T_from(k_hi, G_hi, E_L, nu_L),
                G_T_lower=G_lo, G_T_GSC=G_g, G_T_upper=G_hi)
