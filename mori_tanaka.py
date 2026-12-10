"""
Mori–Tanaka for aligned fibres with elliptic cross-section.
Fibre axis x3; equivalent-ellipse semi-axes a along x1, b along x2 (a ≥ b).
Eshelby tensor: Mura, Micromechanics of Defects in Solids, 2nd ed. (1987), Sec. 11,
elliptic-cylinder limit a3 → ∞. Isotropic matrix and fibre. Mandel notation
(11, 22, 33, 23, 13, 12) with √2 on shear terms, so tensor algebra = matrix algebra.
"""
from __future__ import annotations
import numpy as np

_IDX = [(0, 0), (1, 1), (2, 2), (1, 2), (0, 2), (0, 1)]
_W = np.array([1, 1, 1, np.sqrt(2), np.sqrt(2), np.sqrt(2)])


def eshelby_elliptic_cylinder(a: float, b: float, nu: float) -> np.ndarray:
    """Full 3x3x3x3 Eshelby tensor S_ijkl (matrix Poisson ratio nu)."""
    c, s = 1.0/(2.0*(1.0 - nu)), a + b
    S = np.zeros((3, 3, 3, 3))
    S[0, 0, 0, 0] = c*((b*b + 2*a*b)/s**2 + (1 - 2*nu)*b/s)
    S[1, 1, 1, 1] = c*((a*a + 2*a*b)/s**2 + (1 - 2*nu)*a/s)
    S[0, 0, 1, 1] = c*(b*b/s**2 - (1 - 2*nu)*b/s)
    S[1, 1, 0, 0] = c*(a*a/s**2 - (1 - 2*nu)*a/s)
    S[0, 0, 2, 2] = c*2*nu*b/s
    S[1, 1, 2, 2] = c*2*nu*a/s
    shear = {(0, 1): c*((a*a + b*b)/(2*s**2) + (1 - 2*nu)/2),
             (0, 2): b/(2*s),
             (1, 2): a/(2*s)}
    for (i, j), v in shear.items():
        S[i, j, i, j] = S[j, i, j, i] = S[i, j, j, i] = S[j, i, i, j] = v
    return S


def to_mandel(T: np.ndarray) -> np.ndarray:
    return np.array([[_W[I]*_W[J]*T[i, j, k, l] for J, (k, l) in enumerate(_IDX)]
                     for I, (i, j) in enumerate(_IDX)])


def isotropic_stiffness(E: float, nu: float) -> np.ndarray:
    lam, G = E*nu/((1 + nu)*(1 - 2*nu)), E/(2*(1 + nu))
    C = np.zeros((6, 6))
    C[:3, :3] = lam
    C[range(3), range(3)] += 2*G
    C[3:, 3:] = 2*G*np.eye(3)
    return C


def mori_tanaka(E_f, nu_f, E_m, nu_m, V_f, a, b) -> np.ndarray:
    """Effective stiffness (Mandel 6x6) of aligned elliptic-cylinder fibres."""
    if not 0.0 <= V_f <= 1.0:
        raise ValueError("V_f must lie in [0, 1].")
    Cf, Cm, I = isotropic_stiffness(E_f, nu_f), isotropic_stiffness(E_m, nu_m), np.eye(6)
    S = to_mandel(eshelby_elliptic_cylinder(a, b, nu_m))
    A_dil = np.linalg.inv(I + S @ np.linalg.solve(Cm, Cf - Cm))
    return Cm + V_f*(Cf - Cm) @ A_dil @ np.linalg.inv((1 - V_f)*I + V_f*A_dil)


def engineering_constants(C: np.ndarray) -> dict:
    """E1 (∥ a_eq), E2 (∥ b_eq), E3 (fibre axis), shear moduli, nu31."""
    Sc = np.linalg.inv(C)
    return dict(E1=1/Sc[0, 0], E2=1/Sc[1, 1], E3=1/Sc[2, 2],
                G23=1/(2*Sc[3, 3]), G13=1/(2*Sc[4, 4]), G12=1/(2*Sc[5, 5]),
                nu31=-Sc[0, 2]/Sc[2, 2])


def mori_tanaka_geom(E_f, nu_f, E_m, nu_m, V_f, geom) -> dict:
    """Aligned Mori–Tanaka for a FiberGeometry via its equivalent ellipse.
    The result is expressed in the principal frame of the section: x1 ∥ a_eq
    (major axis), x2 ∥ b_eq, x3 = fibre axis. geom.principal_angle is NOT applied;
    rotate the result with _rot_mandel if the global frame differs."""
    return engineering_constants(mori_tanaka(E_f, nu_f, E_m, nu_m, V_f, geom.a_eq, geom.b_eq))


# ---------------------------------------------------------------------
# In-plane random orientation of the cross-section (rotation about x3)
# ---------------------------------------------------------------------
def _rot_mandel(theta: float) -> np.ndarray:
    """6x6 Mandel rotation for a rotation by theta about the fibre axis x3."""
    c, s = np.cos(theta), np.sin(theta)
    R = np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])
    Q = np.zeros((6, 6))
    for I, (i, j) in enumerate(_IDX):
        for J, (k, l) in enumerate(_IDX):
            v = R[i, k]*R[j, l] + (R[i, l]*R[j, k] if k != l else 0.0)
            Q[I, J] = v*_W[I]/_W[J] if k != l else R[i, k]*R[j, l]*_W[I]
    return Q


def mori_tanaka_planar_random(E_f, nu_f, E_m, nu_m, V_f, a, b, n_theta: int = 360) -> np.ndarray:
    """Mori-Tanaka (Benveniste form) with the elliptic cross-sections uniformly
    oriented in the transverse plane; isotropic phases, so Cf commutes with rotation."""
    Cf, Cm, I = isotropic_stiffness(E_f, nu_f), isotropic_stiffness(E_m, nu_m), np.eye(6)
    S = to_mandel(eshelby_elliptic_cylinder(a, b, nu_m))
    A_dil = np.linalg.inv(I + S @ np.linalg.solve(Cm, Cf - Cm))
    th = np.linspace(0.0, np.pi, n_theta, endpoint=False)
    A_avg = sum(_rot_mandel(t) @ A_dil @ _rot_mandel(t).T for t in th)/n_theta
    return Cm + V_f*(Cf - Cm) @ A_avg @ np.linalg.inv((1 - V_f)*I + V_f*A_avg)
