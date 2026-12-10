"""
noncircular_fiber_micromechanics: geometry and simple estimates for continuous
fibres of non-circular cross-section.

Contents
  1. FiberGeometry : cross-section r(θ) = R0 [1 + Σ a_k cos(kθ + φ_k)] at constant
                     area; perimeter P, shape factor S = P/(2√(πA)), equivalent
                     ellipse (equal area, equal ratio of principal second moments of
                     area), aspect ratio AR, principal angle, convexity flag.
                     Constructors: exact ellipse, stadium, rounded rectangle, and
                     from_boundary for any contour that is star-shaped about its centroid.
  2. halpin_tsai, xi_transverse, xi_longitudinal, rule_of_mixtures.
  3. Kelly–Tyson critical length with perimeter correction (uniform interfacial
     shear strength assumed along the whole perimeter).
  4. SHAPE_PRESETS : Fourier recipes. All non-circular presets are concave
                     (peanut, dog-bone, kidney, lobed shapes); use
                     FiberGeometry.ellipse() for a true ellipse.

Limitations
  - Stiffness estimates (Halpin–Tsai here, Mori–Tanaka in mori_tanaka.py) see the
    cross-section only through the equivalent ellipse. Every n-fold symmetric section
    with n ≥ 3 has AR = 1 and therefore returns circular-fibre stiffness; its shape
    enters only through S (Kelly–Tyson).
  - Contours that are not star-shaped about their centroid (e.g. C-shapes) cannot be
    represented.

References
  - Halpin & Kardos, Polym. Eng. Sci. 16 (1976) 344-352 (shape factor xi = 2a/b)
  - Kelly & Tyson, J. Mech. Phys. Solids 13 (1965) 329-350
  - Thomason, Compos. Part A 169 (2023) 107503 (flat glass fibres)
  - Mura, Micromechanics of Defects in Solids, 2nd ed. (1987)
"""

from __future__ import annotations
from dataclasses import dataclass, field
from typing import Dict, Tuple
import numpy as np


# =====================================================================
# 1) Fiber cross-section via radial Fourier descriptors
# =====================================================================
#
#     r(θ) = R0 · [ 1 + Σ_k  a_k · cos(k·θ + φ_k) ]
#
# R0 is auto-scaled so the enclosed area equals A_target.  This keeps
# V_f identical across all shapes ⇒ fair comparison.
#
# Physical meaning of the harmonics:
#   k=1  eccentric shift  (only sensible combined with k=2 → kidney-bean)
#   k=2  elongation (single harmonic: concave peanut/dog-bone for a_2 > 0.2;
#        exact ellipses need all even harmonics, see FiberGeometry.ellipse)
#   k=3  trilobal
#   k=4  tetralobal
#   k≥5  multi-lobed, gear-like
# =====================================================================

@dataclass
class FiberGeometry:
    coeffs: Dict[int, Tuple[float, float]] = field(default_factory=dict)
    A_target: float = 1.0       # target cross-sectional area
    n_theta: int = 2048         # angular discretization

    # populated in __post_init__
    R0:              float       = field(init=False)
    theta:           np.ndarray  = field(init=False, repr=False)
    r:               np.ndarray  = field(init=False, repr=False)
    x:               np.ndarray  = field(init=False, repr=False)
    y:               np.ndarray  = field(init=False, repr=False)
    P:               float       = field(init=False)   # perimeter
    shape_factor:    float       = field(init=False)   # S = P / (2√(πA)), ≥ 1
    a_eq:            float       = field(init=False)   # equivalent-ellipse semi-major
    b_eq:            float       = field(init=False)   # equivalent-ellipse semi-minor
    aspect_ratio:    float       = field(init=False)   # AR = a_eq / b_eq ≥ 1
    principal_angle: float       = field(init=False)   # orientation of a_eq axis [rad]
    convex:          bool        = field(init=False)   # False -> concave waist (peanut/dog-bone)

    def __post_init__(self) -> None:
        θ = np.linspace(0.0, 2.0*np.pi, self.n_theta, endpoint=False)
        dθ = 2.0*np.pi / self.n_theta

        # boundary on unit-R0 scale
        r_unit = np.ones_like(θ)
        dr_unit = np.zeros_like(θ)
        ddr_unit = np.zeros_like(θ)
        for k, (a, φ) in self.coeffs.items():
            r_unit   += a * np.cos(k*θ + φ)
            dr_unit  -= k * a * np.sin(k*θ + φ)      # analytical derivatives
            ddr_unit -= k*k * a * np.cos(k*θ + φ)
        if np.any(r_unit <= 0):
            raise ValueError(
                "r(θ) ≤ 0 somewhere: not a valid star-shaped contour. "
                "Reduce harmonic amplitudes a_k."
            )
        # polar curve is convex iff r² + 2r'² − r r'' ≥ 0 everywhere
        self.convex = bool(np.min(r_unit**2 + 2*dr_unit**2 - r_unit*ddr_unit) >= -1e-12)

        # rescale so that A = ½ ∫ r² dθ equals A_target
        A_unit = 0.5 * np.sum(r_unit**2) * dθ
        self.R0 = float(np.sqrt(self.A_target / A_unit))

        self.theta = θ
        self.r = self.R0 * r_unit
        self.x = self.r * np.cos(θ)
        self.y = self.r * np.sin(θ)
        dr = self.R0 * dr_unit

        # perimeter:  ∫ √(r² + (dr/dθ)²) dθ
        self.P = float(np.sum(np.sqrt(self.r**2 + dr**2)) * dθ)
        self.shape_factor = self.P / (2.0 * np.sqrt(np.pi * self.A_target))

        # equivalent ellipse from second area moments
        Ixx, Iyy, Ixy = self._area_moments()
        avg, diff = 0.5*(Ixx + Iyy), 0.5*(Ixx - Iyy)
        rad = np.hypot(diff, Ixy)
        I1, I2 = avg + rad, max(avg - rad, 1e-30)   # principal moments, I1 ≥ I2
        # for an ellipse: I_major-axis = (π/4) a b³,  I_minor-axis = (π/4) a³ b
        # so AR = a/b = √(I1/I2), with ab = A/π
        ab = self.A_target / np.pi
        AR4 = (I1 / I2) ** 0.25
        self.a_eq = float(np.sqrt(ab) * AR4)
        self.b_eq = float(np.sqrt(ab) / AR4)
        self.aspect_ratio = self.a_eq / self.b_eq
        self.principal_angle = 0.5 * float(np.arctan2(2.0*Ixy, Iyy - Ixx))

    # ----- internal: second area moments by polar quadrature ------------
    # For a star-shaped contour r(θ) the moments are periodic integrals in θ,
    # so the trapezoidal rule converges spectrally (polygon formulas: O(N⁻²)).
    def _area_moments(self) -> Tuple[float, float, float]:
        θ, r = self.theta, self.r
        dθ = 2.0*np.pi / self.n_theta
        A  = 0.5*np.sum(r**2)*dθ
        cx = np.sum(r**3*np.cos(θ))*dθ / (3.0*A)
        cy = np.sum(r**3*np.sin(θ))*dθ / (3.0*A)
        q  = 0.25*r**4
        Iyy = np.sum(q*np.cos(θ)**2)*dθ - A*cx*cx          # ∫ x² dA (centroidal)
        Ixx = np.sum(q*np.sin(θ)**2)*dθ - A*cy*cy          # ∫ y² dA
        Ixy = np.sum(q*np.sin(θ)*np.cos(θ))*dθ - A*cx*cy   # ∫ xy dA
        return float(Ixx), float(Iyy), float(Ixy)

    # ----- exact ellipse as radial Fourier series -----------------------
    @classmethod
    def ellipse(cls, AR: float, A_target: float = 1.0, angle: float = 0.0,
                k_max: int = 128, n_theta: int = 4096) -> "FiberGeometry":
        """Exact ellipse (a/b = AR ≥ 1, major axis at `angle` [rad]).
        A single k=2 harmonic is NOT an ellipse (concave for a_2 > 0.2);
        the exact polar form needs all even harmonics."""
        th = np.linspace(0.0, 2.0*np.pi, 2*n_theta, endpoint=False)
        a, b = np.sqrt(AR), 1.0/np.sqrt(AR)
        r = a*b / np.sqrt((b*np.cos(th - angle))**2 + (a*np.sin(th - angle))**2)
        c = np.fft.rfft(r) / th.size
        c0 = c[0].real
        coeffs = {k: (2.0*abs(c[k])/c0, float(np.angle(c[k])))
                  for k in range(2, k_max + 1, 2) if 2.0*abs(c[k])/c0 > 1e-15}
        r_fit = c0*(1 + sum(v[0]*np.cos(k*th + v[1]) for k, v in coeffs.items()))
        if np.max(np.abs(r_fit - r)) > 1e-9*np.max(r):
            raise ValueError("AR too large for k_max; increase k_max and n_theta.")
        return cls(coeffs=coeffs, A_target=A_target, n_theta=n_theta)


    # ----- star-shaped contour given as boundary points --------------------
    @classmethod
    def from_boundary(cls, x, y, A_target: float = 1.0, k_max: int = 2048,
                      n_theta: int = 16384, tol: float = 1e-4) -> "FiberGeometry":
        """Radial Fourier fit of a closed, star-shaped contour (about its centroid).
        tol: allowed max |r_fit - r| relative to max r (shapes with curvature jumps,
        e.g. stadium or rounded rectangle, converge algebraically, not spectrally)."""
        x, y = np.asarray(x, float), np.asarray(y, float)
        x, y = x - x.mean(), y - y.mean()
        # star-shaped about the centroid <=> the polar angle runs monotonically
        # once around along the contour (points must be given in contour order)
        dphi = np.diff(np.unwrap(np.arctan2(np.r_[y, y[:1]], np.r_[x, x[:1]])))
        dphi = dphi[np.abs(dphi) > 1e-12]                    # ignore repeated points
        if not (np.all(dphi > 0) or np.all(dphi < 0)) or abs(abs(dphi.sum()) - 2*np.pi) > 1e-6:
            raise ValueError("Contour is not star-shaped about its centroid "
                             "(or points are not in contour order); it cannot be "
                             "represented by r(θ).")
        th_b = np.mod(np.arctan2(y, x), 2*np.pi); r_b = np.hypot(x, y)
        o = np.argsort(th_b); th_b, r_b = th_b[o], r_b[o]
        th = np.linspace(0.0, 2.0*np.pi, 2*n_theta, endpoint=False)
        r = np.interp(th, th_b, r_b, period=2*np.pi)
        c = np.fft.rfft(r) / th.size
        c0 = c[0].real
        coeffs = {k: (2.0*abs(c[k])/c0, float(np.angle(c[k])))
                  for k in range(1, k_max + 1) if 2.0*abs(c[k])/c0 > 1e-12}
        r_fit = c0*(1 + sum(v[0]*np.cos(k*th + v[1]) for k, v in coeffs.items()))
        err = np.max(np.abs(r_fit - r))/np.max(r)
        if err > tol:
            raise ValueError(f"Fourier truncation error {err:.1e} > tol; raise k_max.")
        return cls(coeffs=coeffs, A_target=A_target, n_theta=n_theta)

    @classmethod
    def rounded_rectangle(cls, AR: float, corner: float = 0.25, A_target: float = 1.0,
                          **kw) -> "FiberGeometry":
        """Rectangle with half-sides a = AR, b = 1 and corner radius corner*b
        (corner = 1: stadium, the 'flat fibre' of Thomason 2023 with K = AR)."""
        a, b, rc = AR, 1.0, corner
        pts = []
        corners = [(a-rc, b-rc, 0.0), (-(a-rc), b-rc, np.pi/2),
                   (-(a-rc), -(b-rc), np.pi), (a-rc, -(b-rc), 1.5*np.pi)]
        for i, (cx, cy, t0) in enumerate(corners):
            t = np.linspace(t0, t0 + np.pi/2, 4000, endpoint=False)
            pts.append(np.c_[cx + rc*np.cos(t), cy + rc*np.sin(t)])
            # straight edge from the end of this arc to the start of the next
            nx, ny, nt = corners[(i + 1) % 4]
            p0 = np.array([cx + rc*np.cos(t0 + np.pi/2), cy + rc*np.sin(t0 + np.pi/2)])
            p1 = np.array([nx + rc*np.cos(nt), ny + rc*np.sin(nt)])
            s_ = np.linspace(0.0, 1.0, 4000, endpoint=False)[:, None]
            pts.append(p0 + s_*(p1 - p0))
        xy = np.vstack(pts)
        return cls.from_boundary(xy[:, 0], xy[:, 1], A_target=A_target, **kw)

    @classmethod
    def stadium(cls, K: float, A_target: float = 1.0, **kw) -> "FiberGeometry":
        return cls.rounded_rectangle(K, corner=1.0, A_target=A_target, **kw)

    # ----- convenience --------------------------------------------------
    @property
    def d_eq(self) -> float:
        """Area-equivalent circular diameter."""
        return 2.0 * np.sqrt(self.A_target / np.pi)

    def summary(self) -> str:
        return (f"A={self.A_target:.3f}  P={self.P:.3f}  "
                f"S={self.shape_factor:.3f}  "
                f"a_eq={self.a_eq:.3f}  b_eq={self.b_eq:.3f}  "
                f"AR={self.aspect_ratio:.3f}")


# =====================================================================
# 2) Halpin–Tsai (generic) + shape-factor functions
# =====================================================================
#
#     E_c = E_m · (1 + ξ η V_f) / (1 - η V_f),
#     η   = (E_f/E_m - 1) / (E_f/E_m + ξ)
#
# Longitudinal (short fiber):
#     ξ_L = 2 · L_f / d_eq                     (Halpin–Tsai short-fiber form)
#
# Transverse (Halpin & Kardos 1976: ξ = 2a/b, a = dimension in load direction):
#     – circle                   : ξ_T = 2       (the textbook value)
#     – load ∥ a_eq (wide face)  : ξ_T = 2·AR    → stiff direction
#     – load ∥ b_eq (⊥ wide face): ξ_T = 2/AR    → compliant direction
#     Direction cross-checked against Mori–Tanaka (tests/test_module0.py).
# =====================================================================

def halpin_tsai(E_f: float, E_m: float, V_f: float, xi: float) -> float:
    if not 0.0 <= V_f < 1.0:
        raise ValueError("V_f must lie in [0, 1).")
    ratio = E_f / E_m
    eta = (ratio - 1.0) / (ratio + xi)
    return E_m * (1.0 + xi * eta * V_f) / (1.0 - eta * V_f)


def xi_longitudinal(L_f: float, geom: FiberGeometry) -> float:
    return 2.0 * L_f / geom.d_eq


def xi_transverse(geom: FiberGeometry, loading: str = "major") -> float:
    """ξ_T from the equivalent ellipse's principal aspect ratio.

    loading = 'major' → stress parallel to a_eq (stiff direction)
    loading = 'minor' → stress parallel to b_eq (compliant direction)
    """
    AR = geom.aspect_ratio
    if loading == "major":
        return 2.0 * AR
    if loading == "minor":
        return 2.0 / AR
    raise ValueError("loading must be 'major' or 'minor'.")


def rule_of_mixtures(E_f: float, E_m: float, V_f: float) -> float:
    """Longitudinal modulus of continuous aligned fibres (shape-independent)."""
    return V_f*E_f + (1.0 - V_f)*E_m


def transverse_moduli(E_f: float, E_m: float, V_f: float,
                      geom: FiberGeometry) -> Tuple[float, float]:
    """Return (E_T_stiff, E_T_compliant) for the two principal in-plane
    transverse directions of the cross-section."""
    x_s = xi_transverse(geom, "major")
    x_c = xi_transverse(geom, "minor")
    return (halpin_tsai(E_f, E_m, V_f, x_s),
            halpin_tsai(E_f, E_m, V_f, x_c))



# =====================================================================
# 3) Kelly–Tyson critical length
# =====================================================================
#   circle:        L_c = σ_f d / (2τ)
#   any section:   L_c = 2 σ_f A / (τ P)  =  L_c(equal-area circle) / S
# Assumes a uniform interfacial shear strength τ along the whole perimeter,
# which is questionable for flat or concave sections (stress concentrations at
# corners and waists are ignored).

def critical_length_circle(sigma_f: float, d: float, tau: float) -> float:
    """Kelly–Tyson critical length of a circular fibre of diameter d."""
    return sigma_f*d/(2.0*tau)


def critical_length(sigma_f: float, tau: float, geom: "FiberGeometry") -> float:
    """Kelly–Tyson critical length 2 σ_f A / (τ P) of an arbitrary section
    (in the length unit of the geometry)."""
    return 2.0*sigma_f*geom.A_target/(tau*geom.P)


def critical_length_ratio(geom: "FiberGeometry") -> float:
    """L_c(section) / L_c(equal-area circle) = 1/S."""
    return 1.0/geom.shape_factor

# =====================================================================
# 4) Named shape presets
# =====================================================================

SHAPE_PRESETS: Dict[str, Dict[int, Tuple[float, float]]] = {
    "circle":        {},
    "k2_peanut":     {2: (0.30, 0.0)},      # concave waist; NOT an ellipse
    "k2_dogbone":    {2: (0.55, 0.0)},      # strongly concave
    "kidney":        {1: (0.20, 0.0), 2: (0.25, np.pi)},
    "trilobal":      {3: (0.25, 0.0)},      # AR = 1 -> circular stiffness
    "tetralobal":    {4: (0.20, 0.0)},      # AR = 1
    "gear_6":        {6: (0.12, 0.0)},      # AR = 1
    "gear_8":        {8: (0.10, 0.0)},      # AR = 1
}


# =====================================================================
# Demo
# =====================================================================
if __name__ == "__main__":
    E_m = 3.0         # epoxy matrix, GPa
    E_f_E  = 73.0     # E-glass, GPa
    E_f_HM = 100.0    # high-modulus glass fibre, GPa
    V_f = 0.55

    print(f"{'shape':<12} {'S':>6} {'AR':>6} {'d_eq':>6} "
          f"{'E_T E-glass (stiff/compl)':>30}  "
          f"{'E_T HM-GF (stiff/compl)':>30}")
    print("-" * 100)
    for name, coeffs in SHAPE_PRESETS.items():
        g = FiberGeometry(coeffs=coeffs, A_target=np.pi)   # d_eq = 2 units
        Es_E,  Ec_E  = transverse_moduli(E_f_E,  E_m, V_f, g)
        Es_HM, Ec_HM = transverse_moduli(E_f_HM, E_m, V_f, g)
        print(f"{name:<12} {g.shape_factor:6.3f} {g.aspect_ratio:6.3f} "
              f"{g.d_eq:6.3f}   "
              f"{Es_E:8.2f} / {Ec_E:8.2f}            "
              f"{Es_HM:8.2f} / {Ec_HM:8.2f}")
