"""Module 0: verification (circle limit, exact limits, internal consistency).
Run:  pytest -q tests/        (from the repository root)"""
import numpy as np
import pytest
from noncircular_fiber_micromechanics import (FiberGeometry, SHAPE_PRESETS, halpin_tsai,
                                              xi_transverse, rule_of_mixtures)
from noncircular_fiber_micromechanics import critical_length, critical_length_circle, critical_length_ratio
import circle_references as cr
from mori_tanaka import eshelby_elliptic_cylinder, mori_tanaka, engineering_constants, isotropic_stiffness

# Test materials (E-glass/epoxy-like; values only exercise the algebra)
EF, NUF, EM, NUM = 73.0, 0.22, 3.0, 0.35


# ---------- geometry ----------
def test_circle_geometry():
    g = FiberGeometry(coeffs={}, A_target=np.pi)
    assert g.shape_factor == pytest.approx(1.0, rel=1e-12)
    assert g.aspect_ratio == pytest.approx(1.0, rel=1e-12)
    assert g.convex


@pytest.mark.parametrize("name", list(SHAPE_PRESETS))
def test_area_rescaling(name):
    g = FiberGeometry(coeffs=SHAPE_PRESETS[name], A_target=2.5)
    x, y = np.append(g.x, g.x[0]), np.append(g.y, g.y[0])
    A_poly = 0.5*np.sum(x[:-1]*y[1:] - x[1:]*y[:-1])
    assert A_poly == pytest.approx(2.5, rel=1e-5)
    assert g.shape_factor >= 1.0 - 1e-12          # isoperimetric inequality


@pytest.mark.parametrize("name", ["trilobal", "tetralobal", "gear_6", "gear_8"])
def test_nfold_symmetry_gives_circular_equivalent_ellipse(name):
    # n >= 3 fold symmetry -> isotropic second-moment tensor -> AR = 1 (documented limitation)
    g = FiberGeometry(coeffs=SHAPE_PRESETS[name])
    assert g.aspect_ratio == pytest.approx(1.0, abs=1e-9)


@pytest.mark.parametrize("AR", [1.0, 1.5, 2.0, 3.0, 5.0])
def test_exact_ellipse(AR):
    g = FiberGeometry.ellipse(AR, A_target=np.pi)
    assert g.aspect_ratio == pytest.approx(AR, rel=1e-8)
    assert g.convex
    a, b = np.sqrt(AR), 1/np.sqrt(AR)              # area pi -> ab = 1
    t = np.linspace(0, 2*np.pi, 200_000, endpoint=False)
    P_ref = np.sum(np.hypot(a*np.sin(t), b*np.cos(t)))*(2*np.pi/t.size)
    assert g.P == pytest.approx(P_ref, rel=1e-8)


def test_single_k2_harmonic_is_not_an_ellipse():
    assert FiberGeometry(coeffs={2: (0.20, 0.0)}).convex
    assert not FiberGeometry(coeffs={2: (0.21, 0.0)}).convex
    assert not FiberGeometry(coeffs=SHAPE_PRESETS["k2_peanut"]).convex   # a2 = 0.30 -> peanut


@pytest.mark.parametrize("deg", [0.0, 30.0, -45.0, 75.0])
def test_principal_angle_is_major_axis(deg):
    g = FiberGeometry.ellipse(2.0, angle=np.deg2rad(deg))
    diff = (np.rad2deg(g.principal_angle) - deg + 90.0) % 180.0 - 90.0
    assert abs(diff) < 1e-6


# ---------- Eshelby tensor ----------
@pytest.mark.parametrize("nu", [0.2, 0.35, 0.45])
def test_eshelby_circle_limit(nu):
    S = eshelby_elliptic_cylinder(1.0, 1.0, nu)
    assert S[0, 0, 0, 0] == pytest.approx((5 - 4*nu)/(8*(1 - nu)))
    assert S[0, 0, 1, 1] == pytest.approx((4*nu - 1)/(8*(1 - nu)))
    assert S[0, 0, 2, 2] == pytest.approx(nu/(2*(1 - nu)))
    assert S[0, 1, 0, 1] == pytest.approx((3 - 4*nu)/(8*(1 - nu)))
    assert S[0, 2, 0, 2] == pytest.approx(0.25)
    assert np.all(S[2, 2] == 0.0)                  # no constraint along fibre axis


def test_eshelby_flat_limit():
    nu = 0.35
    S = eshelby_elliptic_cylinder(1.0, 1e-10, nu)  # ribbon thin along x2
    assert S[1, 1, 1, 1] == pytest.approx(1.0)
    assert S[1, 1, 0, 0] == pytest.approx(nu/(1 - nu))
    assert S[1, 1, 2, 2] == pytest.approx(nu/(1 - nu))
    assert S[1, 2, 1, 2] == pytest.approx(0.5)
    assert S[0, 1, 0, 1] == pytest.approx(0.5)
    assert S[0, 0, 0, 0] == pytest.approx(0.0, abs=1e-9)
    assert S[0, 2, 0, 2] == pytest.approx(0.0, abs=1e-9)


# ---------- Mori-Tanaka ----------
@pytest.mark.parametrize("Vf", [0.1, 0.3, 0.5, 0.6])
def test_mt_circle_equals_hashin_rosen(Vf):
    Vm = 1 - Vf
    Gf, Gm = EF/(2*(1 + NUF)), EM/(2*(1 + NUM))
    kf = EF/(3*(1 - 2*NUF)) + Gf/3                  # plane-strain bulk moduli
    km = EM/(3*(1 - 2*NUM)) + Gm/3
    C = mori_tanaka(EF, NUF, EM, NUM, Vf, 1.0, 1.0)
    e = engineering_constants(C)
    ref = dict(
        E3=Vf*EF + Vm*EM + 4*Vf*Vm*(NUF - NUM)**2/(Vf/km + Vm/kf + 1/Gm),
        nu31=Vm*NUM + Vf*NUF + Vf*Vm*(NUF - NUM)*(1/km - 1/kf)/(Vm/kf + Vf/km + 1/Gm),
        G13=Gm*(Gm*Vm + Gf*(1 + Vf))/(Gm*(1 + Vf) + Gf*Vm),
        G12=Gm + Vf/(1/(Gf - Gm) + (km + 2*Gm)*Vm/(2*Gm*(km + Gm))))   # HS lower bound
    for key, val in ref.items():
        assert e[key] == pytest.approx(val, rel=1e-10), key
    k_T = 0.5*(C[0, 0] + C[0, 1])
    assert k_T == pytest.approx(km + Vf/(1/(kf - km) + Vm/(km + Gm)), rel=1e-10)
    assert e["E1"] == pytest.approx(e["E2"], rel=1e-12)   # transverse isotropy


def test_mt_volume_fraction_limits():
    Cm, Cf = isotropic_stiffness(EM, NUM), isotropic_stiffness(EF, NUF)
    assert np.allclose(mori_tanaka(EF, NUF, EM, NUM, 0.0, 2.0, 1.0), Cm)
    assert np.allclose(mori_tanaka(EF, NUF, EM, NUM, 1.0, 2.0, 1.0), Cf)


def test_mt_symmetry():
    C = mori_tanaka(EF, NUF, EM, NUM, 0.5, 3.0, 1.0)
    assert np.allclose(C, C.T, atol=1e-10)          # aligned single-shape MT is symmetric


# ---------- Halpin-Tsai ----------
def test_ht_bounds():
    Vf = 0.5
    assert halpin_tsai(EF, EM, Vf, 0.0) == pytest.approx(1/(Vf/EF + (1 - Vf)/EM))  # Reuss
    assert halpin_tsai(EF, EM, Vf, 1e12) == pytest.approx(rule_of_mixtures(EF, EM, Vf), rel=1e-9)


def test_ht_circle_textbook():
    Vf, r = 0.5, EF/EM
    eta = (r - 1)/(r + 2)
    assert halpin_tsai(EF, EM, Vf, 2.0) == pytest.approx(EM*(1 + 2*eta*Vf)/(1 - eta*Vf))


@pytest.mark.parametrize("AR", [1.5, 3.0, 5.0])
def test_ht_and_mt_agree_on_stiff_direction(AR):
    g = FiberGeometry.ellipse(AR)
    E_ht_major = halpin_tsai(EF, EM, 0.5, xi_transverse(g, "major"))
    E_ht_minor = halpin_tsai(EF, EM, 0.5, xi_transverse(g, "minor"))
    e = engineering_constants(mori_tanaka(EF, NUF, EM, NUM, 0.5, g.a_eq, g.b_eq))
    assert E_ht_major > E_ht_minor
    assert e["E1"] > e["E2"]                         # MT: load ∥ a_eq is stiff


# ---------- boundary constructors ----------
@pytest.mark.parametrize("K", [1.0, 2.0, 4.0])
def test_stadium_matches_thomason_shape_factor(K):
    # Thomason (2023) Eq. 11: Cf = (Af/Pf)/(Ao/Po) = Po/Pf = 1/S
    g = FiberGeometry.stadium(K, A_target=np.pi)
    Cf = np.pi*np.sqrt((4/np.pi)*(np.pi + 4*(K - 1)))/(2*np.pi + 4*(K - 1))
    assert 1.0/g.shape_factor == pytest.approx(Cf, rel=2e-3)


@pytest.mark.parametrize("AR", [1.0, 2.0, 4.0])
def test_rounded_rectangle_shape_factor_nakka(AR):
    # Rounded rectangle, half-sides a = d*b, b, corner radius dc*b:
    # P = b[4(d+1) - 2(4-pi) dc], A = b^2[4d - (4-pi) dc^2]
    # (Nakka et al. 2023, Fig. 1 prints (4-pi) in P; their beta values match the factor 2)
    g = FiberGeometry.rounded_rectangle(AR, corner=0.25, A_target=1.0)
    dc = 0.25
    beta = (4*(AR + 1) - 2*(4 - np.pi)*dc)/np.sqrt(4*np.pi*(4*AR - (4 - np.pi)*dc**2))
    assert g.shape_factor == pytest.approx(beta, rel=2e-3)


# ---------------- added in v1.1.0 ----------------
def test_kelly_tyson_circle_and_ratio():
    g = FiberGeometry(coeffs={}, A_target=np.pi)          # d = 2
    assert np.isclose(critical_length(2000.0, 40.0, g), critical_length_circle(2000.0, 2.0, 40.0))
    s = FiberGeometry.stadium(4.0, A_target=np.pi)
    assert np.isclose(critical_length(2000.0, 40.0, s)/critical_length(2000.0, 40.0, g), 1/s.shape_factor)
    assert np.isclose(critical_length_ratio(s), 1/s.shape_factor)


def test_from_boundary_rejects_non_star_contour():
    t = np.linspace(0.25*np.pi, 1.75*np.pi, 400)             # C-shape (thick open ring)
    x = np.r_[2*np.cos(t), 1*np.cos(t[::-1])]; y = np.r_[2*np.sin(t), 1*np.sin(t[::-1])]
    with pytest.raises(ValueError):
        FiberGeometry.from_boundary(x - 3.0, y)


@pytest.mark.parametrize("name", ["k2_peanut", "k2_dogbone", "kidney", "trilobal", "tetralobal", "gear_6", "gear_8"])
def test_noncircular_presets_are_flagged_concave(name):
    assert not FiberGeometry(coeffs=SHAPE_PRESETS[name]).convex


@pytest.mark.parametrize("Vf", [0.1, 0.3, 0.5, 0.7])
def test_gsc_within_hashin_bounds_and_mt_is_lower_bound(Vf):
    lo, hi = cr.GT_bounds(73.0, 0.22, 3.0, 0.35, Vf)
    assert lo <= cr.GT_gsc(73.0, 0.22, 3.0, 0.35, Vf) <= hi
    mt = engineering_constants(mori_tanaka(73.0, 0.22, 3.0, 0.35, Vf, 1.0, 1.0))
    assert np.isclose(mt["E1"], cr.transverse_estimates(73.0, 0.22, 3.0, 0.35, Vf)["HS_lower"], rtol=1e-10)


def test_gsc_dilute_slope_equals_mori_tanaka():
    h, Gm = 1e-6, 3.0/(2*1.35)
    mt = engineering_constants(mori_tanaka(73.0, 0.22, 3.0, 0.35, h, 1.0, 1.0))["G12"]
    assert np.isclose((cr.GT_gsc(73.0, 0.22, 3.0, 0.35, h) - Gm)/h, (mt - Gm)/h, rtol=1e-4)
