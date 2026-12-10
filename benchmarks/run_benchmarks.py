"""
Reproduces every number, table and figure of the benchmark in
M. Dafir, "An open-source toolkit for analytical micromechanics of non-circular
fibres, benchmarked against published finite-element data".

Inputs
  --zenodo DIR : extracted mpi_cnn_data_sets.7z (Nakka et al., Zenodo,
                 doi:10.5281/zenodo.8035643) with folders DS_1 ... DS_4 holding
                 *_labels.npy; label columns: V_f, E_m, nu_m, E_f, nu_f,
                 E22/E_m, E33/E_m, G23/G_m (fibre axis x1).
  benchmarks/data/nakka2023_supplement_parsed.csv : means and SDs over ten random
                 RVEs per shape factor, supplementary material of Nakka et al.,
                 Compos. Struct. 321 (2023) 117321 (fibre axis x1).
  benchmarks/data/nakka2023_fig10_digitised.csv  : aligned single-ellipse unit
                 cell, values read from Fig. 10 of the same paper (+/-0.003).
Outputs (written to --out, default ./benchmark_output): CSV tables and Figs. 2-4.

Usage:  python benchmarks/run_benchmarks.py --zenodo PATH/TO/mpi_cnn_data_sets
"""
from __future__ import annotations
import argparse, glob, os, sys
import numpy as np, pandas as pd
from scipy.optimize import brentq
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
from noncircular_fiber_micromechanics import FiberGeometry, halpin_tsai
from mori_tanaka import (mori_tanaka, mori_tanaka_planar_random, engineering_constants)
import circle_references as cr

# Boron/epoxy of Nakka et al. (2023), Compos. Struct., Table 2
EF5, NUF5, EM5, NUM5, VF5 = 379.3, 0.10, 3.35, 0.35, 0.50
READ_UNC = 0.003            # reading uncertainty of digitised Fig. 10 values


# ------------------------------------------------------------------ helpers
def mt_transverse(Ef, nuf, Em, num, Vf, a=1.0, b=1.0, random=False):
    C = (mori_tanaka_planar_random if random else mori_tanaka)(Ef, nuf, Em, num, Vf, a, b)
    e = engineering_constants(C)
    return e    # E1 ∥ a, E2 ∥ b, E3 fibre axis, G13/G23 axial shears


def ar_from_beta(beta, shape):
    """Equivalent-ellipse AR of an ellipse or rounded rectangle (corner 0.25 b)
    with shape factor beta = P / P(circle)."""
    if beta <= 1.0 + 1e-12:
        return 1.0
    if shape == "elliptical":
        return brentq(lambda ar: FiberGeometry.ellipse(ar).shape_factor - beta, 1.0, 5.0, xtol=1e-10)
    geo = lambda ar: FiberGeometry.rounded_rectangle(ar, 0.25)
    f = lambda ar: geo(ar).shape_factor - beta
    if f(1.0) >= -1e-3:                 # rounded square (its S > 1 although AR = 1)
        return geo(1.0).aspect_ratio
    return geo(brentq(f, 1.0, 5.0, xtol=1e-8)).aspect_ratio


def stats(x):
    return pd.Series({"n": len(x), "mean": x.mean(), "sd": x.std()})


# ------------------------------------------------------------- circle limit
def circle_limit(zdir):
    files = {"D1": glob.glob(os.path.join(zdir, "DS_1", "*labels.npy")),
             "D2": glob.glob(os.path.join(zdir, "DS_2", "*labels.npy")),
             "D3": glob.glob(os.path.join(zdir, "DS_3", "*labels.npy")),
             "D4": glob.glob(os.path.join(zdir, "DS_4", "*labels.npy"))}
    rows = []
    for ds, fl in files.items():
        for f in sorted(fl):
            a = np.load(f).reshape(-1, 8)
            rows.append(pd.DataFrame(a, columns=["Vf", "Em", "num", "Ef", "nuf", "E22n", "E33n", "G23n"]).assign(ds=ds))
    d = pd.concat(rows, ignore_index=True)
    out = []
    for r in d.itertuples():
        e = cr.transverse_estimates(r.Ef, r.nuf, r.Em, r.num, r.Vf)
        out.append((e["HS_lower"]/r.Em, e["GSC"]/r.Em, e["G_T_lower"], e["G_T_GSC"],
                    halpin_tsai(r.Ef, r.Em, r.Vf, 2.0)/r.Em))
    o = np.array(out)
    d["ET_FE"] = 0.5*(d.E22n + d.E33n)
    Gm = d.Em/(2*(1 + d.num))
    d["err_MT"] = 100*(o[:, 0]/d.ET_FE - 1)          # MT = Hashin lower bound here
    d["err_GSC"] = 100*(o[:, 1]/d.ET_FE - 1)
    d["err_HT"] = 100*(o[:, 4]/d.ET_FE - 1)
    d["err_MT_G23"] = 100*(o[:, 2]/Gm/d.G23n - 1)
    d["err_GSC_G23"] = 100*(o[:, 3]/Gm/d.G23n - 1)
    return d


def circle_tables(d):
    bins = [0.10, 0.25, 0.40, 0.55, 0.7500001]
    d = d.assign(Vf_bin=pd.cut(d.Vf, bins, right=False))
    g = d.groupby("Vf_bin", observed=True)
    t = pd.concat({k: g[k].apply(stats).unstack() for k in
                   ["err_MT", "err_GSC", "err_HT", "err_MT_G23", "err_GSC_G23"]}, axis=1)
    fine = d.assign(b=pd.cut(d.Vf, np.arange(0.10, 0.7501, 0.05), right=True, include_lowest=True))
    f = fine.groupby("b", observed=True).agg(Vf=("Vf", "mean"), n=("Vf", "size"),
        MT=("err_MT", "mean"), MT_sd=("err_MT", "std"), GSC=("err_GSC", "mean"), GSC_sd=("err_GSC", "std"),
        HT=("err_HT", "mean"), HT_sd=("err_HT", "std"))
    dm = d[(d.Vf >= 0.40) & (d.Vf < 0.55)].copy()
    dm["c"] = pd.cut(dm.Ef/dm.Em, [5, 10, 20, 40, 80, 160, 320, 500])
    c = dm.groupby("c", observed=True).agg(contrast=("Ef", lambda s: np.median(s/dm.loc[s.index, "Em"])),
        n=("Vf", "size"), MT=("err_MT", "mean"), MT_sd=("err_MT", "std"), GSC=("err_GSC", "mean"),
        GSC_sd=("err_GSC", "std"), HT=("err_HT", "mean"), HT_sd=("err_HT", "std"))
    return t, f, c


# --------------------------------------------------- Nakka et al. (2023) data
def nakka_tables(datadir):
    sup = pd.read_csv(os.path.join(datadir, "nakka2023_supplement_parsed.csv"))
    def fam(shape):
        g = lambda p, c: sup[(sup["shape"] == shape) & (sup["prop"] == p)].set_index("beta")[c]
        t = pd.DataFrame({"ET": (g("E22", "mean") + g("E33", "mean"))/2,
                          # conservative SD of the mean of two correlated quantities
                          "ET_sd": (g("E22", "sd") + g("E33", "sd"))/2,
                          "Gax": (g("G12", "mean") + g("G13", "mean"))/2,
                          "Gax_sd": (g("G12", "sd") + g("G13", "sd"))/2})
        return t
    circ = fam("elliptical").iloc[0]                    # beta = 1: circular fibres
    mt0 = mt_transverse(EF5, NUF5, EM5, NUM5, VF5)
    res = {}
    for shape in ["elliptical", "rectangular", "triangular"]:
        t = fam(shape)
        t["ET_n"] = t.ET/circ.ET
        t["ET_n_sd"] = t.ET_n*np.sqrt((t.ET_sd/t.ET)**2 + (circ.ET_sd/circ.ET)**2)
        t["Gax_n"] = t.Gax/circ.Gax
        t["Gax_n_sd"] = t.Gax_n*np.sqrt((t.Gax_sd/t.Gax)**2 + (circ.Gax_sd/circ.Gax)**2)
        if shape == "elliptical":
            t.loc[t.index[0], ["ET_n_sd", "Gax_n_sd"]] = [circ.ET_sd/circ.ET, circ.Gax_sd/circ.Gax]
        if shape != "triangular":
            t["AR"] = [ar_from_beta(b, shape) for b in t.index]
            mt = [mt_transverse(EF5, NUF5, EM5, NUM5, VF5, ar, 1.0, random=True) for ar in t.AR]
            t["MT_ET"] = [m["E1"] for m in mt]
            t["MT_ET_n"] = t.MT_ET/mt0["E1"]
            t["MT_Gax_n"] = [0.5*(m["G13"] + m["G23"])/(0.5*(mt0["G13"] + mt0["G23"])) for m in mt]
            t["MT_err_abs"] = 100*(t.MT_ET/t.ET - 1)
            t["dev_ET_pp"] = 100*(t.MT_ET_n - t.ET_n)
            t["dev_Gax_pp"] = 100*(t.MT_Gax_n - t.Gax_n)
            t["sign_ET_wrong"] = (np.sign(t.MT_ET_n - 1) != np.sign(t.ET_n - 1)) & (t.AR > 1.0)
            t["sign_Gax_wrong"] = (np.sign(t.MT_Gax_n - 1) != np.sign(t.Gax_n - 1)) & (t.AR > 1.0)
            t["dev_ET_over_2sd"] = t.dev_ET_pp.abs() > 200*t.ET_n_sd
        res[shape] = t
    # matched-AR comparison rectangle vs ellipse (FE)
    e, r = res["elliptical"], res["rectangular"]
    m = r[r.AR <= e.AR.max()]
    match = pd.DataFrame({"AR": m.AR.values,
                          "FE_ET_rect_over_ellipse": m.ET.values/np.interp(m.AR, e.AR, e.ET),
                          "FE_Gax_rect_over_ellipse": m.Gax.values/np.interp(m.AR, e.AR, e.Gax)})
    # aligned unit cell (Fig. 10)
    al = pd.read_csv(os.path.join(datadir, "nakka2023_fig10_digitised.csv"))
    al["AR"] = [ar_from_beta(b, "elliptical") for b in al.beta]
    mta = [mt_transverse(EF5, NUF5, EM5, NUM5, VF5, ar, 1.0) for ar in al.AR]
    al["MT_E_0"] = [m["E1"]/mt0["E1"] for m in mta]
    al["MT_E_90"] = [m["E2"]/mt0["E1"] for m in mta]
    al["MT_Gax_0"] = [m["G13"]/mt0["G13"] for m in mta]
    al["MT_Gax_90"] = [m["G23"]/mt0["G23"] for m in mta]
    ht0 = halpin_tsai(EF5, EM5, VF5, 2.0)
    al["HT_E_0"] = [halpin_tsai(EF5, EM5, VF5, 2*ar)/ht0 for ar in al.AR]
    al["HT_E_90"] = [halpin_tsai(EF5, EM5, VF5, 2/ar)/ht0 for ar in al.AR]
    # circle, absolute
    c = cr.transverse_estimates(EF5, NUF5, EM5, NUM5, VF5)
    circle_abs = pd.Series({"FE": circ.ET, "MT": c["HS_lower"], "GSC": c["GSC"],
                            "HT": halpin_tsai(EF5, EM5, VF5, 2.0)})
    return res, match, al, circle_abs


# ----------------------------------------------------------------- figures
MT_C, HT_C, GSC_C, FE_C = "#1f5fa8", "#c9731a", "#5a9e4b", "#333333"


def fig2(f, c, path):
    fig, (a, b) = plt.subplots(1, 2, figsize=(7.2, 2.9), sharey=True)
    for ax, g, x in [(a, f, "Vf"), (b, c, "contrast")]:
        ax.axhline(0, color="#999999", lw=0.8, zorder=0)
        ax.errorbar(g[x], g.HT, yerr=g.HT_sd, fmt="s-", color=HT_C, ms=4, lw=1.2, capsize=2, label="Halpin–Tsai (ξ = 2)")
        ax.errorbar(g[x], g.GSC, yerr=g.GSC_sd, fmt="^-", color=GSC_C, ms=4, lw=1.2, capsize=2, label="Generalised self-consistent")
        ax.errorbar(g[x], g.MT, yerr=g.MT_sd, fmt="o-", color=MT_C, ms=4, lw=1.2, capsize=2, label="Mori–Tanaka (= Hashin lower bound)")
        ax.margins(0.04)
    a.set_xlabel("Fibre volume fraction $V_f$"); a.set_ylabel("Error in $E_T$ (%)")
    b.set_xscale("log"); b.set_xticks([10, 30, 100, 300]); b.set_xticklabels(["10", "30", "100", "300"])
    b.set_xlabel("Modulus contrast $E_f/E_m$ ($0.40 \\leq V_f < 0.55$)")
    a.set_title("Error against fibre volume fraction", loc="left"); b.set_title("Error against modulus contrast", loc="left")
    for ax, l in [(a, "a"), (b, "b")]:
        ax.text(-0.16, 1.03, l, transform=ax.transAxes, fontweight="bold", fontsize=10)
    h, l = a.get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=3, frameon=False, fontsize=7, bbox_to_anchor=(0.5, -0.02))
    fig.tight_layout(rect=(0, 0.08, 1, 1)); fig.savefig(path); plt.close(fig)


def fig3(al, res, path):
    fig, axs = plt.subplots(1, 3, figsize=(7.2, 3.2))
    a = axs[0]; a.axhline(1, color="#999999", lw=0.8, zorder=0)
    ar = np.r_[1.0, al.AR]
    a.errorbar(ar, np.r_[1.0, al.FE_E_0], yerr=READ_UNC, fmt="o", color=FE_C, ms=4, capsize=2, label="FE, load ∥ major axis")
    a.errorbar(ar, np.r_[1.0, al.FE_E_90], yerr=READ_UNC, fmt="v", color=FE_C, mfc="white", ms=4, capsize=2, label="FE, load ⊥ major axis")
    for col, lab in [("0", True), ("90", False)]:
        a.plot(ar, np.r_[1.0, al[f"MT_E_{col}"]], "-", color=MT_C, lw=1.2, label="Mori–Tanaka" if lab else None)
        a.plot(ar, np.r_[1.0, al[f"HT_E_{col}"]], "--", color=HT_C, lw=1.2, label="Halpin–Tsai" if lab else None)
    a.set_xlabel("Aspect ratio AR"); a.set_ylabel("$E_T$ / $E_T$(circle)"); a.set_title("Aligned, unit cell", loc="left"); a.margins(0.05)
    for ax, shp, ttl in [(axs[1], "elliptical", "Random, ellipses"), (axs[2], "rectangular", "Random, rounded rect.")]:
        t = res[shp]; ax.axhline(1, color="#999999", lw=0.8, zorder=0)
        ax.errorbar(t.AR, t.ET_n, yerr=t.ET_n_sd, fmt="o", color=FE_C, ms=3.5, capsize=1.5, label="FE, $E_T$")
        ax.errorbar(t.AR, t.Gax_n, yerr=t.Gax_n_sd, fmt="^", color="#7a7a7a", mfc="white", ms=3.5, capsize=1.5, label="FE, $G_{ax}$")
        ax.plot(t.AR, t.MT_ET_n, "-", color=MT_C, lw=1.2, label="MT, $E_T$")
        ax.plot(t.AR, t.MT_Gax_n, ":", color=MT_C, lw=1.4, label="MT, $G_{ax}$")
        ax.set_xlabel("Equivalent-ellipse AR"); ax.set_title(ttl, loc="left"); ax.set_ylim(0.84, 1.48); ax.margins(0.05)
    axs[1].set_ylabel("Property / FE circle value"); axs[1].legend(loc="upper left", frameon=False, fontsize=7)
    for ax, l in zip(axs, "abc"):
        ax.text(-0.2, 1.03, l, transform=ax.transAxes, fontweight="bold", fontsize=10)
    h, l = a.get_legend_handles_labels()
    fig.legend(h, l, loc="lower left", bbox_to_anchor=(0.02, -0.02), ncol=2, frameon=False, fontsize=7)
    fig.tight_layout(rect=(0, 0.12, 1, 1)); fig.savefig(path); plt.close(fig)


def fig4(match, tri, path):
    fig, (a, b) = plt.subplots(1, 2, figsize=(7.2, 2.8))
    a.axhline(1, color=MT_C, lw=1.2, label="Equivalent-ellipse mapping (MT)")
    a.plot(match.AR, match.FE_ET_rect_over_ellipse, "o", color=FE_C, ms=4, label="FE, $E_T$")
    a.plot(match.AR, match.FE_Gax_rect_over_ellipse, "^", color="#7a7a7a", mfc="white", ms=4, label="FE, $G_{ax}$")
    a.set_xlabel("Equivalent-ellipse AR"); a.set_ylabel("Rounded rectangle / ellipse"); a.set_title("Same AR, different shape", loc="left")
    a.legend(loc="lower right", frameon=False, fontsize=7); a.margins(0.05)
    b.axhline(1, color=MT_C, lw=1.2, label="Toolkit (AR = 1)")
    b.errorbar(tri.index, tri.ET_n, yerr=tri.ET_n_sd, fmt="o", color=FE_C, ms=4, capsize=1.5, label="FE, $E_T$")
    b.plot(tri.index, tri.Gax_n, "^", color="#7a7a7a", mfc="white", ms=4, label="FE, $G_{ax}$")
    b.set_xlabel("Shape factor $S$"); b.set_ylabel("Property / FE circle value"); b.set_title("Random, rounded triangles", loc="left")
    b.legend(loc="lower right", frameon=False, fontsize=7); b.margins(0.05)
    for ax, l in [(a, "a"), (b, "b")]:
        ax.text(-0.17, 1.03, l, transform=ax.transAxes, fontweight="bold", fontsize=10)
    fig.tight_layout(); fig.savefig(path); plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--zenodo", required=True)
    ap.add_argument("--data", default=os.path.join(HERE, "data"))
    ap.add_argument("--out", default="benchmark_output")
    ap.add_argument("--fmt", default="pdf")
    A = ap.parse_args(); os.makedirs(A.out, exist_ok=True)
    plt.rcParams.update({"font.size": 8, "axes.spines.top": False, "axes.spines.right": False,
                         "pdf.fonttype": 42, "savefig.dpi": 400, "savefig.bbox": "tight"})
    d = circle_limit(A.zenodo)
    t, f, c = circle_tables(d)
    t.to_csv(os.path.join(A.out, "table_circle_limit.csv")); f.to_csv(os.path.join(A.out, "fig2a_data.csv"))
    c.to_csv(os.path.join(A.out, "fig2b_data.csv"))
    res, match, al, circ = nakka_tables(A.data)
    for k, v in res.items():
        v.to_csv(os.path.join(A.out, f"nakka2023_random_{k}.csv"))
    match.to_csv(os.path.join(A.out, "matched_AR_rect_vs_ellipse.csv"), index=False)
    al.to_csv(os.path.join(A.out, "nakka2023_aligned.csv"), index=False)
    circ.to_csv(os.path.join(A.out, "nakka2023_circle_absolute.csv"))
    fig2(f, c, os.path.join(A.out, f"Figure_2.{A.fmt}"))
    fig3(al, res, os.path.join(A.out, f"Figure_3.{A.fmt}"))
    fig4(match, res["triangular"], os.path.join(A.out, f"Figure_4.{A.fmt}"))
    print(f"n = {len(d)} circular-fibre RVEs; outputs in {A.out}")


if __name__ == "__main__":
    main()
