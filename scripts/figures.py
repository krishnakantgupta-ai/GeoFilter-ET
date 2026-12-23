"""Figure functions for the GeoFilter-ET v2 validation (each returns a matplotlib Figure).

``example_volume`` recomputes one representative simulated tomogram; the benchmark figures read
``benchmark_summary.csv`` written by analyse.py.  Run as a script to write every figure:

    python scripts/figures.py tables/benchmark_summary.csv figures/
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap, BoundaryNorm

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from geofilter_et import filters as F, geometry as Gm, metrics as M, simulate as S  # noqa: E402

ANG_A = np.linspace(-74.0, 45.99, 41)
SCHEMES = {"A": np.linspace(-74.0, 45.99, 41), "B": np.arange(-60.0, 60.01, 2.0), "C": np.arange(-60.0, 60.01, 5.0)}
CLASS_NAMES = ["on plane\n(<0.5 vox)", "0.5-1 vox", "1-2 vox", "2-4 vox", ">=4 vox", "wedge margin", "wedge <=10 deg", "deep wedge"]
CLASS_COLORS = ["#08306b", "#2171b5", "#6baed6", "#c6dbef", "#f7fbff", "#fdd49e", "#fc8d59", "#b30000"]


def example_volume(seed=1, snr=1.0, n=192, angles=ANG_A):
    ph = S.make_phantom(seed, n)
    gt = S.rasterize(ph)
    P = S.project(ph, angles)
    rng = np.random.default_rng([seed, int(round(snr * 100)), 0])
    h1, h2 = S.add_noise_halves(P, snr, rng)
    r1, r2 = S.wbp(h1, angles), S.wbp(h2, angles)
    clean = S.wbp(P, angles)
    return dict(gt=gt, r1=r1, r2=r2, full=(r1 + r2) / 2, clean=clean, angles=angles, n=n)


def _central_xz(a):
    """kx-kz central section (ky = 0) of an rfft-layout array, fftshifted along kz; kx >= 0 only."""
    sec = a[:, 0, :]
    return np.fft.fftshift(sec, axes=0)


def fig_support(n=192, thickness=None):
    """thickness=None: gap threshold of one Fourier voxel (1/N, specimen extent ~ box)."""
    thickness = n if thickness is None else thickness
    m = Gm.support_maps((n,) * 3, ANG_A, 90.0)
    cls = Gm.support_classes(m, "geometry")
    poor = (m["theta"] > m["spacing"] / 2)
    fig = plt.figure(figsize=(6.7, 2.6))
    ax = [fig.add_axes([0.07, 0.17, 0.2, 0.7]), fig.add_axes([0.52, 0.17, 0.19, 0.7]), fig.add_axes([0.82, 0.17, 0.18, 0.7])]
    cax = fig.add_axes([0.28, 0.17, 0.012, 0.7])
    ext = [0, 0.5 / 0.5, -1, 1]  # kx in [0, Nyquist], kz in [-Nyq, Nyq] (normalised q units)
    cmap = ListedColormap(CLASS_COLORS)
    im = ax[0].imshow(_central_xz(cls), origin="lower", extent=ext, cmap=cmap,
                      norm=BoundaryNorm(np.arange(-0.5, 8.5), 8), aspect="auto", interpolation="nearest")
    ax[0].set_title("Support classes ($k_y$ = 0)")
    ax[0].set_xlabel("$k_x$ / Nyquist"); ax[0].set_ylabel("$k_z$ / Nyquist")
    cb = fig.colorbar(im, cax=cax, ticks=range(8))
    cb.ax.set_yticklabels([c.replace("\n", " ") for c in CLASS_NAMES])
    show = np.where(_central_xz(m["wedge"]), 1, 0) + np.where(_central_xz(poor), 1, 0)
    ax[1].imshow(show, origin="lower", extent=ext, cmap=ListedColormap(["white", "#bdbdbd", "#252525"]),
                 vmin=-0.5, vmax=2.5, aspect="auto", interpolation="nearest")
    ax[1].set_title("Half-step criterion")
    ax[1].set_xlabel("$k_x$ / Nyquist"); ax[1].set_ylabel("$k_z$ / Nyquist")
    from matplotlib.patches import Patch
    ax[1].legend(handles=[Patch(facecolor="#252525", label="theta > step/2"), Patch(facecolor="#bdbdbd", label="rest of wedge")],
                 loc="upper right", handlelength=1.0, borderaxespad=0.2)
    qb = np.linspace(0, 1, 26); qc = 0.5 * (qb[1:] + qb[:-1])
    styles = {"A": ("-", "o"), "B": ("--", "s"), "C": (":", "^")}
    for k, ang in SCHEMES.items():
        mk = Gm.support_maps((n,) * 3, ang, 90.0)
        beyond = (mk["dmin"] * thickness > 1) & ~mk["wedge"]
        frac = [beyond[(mk["q"] >= a) & (mk["q"] < b) & ~mk["wedge"]].mean() for a, b in zip(qb[:-1], qb[1:])]
        ls, mkr = styles[k]
        lab = {"A": "-74/+46, 3 deg", "B": "+/-60, 2 deg", "C": "+/-60, 5 deg"}[k]
        ax[2].plot(qc, frac, ls=ls, marker=mkr, ms=3, color="#252525", label=lab)
    ax[2].set_xlabel("Spatial frequency / Nyquist")
    ax[2].set_ylabel("In-range voxels >1 Fourier\nvoxel from a plane (fraction)")
    ax[2].set_title("Gaps open with frequency")
    ax[2].legend(loc="upper left")
    ax[2].set_ylim(-0.03, 1.03); ax[2].margins(x=0.04)
    return fig


def fig_signal_by_class(ex, nshell=24):
    m = Gm.support_maps(ex["gt"].shape, ex["angles"], 90.0)
    lab, nb = F.bin_labels(m, "geometry", nshell)
    G = F.rfft3(ex["gt"])
    q = (np.arange(nshell) + 0.5) / nshell
    show = [(0, "on plane (<0.5 Fourier vox)", "-", "o"), (1, "0.5-1 vox from plane", "--", "s"), (2, "1-2 vox from plane", ":", "D"),
            (5, "wedge margin", "-.", "^"), (7, "deep wedge (>10 deg)", "-", "x")]
    colors = {0: "#08306b", 1: "#2171b5", 2: "#6baed6", 5: "#f16913", 7: "#a50f15"}
    fig, ax = plt.subplots(1, 2, figsize=(6.9, 2.7), sharey=True, gridspec_kw=dict(wspace=0.08))
    for a, (vol, title) in zip(ax, [(ex["clean"], "Noise-free WBP"), (ex["full"], "WBP, SNR 1")]):
        fsc = M.fsc_curve(F.rfft3(vol), G, lab, nb).reshape(nshell + 1, -1)[:nshell]
        for c, name, ls, mk in show:
            a.plot(q, fsc[:, c], ls=ls, marker=mk, ms=3, color=colors[c], label=name)
        a.axhline(0, color="#9e9e9e", lw=0.6)
        a.set_title(title); a.set_xlabel("Spatial frequency / Nyquist")
        a.axvline(Gm.crowther_q(ex["n"], 3.0), color="#6B6B6B", lw=0.8, ls=(0, (2, 2)))
    ax[1].text(Gm.crowther_q(ex["n"], 3.0) + 0.02, -0.64, "Crowther (D = box)", color="#6B6B6B", va="bottom", ha="left")
    ax[0].set_ylabel("FSC with ground truth")
    h, l = ax[0].get_legend_handles_labels()
    fig.subplots_adjust(bottom=0.33)
    fig.legend(h, l, loc="lower center", ncol=3, bbox_to_anchor=(0.5, 0.0))
    ax[0].set_ylim(-0.66, 1.05)
    return fig


def fig_fsc_blindspot(ex, nshell=24):
    """Half-set FSC (what users can measure) vs FSC with the ground truth, per support class."""
    m = Gm.support_maps(ex["gt"].shape, ex["angles"], 90.0)
    lab, nb = F.bin_labels(m, "geometry", nshell)
    V1, V2 = F.rfft3(ex["r1"]), F.rfft3(ex["r2"]); Y = (V1 + V2) / 2; G = F.rfft3(ex["gt"])
    fh = M.fsc_curve(V1, V2, lab, nb).reshape(nshell + 1, -1)[:nshell]
    r = 2 * fh / (1 + fh)
    fsc_full_half = np.sign(r) * np.sqrt(np.abs(r))  # C_ref: expected FSC of the averaged map against the truth
    ft = M.fsc_curve(Y, G, lab, nb).reshape(nshell + 1, -1)[:nshell]
    q = (np.arange(nshell) + 0.5) / nshell
    show = [(0, "on plane (<0.5 vox)", "#08306b", "o"), (2, "1-2 vox from plane", "#6baed6", "D"), (7, "deep wedge", "#a50f15", "x")]
    fig, ax = plt.subplots(1, 3, figsize=(6.9, 2.5), sharey=True, gridspec_kw=dict(wspace=0.08))
    for a, (c, name, col, mk) in zip(ax, show):
        a.plot(q, fsc_full_half[:, c], ls="--", marker=mk, ms=3, color=col, mfc="white", label="half-set estimate")
        a.plot(q, ft[:, c], ls="-", marker=mk, ms=3, color=col, label="true (vs truth)")
        a.axhline(0, color="#9e9e9e", lw=0.6)
        a.set_title(name); a.set_xlabel("Spatial frequency / Nyquist")
        a.set_xlim(-0.03, 1.03)
    ax[0].set_ylabel("FSC of averaged map")
    ax[0].legend(loc="lower left")
    ax[0].set_ylim(-0.6, 1.05)
    return fig


def tuned_transfers(ex, params):
    """Transfers at the parameters chosen on development phantoms (dict from benchmark_summary)."""
    m = Gm.support_maps(ex["gt"].shape, ex["angles"], 90.0)
    K, q = m["K"], m["q"]
    out = {"Gaussian": F.gaussian(K, params["gaussian"]["sigma"])}
    p = params["geomod"]
    out["Geometry-modulated"] = F.geomod(K, q, m["theta"], m["spacing"], p["sigma"], p["beta"])
    p = params["crowther"]
    RT = np.exp(-0.5 * (m["dmin"] * p["T"]) ** 2).astype(np.float32)
    out["Crowther filter"] = F.gaussian(K, p["sigma"]) * np.exp(-p["beta"] * (1 - RT))
    Y = F.rfft3(ex["full"]); G = F.rfft3(ex["gt"])
    lab, nb = F.bin_labels(m, "geometry", 48)
    out["Oracle (geometry bins)"] = F.apply_binned(F.oracle_weights(Y, G, lab, nb), lab)
    return out


def fig_slices(ex, transfers, zoom=None):
    vols = [("Ground truth", ex["gt"]), ("WBP", ex["full"])] + [(k, F.apply_transfer(ex["full"], H)) for k, H in transfers.items()]
    n = ex["n"]; c = n // 2
    fig, ax = plt.subplots(2, len(vols), figsize=(7.2, 2.75), gridspec_kw=dict(wspace=0.04, hspace=0.12))
    for j, (name, v) in enumerate(vols):
        cal = M.calibrate(v, ex["gt"]) if j else v
        lo, hi = np.percentile(ex["gt"], [0.5, 99.8]) if name != "WBP" else np.percentile(v, [1, 99.5])
        if name == "WBP":
            cal = v
        ax[0, j].imshow(cal[c], cmap="gray", vmin=lo, vmax=hi)
        ax[1, j].imshow(cal[:, c, :], cmap="gray", vmin=lo, vmax=hi)
        r = M.nrmse_cal(v, ex["gt"]) if j else None
        ax[0, j].set_title(name if r is None else f"{name}\nNRMSE {r:.3f}", fontsize=7)
        for a in ax[:, j]:
            a.set_xticks([]); a.set_yticks([])
    ax[0, 0].set_ylabel("x-y slice"); ax[1, 0].set_ylabel("x-z slice")
    return fig


BENCH_METHODS = [("hgeom_frozen", "Geometry attenuation (alpha = 1)"), ("switch_v4", "Support switch"),
                 ("geomod", "Geometry-modulated Gaussian"), ("crowther", "Crowther plane-distance filter"),
                 ("deconv_radial", "Calibrated deconv., radial bins"), ("deconv_geometry", "Calibrated deconv., geometry bins"),
                 ("deconv_geometry_wrong_axis", "Calibrated deconv., wrong axis"), ("oracle_geometry", "Ceiling: optimal geometry weights")]


def tidy_results(bench_csv, deconv_csv):
    """One table: scheme, snr, method, pct (NRMSE change vs tuned Gaussian, %), ci (95 % half-width)."""
    b = pd.read_csv(bench_csv)
    g = b[b.method == "gaussian"].set_index(["scheme", "snr"])["nrmse_mean"]
    b = b.join(g.rename("g"), on=["scheme", "snr"])
    t1 = pd.DataFrame(dict(scheme=b.scheme, snr=b.snr, method=b.method, pct=b.rel_change_pct, ci=100 * b.diff_ci95 / b.g))
    d = pd.read_csv(deconv_csv)
    d = d[d.method.str.startswith("deconv")]
    t2 = pd.DataFrame(dict(scheme=d.scheme, snr=d.snr, method=d.method, pct=d.pct_vs_gaussian, ci=d.ci_vs_gaussian))
    return pd.concat([t1, t2], ignore_index=True)


def fig_benchmark(t, xlim=(-24, 20)):
    methods = BENCH_METHODS
    schemes = sorted(t.scheme.unique())
    snr_style = {0.1: ("o", "#9ecae1"), 1.0: ("s", "#4292c6"), 10.0: ("D", "#08306b")}
    fig, ax = plt.subplots(1, len(schemes), figsize=(6.0, 3.3), sharey=True, gridspec_kw=dict(wspace=0.08))
    y = np.arange(len(methods))[::-1].astype(float)
    for a, sk in zip(ax, schemes):
        a.axhspan(y[-1] - 0.5, y[-1] + 0.5, color="#f0f0f0", zorder=0)
        for k, (snr, (mk, col)) in enumerate(snr_style.items()):
            d = t[(t.scheme == sk) & (t.snr == snr)].set_index("method")
            x = np.array([d.loc[m, "pct"] for m, _ in methods])
            e = np.array([d.loc[m, "ci"] for m, _ in methods])
            yy = y + (1 - k) * 0.24
            a.errorbar(np.clip(x, *xlim), yy, xerr=np.where(x > xlim[1], 0, e), fmt=mk, ms=3.5, color=col,
                       mec="#252525", mew=0.4, elinewidth=0.8, capsize=0, label=f"SNR {snr:g}")
            for xi, yi in zip(x, yy):
                if xi > xlim[1]:
                    a.annotate("", xy=(xlim[1], yi), xytext=(xlim[1] - 4, yi),
                               arrowprops=dict(arrowstyle="->", color="#6B6B6B", lw=0.6))
        a.axvline(0, color="#252525", lw=0.8)
        a.set_title(sk.split(" (")[0].replace("A: ", "A: ").replace("+/-", "\u00b1"))
        a.set_xlim(*xlim)
        a.set_xlabel("NRMSE vs tuned\nGaussian (%)")
    ax[0].set_yticks(y); ax[0].set_yticklabels([lab for _, lab in methods])
    ax[0].set_ylim(y[-1] - 0.6, y[0] + 0.6)
    h, l = ax[0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", ncol=3, bbox_to_anchor=(0.6, 1.06))
    return fig


def fig_oracle(df):
    ors = [("oracle_wedge", "wedge bins"), ("oracle_angle", "angular-gap bins"), ("oracle_geometry", "plane-distance bins"),
           ("oracle_geometry_wrong_axis", "plane-distance, wrong axis")]
    schemes = sorted(df.scheme.unique())
    snrs = sorted(df.snr.unique())
    fig, ax = plt.subplots(1, len(schemes), figsize=(7.2, 2.6), sharey=True, gridspec_kw=dict(wspace=0.06))
    marks = ["o", "s", "D", "x"]; cols = ["#fd8d3c", "#6baed6", "#08306b", "#9e9e9e"]
    for a, sk in zip(ax, schemes):
        for (m, lab), mk, col in zip(ors, marks, cols):
            vals = []
            for snr in snrs:
                d = df[(df.scheme == sk) & (df.snr == snr)].set_index("method")
                vals.append(100 * (d.loc[m, "nrmse_mean"] - d.loc["oracle_radial", "nrmse_mean"]) / d.loc["oracle_radial", "nrmse_mean"])
            a.plot(range(len(snrs)), vals, marker=mk, ms=4, color=col, label=lab, lw=1)
        a.axhline(0, color="#252525", lw=0.8)
        a.set_xticks(range(len(snrs))); a.set_xticklabels([f"{s:g}" for s in snrs])
        a.set_xlabel("Projection SNR"); a.set_title(sk.split(" (")[0], fontsize=8)
        a.margins(x=0.1)
    ax[0].set_ylabel("Best achievable NRMSE vs\nradial-only weights (%)")
    ax[-1].legend(loc="lower left", fontsize=6)
    return fig


def fig_pareto(ex, sig=np.geomspace(0.4, 5, 24), betas=(0, 8, 64, 1000)):
    m = Gm.support_maps(ex["gt"].shape, ex["angles"], 90.0)
    sc = M.FourierScorer(F.rfft3(ex["full"]), F.rfft3(ex["gt"]))
    fig, ax = plt.subplots(figsize=(3.4, 2.7))
    cols = ["#252525", "#6baed6", "#2171b5", "#08306b"]; mks = ["o", "s", "^", "D"]
    for b, col, mk in zip(betas, cols, mks):
        y = [sc.nrmse(F.geomod(m["K"], m["q"], m["theta"], m["spacing"], s, b)) for s in sig]
        ax.plot(sig, y, marker=mk, ms=2.5, lw=1, color=col, label="Gaussian (beta = 0)" if b == 0 else f"beta = {b:g}")
    ax.set_xscale("log")
    from matplotlib.ticker import NullFormatter
    ax.set_xticks([0.5, 1, 2, 5]); ax.set_xticklabels(["0.5", "1", "2", "5"])
    ax.xaxis.set_minor_formatter(NullFormatter())
    ax.set_xlabel("Gaussian sigma (voxels)")
    ax.set_ylabel("NRMSE vs ground truth")
    ax.set_title("Geometry term never beats the Gaussian")
    ax.legend(loc="upper right")
    ax.margins(0.04)
    return fig


if __name__ == "__main__":
    # usage: python figures.py ../tables ../figures
    tables, outdir = Path(sys.argv[1]), Path(sys.argv[2]); outdir.mkdir(parents=True, exist_ok=True)
    save = dict(dpi=400, bbox_inches="tight")
    fig_support().savefig(outdir / "fig1_support_geometry.png", **save)
    ex = example_volume()
    fig_signal_by_class(ex).savefig(outdir / "fig2_signal_by_class.png", **save)
    fig_fsc_blindspot(ex).savefig(outdir / "fig3_fsc_blindspot.png", **save)
    t = tidy_results(tables / "benchmark_summary.csv", tables / "deconv_summary.csv")
    fig_benchmark(t).savefig(outdir / "fig4_benchmark.png", **save)
    fig_pareto(ex).savefig(outdir / "fig6_strength_sweep.png", **save)
    # fig5 (slices) needs the calibrated transfers: see REPORT.md / deconv_benchmark.calibrate_transfer
