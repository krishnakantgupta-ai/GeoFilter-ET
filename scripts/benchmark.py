"""Benchmark: geometry-aware vs isotropic filters on simulated crowded tomograms.

For every (tilt scheme, SNR, phantom seed) the script simulates a tilt series (analytic
projections, phase-flipped CTF, exposure filtering, two half-dose noise realisations), reconstructs
both halves by WBP and scores, in Fourier space, every filter over its full parameter grid. The
complete sweep curves are saved, so parameter selection on development phantoms and evaluation on
held-out phantoms are done afterwards (``analyse.py``) without re-running anything.

Usage:  python scripts/benchmark.py OUT.pkl [--n 192] [--quick]
"""
from __future__ import annotations

import argparse
import pickle
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from geofilter_et import filters as F, geometry as Gm, metrics as M, simulate as S  # noqa: E402

SCHEMES = {
    "A: -74/+46, 3 deg (Position056)": np.linspace(-74.0, 45.99, 41),
    "B: +/-60, 2 deg": np.arange(-60.0, 60.01, 2.0),
    "C: +/-60, 5 deg": np.arange(-60.0, 60.01, 5.0),
}
SNRS = [0.1, 1.0, 10.0]
DEV_SEEDS = [101, 102]
TEST_SEEDS = [1, 2, 3, 4, 5]

SIG = np.geomspace(0.4, 5.0, 24)
BETA = np.array([0.0, 1.0, 2.0, 4.0, 8.0, 16.0, 32.0, 64.0, 128.0, 1e3])
ALPHA = np.array([0.5, 1, 2, 4, 8, 16, 32, 64])
QC = np.linspace(0.1, 1.0, 19)
ORD = (2, 4, 8)
BINNINGS = ["radial", "wedge", "angle", "geometry"]
THICK = (40, 77, 120)  # assumed specimen thickness (voxels); the phantom lamella is 0.4 N = 77
CB = (1.0, 4.0, 30.0)


def geometry_bundle(shape, angles):
    m = Gm.support_maps(shape, angles, 90.0)
    mw = Gm.support_maps(shape, angles, 0.0)  # control: same acquisition, wrong (orthogonal) axis
    R = F.reliability(shape, angles, 90.0)
    labs = {b: F.bin_labels(m, b, 48) for b in BINNINGS}
    labs["geometry_wrong_axis"] = F.bin_labels(mw, "geometry", 48)
    RT = {T: np.exp(-0.5 * (m["dmin"] * T) ** 2).astype(np.float32) for T in THICK}
    return dict(m=m, mw=mw, R=R, labs=labs, RT=RT)


def score_volume(V1, V2, G, gb):
    Y = (V1 + V2) / 2
    sc = M.FourierScorer(Y, G)
    m, R = gb["m"], gb["R"]
    K, q, th, sp, wed = m["K"], m["q"], m["theta"], m["spacing"], m["wedge"]
    res = {"raw": sc.nrmse(np.ones(Y.shape, np.float32))}
    HG = {s: F.gaussian(K, s) for s in SIG}
    res["gaussian"] = np.array([sc.nrmse(HG[s]) for s in SIG])
    res["gaussian_removed"] = np.array([sc.removed_fraction(HG[s]) for s in SIG])
    res["butterworth"] = np.array([[sc.nrmse(F.butterworth(q, c, o)) for o in ORD] for c in QC])
    res["hgeom"] = np.array([sc.nrmse(F.hgeom(R, q, a)) for a in ALPHA])
    Hg1 = F.hgeom(R, q, 1.0)
    res["switch_v4"] = np.array([sc.nrmse(F.support_switch(HG[s], Hg1, th, sp)) for s in SIG])
    notw = (~wed).astype(np.float32)
    res["gauss_wedgemask"] = np.array([sc.nrmse(HG[s] * notw) for s in SIG])
    S_ = 1.0 / (1.0 + np.exp(-(th / (sp / 2.0) - 1.0) / 0.25))
    geo = {b: np.exp(-b * S_ * q**2).astype(np.float32) for b in BETA}
    res["geomod"] = np.array([[sc.nrmse(HG[s] * geo[b]) for b in BETA] for s in SIG])
    res["geomod_removed"] = np.array([[sc.removed_fraction(HG[s] * geo[b]) for b in BETA] for s in SIG])
    # Crowther filter: attenuate by Fourier distance to the nearest sampled plane relative to 1/T
    res["crowther"] = np.array([[[sc.nrmse(HG[s] * np.exp(-b * (1 - gb["RT"][T]))) for b in CB] for T in THICK] for s in SIG])
    # binned filters: oracle (ground-truth optimal, upper bound) and data-driven FSC modulation
    labR, nbR = gb["labs"]["radial"]
    WR, _, _ = F.fsc_wiener_weights(V1, V2, labR, nbR)
    for name, (lab, nb) in gb["labs"].items():
        Wo = F.oracle_weights(Y, G, lab, nb)
        res[f"oracle_{name}"] = sc.nrmse(F.apply_binned(Wo, lab))
        Wf, _, _ = F.fsc_wiener_weights(V1, V2, lab, nb)
        ncl = nb // (nbR)
        rel = np.minimum(Wf / np.maximum(np.repeat(WR, ncl), 1e-3), 1.0)[lab].astype(np.float32)
        res[f"fscmod_{name}"] = np.array([sc.nrmse(HG[s] * rel) for s in SIG])
    return res


def run(out, n=192, quick=False):
    seeds = DEV_SEEDS + TEST_SEEDS
    schemes, snrs = SCHEMES, SNRS
    if quick:
        seeds, schemes, snrs = [101, 1], dict(list(SCHEMES.items())[:1]), [1.0]
    rows = []
    t0 = time.time()
    gbs = {k: geometry_bundle((n,) * 3, a) for k, a in schemes.items()}
    for seed in seeds:
        ph = S.make_phantom(seed, n)
        gt = S.rasterize(ph)
        G = F.rfft3(gt)
        for sk, ang in schemes.items():
            P = S.project(ph, ang)
            for snr in snrs:
                rng = np.random.default_rng([seed, int(round(snr * 100)), list(SCHEMES).index(sk)])
                h1, h2 = S.add_noise_halves(P, snr, rng)
                V1 = F.rfft3(S.wbp(h1, ang)); V2 = F.rfft3(S.wbp(h2, ang))
                res = score_volume(V1, V2, G, gbs[sk])
                rows.append(dict(seed=seed, split="dev" if seed in DEV_SEEDS else "test", scheme=sk, snr=snr, **res))
                print(f"[{time.time()-t0:7.0f}s] seed {seed} {sk[:2]} snr {snr}: raw {res['raw']:.3f} "
                      f"gauss {res['gaussian'].min():.3f} geomod {res['geomod'].min():.3f} "
                      f"oracle R/W/G {res['oracle_radial']:.3f}/{res['oracle_wedge']:.3f}/{res['oracle_geometry']:.3f}",
                      flush=True)
                with open(out, "wb") as fh:
                    pickle.dump(dict(rows=rows, SIG=SIG, BETA=BETA, ALPHA=ALPHA, QC=QC, ORD=ORD, THICK=THICK, CB=CB, n=n), fh)
    return rows


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--n", type=int, default=192)
    ap.add_argument("--quick", action="store_true")
    a = ap.parse_args()
    run(a.out, a.n, a.quick)
