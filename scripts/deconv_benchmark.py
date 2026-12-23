"""Geometry-calibrated Wiener deconvolution of WBP tomograms (validation).

Idea (Reviewer 2's suggestion, made concrete): the WBP transfer of an acquisition is measured on a
*calibration* phantom simulated with the same tilt geometry (noise-free), per Fourier bin
(radial shell x support class). The target tomogram is then filtered with
    H = Gaussian(sigma) * T / (T^2 + eps),
which boosts partially transferred bins and suppresses bins with no transfer. Bins: radial only,
wedge/in-range, full geometry classes, and geometry classes from a wrong (orthogonal) axis.

Protocol: calibration phantom = seed 101 (noise-free); (sigma, eps) chosen on development phantom
102 per (scheme, SNR); scored on test phantoms 1-5. No ground truth of the target is used.

Usage: python scripts/deconv_benchmark.py OUT.pkl
"""
from __future__ import annotations

import pickle
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from geofilter_et import filters as F, geometry as Gm, metrics as M, simulate as S  # noqa: E402
from benchmark import SCHEMES, SNRS, TEST_SEEDS, SIG  # noqa: E402

EPS = np.array([0.003, 0.01, 0.03, 0.1, 0.3, 1.0])
CAL_SEED, DEV_SEED = 101, 102
BINS = [("radial", "radial", 90.0), ("wedge", "wedge", 90.0), ("geometry", "geometry", 90.0),
        ("geometry_wrong_axis", "geometry", 0.0)]


def calibrate_transfer(ang, n, maps_by_axis):
    ph = S.make_phantom(CAL_SEED, n)
    G = F.rfft3(S.rasterize(ph))
    R = F.rfft3(S.wbp(S.project(ph, ang), ang))
    w = F._rfft_weight(G.shape)
    out = {}
    for name, scheme, axis in BINS:
        lab, nb = F.bin_labels(maps_by_axis[axis], scheme, 48)
        num, den = F.binned_sums(lab, nb, (R * np.conj(G)).real, (G * np.conj(G)).real, weight=w)
        with np.errstate(invalid="ignore", divide="ignore"):
            T = np.where(den > 0, num / den, 0.0)
        T = T / np.max(np.abs(T[: 5 * (nb // 49)]))
        out[name] = (lab, T)
    return out


def run(out, n=192):
    rows = []; t0 = time.time()
    for k, (sk, ang) in enumerate(SCHEMES.items()):
        maps = {90.0: Gm.support_maps((n,) * 3, ang, 90.0), 0.0: Gm.support_maps((n,) * 3, ang, 0.0)}
        K = maps[90.0]["K"]
        HG = {s: F.gaussian(K, s) for s in SIG}
        cal = calibrate_transfer(ang, n, maps)
        Wd = {name: {e: (T / (T * T + e))[lab].astype(np.float32) for e in EPS} for name, (lab, T) in cal.items()}
        for seed in [DEV_SEED] + TEST_SEEDS:
            ph = S.make_phantom(seed, n); G = F.rfft3(S.rasterize(ph)); P = S.project(ph, ang)
            for snr in SNRS:
                rng = np.random.default_rng([seed, int(round(snr * 100)), k])  # same noise as benchmark.py
                h1, h2 = S.add_noise_halves(P, snr, rng)
                Y = (F.rfft3(S.wbp(h1, ang)) + F.rfft3(S.wbp(h2, ang))) / 2
                sc = M.FourierScorer(Y, G)
                res = {"gaussian": np.array([sc.nrmse(HG[s]) for s in SIG])}
                for name in Wd:
                    res["deconv_" + name] = np.array([[sc.nrmse(HG[s] * Wd[name][e]) for e in EPS] for s in SIG])
                rows.append(dict(scheme=sk, snr=snr, seed=seed, split="dev" if seed == DEV_SEED else "test", **res))
                print(f"[{time.time()-t0:6.0f}s] {sk[:2]} seed {seed} snr {snr}: gauss {res['gaussian'].min():.4f} "
                      f"deconv radial {res['deconv_radial'].min():.4f} geometry {res['deconv_geometry'].min():.4f}", flush=True)
                with open(out, "wb") as fh:
                    pickle.dump(dict(rows=rows, SIG=SIG, EPS=EPS), fh)


if __name__ == "__main__":
    run(sys.argv[1])
