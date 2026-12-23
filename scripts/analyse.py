"""Select parameters on development phantoms, score on held-out phantoms.

For every filter with free parameters the parameter set with the lowest mean NRMSE over the
development phantoms (seeds 101, 102) of a given (tilt scheme, SNR) is frozen and applied to the
five held-out test phantoms. Reported: mean test NRMSE with a 95 % t-interval, and the paired
difference to the equally tuned Gaussian (negative = better than Gaussian) with its 95 % t-interval.
Oracle rows use the ground truth on every volume and are upper bounds, not methods.

Usage: python scripts/analyse.py BENCH.pkl OUTDIR
"""
from __future__ import annotations

import pickle
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

TUNED = ["gaussian", "butterworth", "hgeom", "switch_v4", "gauss_wedgemask", "geomod", "crowther",
         "fscmod_radial", "fscmod_wedge", "fscmod_geometry", "fscmod_geometry_wrong_axis"]
ORACLE = ["oracle_radial", "oracle_wedge", "oracle_angle", "oracle_geometry", "oracle_geometry_wrong_axis"]
LABEL = {
    "raw": "WBP, unfiltered",
    "gaussian": "Gaussian (tuned sigma)",
    "butterworth": "Butterworth (tuned cut-off, order)",
    "hgeom": "Original Hgeom (tuned alpha)",
    "hgeom_frozen": "Original Hgeom (alpha = 1, as in manuscript)",
    "switch_v4": "Support switch 'v4' (tuned sigma)",
    "gauss_wedgemask": "Gaussian x hard wedge mask (tuned sigma)",
    "geomod": "Geometry-modulated Gaussian (tuned sigma, beta)",
    "crowther": "Crowther plane-distance filter (tuned sigma, T, beta)",
    "fscmod_radial": "Gaussian x half-set FSC weights, radial bins",
    "fscmod_wedge": "Gaussian x half-set FSC weights, wedge bins",
    "fscmod_geometry": "Gaussian x half-set FSC weights, geometry bins",
    "fscmod_geometry_wrong_axis": "Gaussian x half-set FSC weights, geometry bins (wrong axis)",
    "oracle_radial": "Oracle per-shell weights (upper bound)",
    "oracle_wedge": "Oracle per-shell x wedge weights (upper bound)",
    "oracle_angle": "Oracle per-shell x angular-gap classes (upper bound)",
    "oracle_geometry": "Oracle per-shell x plane-distance classes (upper bound)",
    "oracle_geometry_wrong_axis": "Oracle, plane-distance classes from wrong axis (control)",
}


def ci(x):
    x = np.asarray(x, float)
    if len(x) < 2:
        return np.nan
    return stats.t.ppf(0.975, len(x) - 1) * x.std(ddof=1) / np.sqrt(len(x))


def main(pkl, outdir):
    d = pickle.load(open(pkl, "rb"))
    rows = pd.DataFrame(d["rows"])
    alpha1 = int(np.where(np.isclose(d["ALPHA"], 1.0))[0][0])
    out = []
    for (sk, snr), g in rows.groupby(["scheme", "snr"]):
        dev, test = g[g.split == "dev"], g[g.split == "test"]
        vals = {"raw": test["raw"].to_numpy(),
                "hgeom_frozen": np.array([r[alpha1] for r in test["hgeom"]])}
        params = {}
        for m in TUNED:
            devm = np.mean(np.stack(dev[m].to_list()), 0)
            idx = np.unravel_index(np.argmin(devm), devm.shape)
            params[m] = idx
            vals[m] = np.array([np.asarray(r)[idx] for r in test[m]])
        for m in ORACLE:
            vals[m] = test[m].to_numpy(float)
        gauss = vals["gaussian"]
        for m, v in vals.items():
            diff = v - gauss
            out.append(dict(scheme=sk, snr=snr, method=m, label=LABEL[m], n_test=len(v),
                            nrmse_mean=v.mean(), nrmse_ci95=ci(v),
                            diff_vs_gaussian=diff.mean(), diff_ci95=ci(diff),
                            rel_change_pct=100 * (diff / gauss).mean(),
                            params=_fmt(m, params.get(m), d)))
    df = pd.DataFrame(out)
    Path(outdir).mkdir(parents=True, exist_ok=True)
    df.to_csv(Path(outdir) / "benchmark_summary.csv", index=False)
    return df


def _fmt(m, idx, d):
    if idx is None:
        return ""
    S, B, A, Q, O, T, C = d["SIG"], d["BETA"], d["ALPHA"], d["QC"], d["ORD"], d["THICK"], d["CB"]
    if m == "butterworth":
        return f"qc={Q[idx[0]]:.2f}, order={O[idx[1]]}"
    if m == "hgeom":
        return f"alpha={A[idx[0]]:g}"
    if m == "geomod":
        return f"sigma={S[idx[0]]:.2f}, beta={B[idx[1]]:g}"
    if m == "crowther":
        return f"sigma={S[idx[0]]:.2f}, T={T[idx[1]]}, beta={C[idx[2]]:g}"
    return f"sigma={S[idx[0]]:.2f}"


if __name__ == "__main__":
    print(main(sys.argv[1], sys.argv[2]).to_string())
