"""Real-data validation without ground truth (run on your own machine).

Needs two half tomograms reconstructed from independent halves of the *same* tilt series
(even/odd frames: Warp, AreTomo3 and RELION-5 can write them; or EMPIAR entries that deposit
them) plus the tilt angles and the tilt-axis angle.

What it does
  1. Reports the acquisition's support statistics (wedge fraction, poor-support class,
     Crowther frequency for the stated thickness).
  2. Computes the half-set FSC in each Fourier support class (on-plane ... mid-gap, wedge
     margin, deep wedge) per radial shell: the experimental counterpart of Fig. 3.
  3. Applies each filter to the full (average) tomogram with its parameters frozen from the
     simulation study and writes the results as MRC files, plus central-slice PNGs.
  4. Cross-validation that needs no ground truth: filters are fitted on half 1 and scored by
     their correlation with the independent half 2 (and vice versa).

Usage
  python scripts/run_real_data.py --even even.mrc --odd odd.mrc --tlt tomo.tlt --axis 84.11 \
         --thickness 150 --out results_real/ [--crop 256]

The tilt-axis convention is that of geofilter_et.geometry: degrees counter-clockwise from +x in
the x-y plane of the tomogram (IMOD rotation -95.89 -> 84.11).  Check it with --check-axis, which
prints the half-set FSC in the wedge for the stated axis and for the orthogonal one: the correct
axis gives the lower wedge FSC.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from geofilter_et import filters as F, geometry as Gm, metrics as M  # noqa: E402
from geofilter_et.io import read_mrc, write_mrc  # noqa: E402


def crop(v, n):
    if n is None:
        return v
    c = [s // 2 for s in v.shape]
    return v[c[0] - n // 2:c[0] + n // 2, c[1] - n // 2:c[1] + n // 2, c[2] - n // 2:c[2] + n // 2]


def class_fsc(V1, V2, maps, nshell=24):
    lab, nb = F.bin_labels(maps, "geometry", nshell)
    return M.fsc_curve(V1, V2, lab, nb).reshape(nshell + 1, -1)[:nshell]


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--even", required=True); p.add_argument("--odd", required=True)
    p.add_argument("--tlt", required=True); p.add_argument("--axis", type=float, required=True)
    p.add_argument("--thickness", type=float, default=None, help="specimen thickness in voxels")
    p.add_argument("--crop", type=int, default=256)
    p.add_argument("--defocus", type=float, default=4.0, help="mean defocus (um) for the calibration phantom's CTF")
    p.add_argument("--sigma", type=float, default=None, help="Gaussian sigma (default: chosen by half-set CV)")
    p.add_argument("--out", required=True)
    p.add_argument("--check-axis", action="store_true")
    a = p.parse_args(argv)
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)

    ang = Gm.read_tlt(a.tlt)
    e, vox = read_mrc(a.even); o, _ = read_mrc(a.odd)
    e, o = crop(e, a.crop), crop(o, a.crop)
    e = (e - e.mean()) / e.std(); o = (o - o.mean()) / o.std()
    full = (e + o) / 2
    maps = Gm.support_maps(full.shape, ang, a.axis)
    V1, V2 = F.rfft3(e), F.rfft3(o)

    ins = (maps["q"] <= 1) & (maps["K"] > 0)
    rep = {"n_tilts": int(len(ang)), "range": [float(ang.min()), float(ang.max())],
           "spacing": maps["spacing"], "wedge_fraction": float(maps["wedge"][ins].mean()),
           "poor_support_fraction": float((maps["theta"] > maps["spacing"] / 2)[ins].mean())}
    if a.thickness:
        rep["crowther_q"] = Gm.crowther_q(full.shape[-1], maps["max_gap"], a.thickness)
    fsc = class_fsc(V1, V2, maps)
    np.savetxt(out / "halfset_fsc_by_class.csv", fsc, delimiter=",",
               header="on-plane(<0.5),0.5-1,1-2,2-4,>=4 Fourier voxels,wedge margin,wedge<=10deg,deep wedge; rows = q shells of 1/24")
    if a.check_axis:
        mw = Gm.support_maps(full.shape, ang, a.axis + 90)
        fw = class_fsc(V1, V2, mw)
        rep["deep_wedge_fsc_mean_q0.2-0.6"] = {"stated_axis": float(np.nanmean(fsc[5:14, 7])),
                                               "orthogonal_axis": float(np.nanmean(fw[5:14, 7]))}

    # half-set cross-validation: filter half 1, correlate with half 2 (independent noise)
    def cv(H):
        return 0.5 * (M.pearson(F.apply_transfer(e, H), o) + M.pearson(F.apply_transfer(o, H), e))

    K = maps["K"]
    sig = np.geomspace(0.4, 5, 16)
    cv_g = np.array([cv(F.gaussian(K, s)) for s in sig])
    s_best = a.sigma or float(sig[np.argmax(cv_g)])
    filters = {"gaussian": F.gaussian(K, s_best)}
    if a.thickness:
        RT = np.exp(-0.5 * (maps["dmin"] * a.thickness) ** 2).astype(np.float32)
        for b in (1.0, 4.0):
            filters[f"crowther_b{b:g}"] = filters["gaussian"] * np.exp(-b * (1 - RT))
    filters["geomod_b8"] = F.geomod(K, maps["q"], maps["theta"], maps["spacing"], s_best, 8.0)
    # geometry-calibrated deconvolution; defaults from the simulation study (192^3, ~10 A/px).
    # NB half-set CV cannot judge the wedge/gap bins (their artefacts are reproducible), so its
    # cv_correlation is reported but parameters are not tuned on it.
    from geofilter_et.deconv import deconvolution_transfer
    if len(set(full.shape)) == 1:
        for nm, sch in (("deconv_radial", "radial"), ("deconv_geometry", "geometry")):
            filters[nm] = deconvolution_transfer(full.shape, ang, a.axis, sigma=1.2, eps=0.03, scheme=sch,
                                                 thickness=a.thickness, apix=vox, defocus=a.defocus * 1e4)
    rep["cv_correlation"] = {k: float(cv(H)) for k, H in filters.items()}
    rep["gaussian_sigma"] = s_best
    for k, H in filters.items():
        write_mrc(out / f"full_{k}.mrc", F.apply_transfer(full, H), vox)
    (out / "report.json").write_text(json.dumps(rep, indent=2))
    print(json.dumps(rep, indent=2))

    try:
        import matplotlib.pyplot as plt
        c = full.shape[0] // 2
        fig, ax = plt.subplots(2, len(filters) + 1, figsize=(3 * (len(filters) + 1), 6))
        for j, (k, v) in enumerate([("raw", full)] + [(k, F.apply_transfer(full, H)) for k, H in filters.items()]):
            for i, sl in enumerate((v[c], v[:, full.shape[1] // 2, :])):
                lo, hi = np.percentile(sl, [1, 99]); ax[i, j].imshow(sl, cmap="gray", vmin=lo, vmax=hi)
                ax[i, j].set_xticks([]); ax[i, j].set_yticks([])
            ax[0, j].set_title(k)
        fig.savefig(out / "slices.png", dpi=200, bbox_inches="tight")
    except ImportError:
        pass


if __name__ == "__main__":
    main()
