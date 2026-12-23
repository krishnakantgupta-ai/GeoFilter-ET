"""Command-line interface.

Examples
--------
Geometry-calibrated Wiener deconvolution (default method; cubic volume)::

    geofilter-et --tomo tomo.mrc --tlt tomo.tlt --axis 84.11 --method deconv \
                 --sigma 1.2 --eps 0.03 -o tomo_deconv.mrc

Data-driven Wiener filter from even/odd half tomograms (no parameters)::

    geofilter-et --tomo full.mrc --even even.mrc --odd odd.mrc --tlt tomo.tlt --axis 84.11 \
                 --method fsc-wiener -o full_wiener.mrc

Report the support statistics of an acquisition::

    geofilter-et --tlt tomo.tlt --axis 84.11 --report --size 256
"""
from __future__ import annotations

import argparse
import json

import numpy as np

from .filters import filter_volume, filter_tiled
from .geometry import read_tlt, support_maps, crowther_q
from .io import read_mrc, write_mrc


def main(argv=None):
    p = argparse.ArgumentParser(prog="geofilter-et", description="Acquisition-geometry-aware filtering of cryo-ET tomograms")
    p.add_argument("--tomo", help="input tomogram (.mrc), indexed z,y,x with z the beam axis")
    p.add_argument("--tlt", required=True, help="tilt angles file (.tlt/.rawtlt), degrees")
    p.add_argument("--axis", type=float, default=90.0,
                   help="tilt-axis angle in the x-y plane, deg counter-clockwise from +x (default 90 = along y)")
    p.add_argument("--method", default="deconv", choices=["deconv", "geomod", "hgeom", "gaussian", "fsc-wiener"])
    p.add_argument("--eps", type=float, default=0.03, help="Wiener regularisation for --method deconv")
    p.add_argument("--even"); p.add_argument("--odd")
    p.add_argument("--sigma", type=float, default=1.0)
    p.add_argument("--beta", type=float, default=4.0)
    p.add_argument("--alpha", type=float, default=1.0)
    p.add_argument("--scheme", default="geometry", choices=["radial", "wedge", "angle", "geometry"])
    p.add_argument("--tile", type=int, default=0,
                   help="filter in overlapping cubic tiles of this size (needed for non-cubic tomograms with deconv)")
    p.add_argument("--overlap", type=int, default=32)
    p.add_argument("--thickness", type=float, default=None, help="specimen thickness (voxels) for the deconv calibration")
    p.add_argument("--defocus", type=float, default=4.0, help="mean defocus (um) for the deconv calibration CTF")
    p.add_argument("--ctf", default="flip", choices=["flip", "none", "signed"],
                   help="CTF in the deconv calibration: flip = phase-flipped data, none = no CTF "
                        "(phase plate, or CTF flat to Nyquist), signed = data not CTF-corrected")
    p.add_argument("--dose", type=float, default=3.0, help="dose per tilt (e/A^2) for the calibration exposure filter")
    p.add_argument("-o", "--out")
    p.add_argument("--report", action="store_true", help="print support statistics and exit")
    p.add_argument("--size", type=int, default=256, help="box size for --report")
    a = p.parse_args(argv)

    angles = read_tlt(a.tlt)
    if a.report:
        m = support_maps((a.size,) * 3, angles, a.axis)
        ins = (m["q"] <= 1) & (m["K"] > 0)
        poor = m["theta"] > m["spacing"] / 2
        print(json.dumps({
            "n_tilts": int(len(angles)), "range": [float(angles.min()), float(angles.max())],
            "mean_spacing": m["spacing"], "max_gap": m["max_gap"],
            "wedge_fraction": float(m["wedge"][ins].mean()),
            "poor_support_fraction": float(poor[ins].mean()),
            "poor_support_inside_wedge": float(m["wedge"][ins & poor].mean()) if poor[ins].any() else None,
            "crowther_q_box": crowther_q(a.size, m["max_gap"]),
        }, indent=2))
        return 0
    if not a.tomo or not a.out:
        p.error("--tomo and -o are required unless --report")
    vol, voxel = read_mrc(a.tomo)
    kw = dict(sigma=a.sigma, beta=a.beta, alpha=a.alpha, scheme=a.scheme, eps=a.eps)
    if a.method == "deconv":
        kw.update(thickness=a.thickness, apix=voxel, defocus=a.defocus * 1e4,
                  ctf={"flip": True, "none": False, "signed": "signed"}[a.ctf], dose_per_tilt=a.dose)
    if a.method == "fsc-wiener":
        if not (a.even and a.odd):
            p.error("fsc-wiener needs --even and --odd")
        kw["half1"], kw["half2"] = read_mrc(a.even)[0], read_mrc(a.odd)[0]
        out = filter_volume(vol, angles, a.axis, method=a.method, **kw)
    elif a.tile or (a.method == "deconv" and len(set(vol.shape)) != 1):
        out = filter_tiled(vol, angles, a.axis, a.method, tile=a.tile or 256, overlap=a.overlap, **kw)
    else:
        out = filter_volume(vol, angles, a.axis, method=a.method, **kw)
    write_mrc(a.out, out, voxel)
    print(f"wrote {a.out}  shape={out.shape}  method={a.method}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
