"""How far does half-set FSC overstate fidelity in each Fourier support class?

For each test phantom and tilt scheme (SNR 1) the half-set FSC, converted to the averaged map's
C_ref = sqrt(2F/(1+F)), is compared with the averaged map's FSC against the ground truth, per
support class, averaged over a frequency band.

Usage: python scripts/fsc_blindspot.py OUT.csv
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from geofilter_et import filters as F, geometry as Gm, metrics as M, simulate as S  # noqa: E402
from benchmark import SCHEMES, TEST_SEEDS  # noqa: E402

CLASSES = ["on plane <0.5 vox", "0.5-1 vox", "1-2 vox", "2-4 vox", ">=4 vox", "wedge margin", "wedge <=10 deg", "deep wedge"]
BANDS = [(0.1, 0.3), (0.3, 0.6)]


def main(out, n=192, snr=1.0, nshell=24):
    rows = []
    q = (np.arange(nshell) + 0.5) / nshell
    for sk, ang in SCHEMES.items():
        m = Gm.support_maps((n,) * 3, ang, 90.0)
        lab, nb = F.bin_labels(m, "geometry", nshell)
        for seed in TEST_SEEDS:
            ph = S.make_phantom(seed, n)
            G = F.rfft3(S.rasterize(ph))
            P = S.project(ph, ang)
            h1, h2 = S.add_noise_halves(P, snr, np.random.default_rng([seed, 7, list(SCHEMES).index(sk)]))
            V1, V2 = F.rfft3(S.wbp(h1, ang)), F.rfft3(S.wbp(h2, ang))
            fh = M.fsc_curve(V1, V2, lab, nb).reshape(nshell + 1, -1)[:nshell]
            r = 2 * fh / (1 + fh)
            est = np.sign(r) * np.sqrt(np.abs(r))  # C_ref (Rosenthal & Henderson 2003)
            tru = M.fsc_curve((V1 + V2) / 2, G, lab, nb).reshape(nshell + 1, -1)[:nshell]
            for lo, hi in BANDS:
                sel = (q >= lo) & (q < hi)
                for c, name in enumerate(CLASSES):
                    e, t = est[sel, c], tru[sel, c]
                    ok = np.isfinite(e) & np.isfinite(t)
                    if ok.sum() == 0:
                        continue
                    rows.append(dict(scheme=sk, seed=seed, band=f"{lo}-{hi}", cls=name,
                                     fsc_halfset=float(e[ok].mean()), fsc_true=float(t[ok].mean()),
                                     overstatement=float((e[ok] - t[ok]).mean())))
            print(sk[:2], seed, flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(out, index=False)
    return df


if __name__ == "__main__":
    main(sys.argv[1])
