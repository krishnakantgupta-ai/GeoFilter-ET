#!/usr/bin/env python
"""Are ribosomes dark or bright in this tomogram?  Compares the mean density in a small ball at
each ground-truth position with the tomogram mean, in units of the tomogram's standard deviation.

  python GeoFilter-ET-v2/cdac/check_contrast.py data/10000-TS_027/10000-TS_027_crop.mrc \
         data/10000-TS_027/10000-TS_027_ribosome_gt_crop.csv

Negative z-score -> ribosomes darker than background -> make the template with --invert.
"""
import sys

import mrcfile
import numpy as np

tomo, csv = sys.argv[1], sys.argv[2]
r = int(sys.argv[3]) if len(sys.argv) > 3 else 4          # ball radius in voxels
with mrcfile.mmap(tomo, permissive=True) as m:
    v = np.asarray(m.data, np.float32)                       # z, y, x
pts = np.loadtxt(csv, delimiter=",", skiprows=1, ndmin=2)    # x, y, z
mu, sd = float(v.mean()), float(v.std())
zz, yy, xx = np.mgrid[-r:r + 1, -r:r + 1, -r:r + 1]
ball = (xx**2 + yy**2 + zz**2) <= r * r
vals = []
for x, y, z in np.round(pts).astype(int):
    if r <= z < v.shape[0] - r and r <= y < v.shape[1] - r and r <= x < v.shape[2] - r:
        vals.append(v[z - r:z + r + 1, y - r:y + r + 1, x - r:x + r + 1][ball].mean())
vals = np.array(vals)
zscore = (vals.mean() - mu) / sd
print(f"{len(vals)} ribosomes: mean density at ribosomes {vals.mean():.4g} vs tomogram {mu:.4g} "
      f"(sd {sd:.4g}) -> z = {zscore:+.2f}")
print("ribosomes are DARK -> use --invert for the template" if zscore < 0
      else "ribosomes are BRIGHT -> do NOT use --invert")
