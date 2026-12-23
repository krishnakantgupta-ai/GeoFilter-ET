"""MRC input/output (thin wrapper around mrcfile)."""
from __future__ import annotations

import numpy as np


def read_mrc(path):
    import mrcfile

    with mrcfile.open(path, permissive=True) as m:
        data = np.asarray(m.data, dtype=np.float32).copy()
        voxel = float(m.voxel_size.x) if m.voxel_size.x else 1.0
    return data, voxel


def write_mrc(path, data, voxel_size=1.0):
    import mrcfile

    with mrcfile.new(path, overwrite=True) as m:
        m.set_data(np.asarray(data, dtype=np.float32))
        m.voxel_size = voxel_size
