#!/usr/bin/env python
"""Make a template-matching template and mask from an EMDB map, on the CPU (login node is fine).

Same steps as pytom_create_template.py / pytom_create_mask.py, without needing a GPU:
  1. resample to the tomogram voxel size by Fourier cropping (exact low-pass to the new Nyquist),
  2. centre the density (centre of mass of the positive density),
  3. invert contrast if the tomograms have dark particles (check_contrast.py),
  4. crop to --box, and write a soft spherical mask of the same box.

  python GeoFilter-ET-v2/cdac/make_template.py templates/emd_14418.map \
      --out-voxel 13.48 --box 40 --diameter 300 --invert \
      --template templates/ribosome_template.mrc --mask templates/ribosome_mask.mrc
"""
import argparse

import mrcfile
import numpy as np
from scipy import ndimage


def fourier_resample(v, n_out):
    n = v.shape[0]
    F = np.fft.fftshift(np.fft.fftn(v))
    c, h = n // 2, n_out // 2
    Fc = F[c - h:c - h + n_out, c - h:c - h + n_out, c - h:c - h + n_out]
    return np.fft.ifftn(np.fft.ifftshift(Fc)).real * (n_out / n) ** 3


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("map")
    ap.add_argument("--out-voxel", type=float, required=True, help="tomogram voxel size (A)")
    ap.add_argument("--box", type=int, default=40)
    ap.add_argument("--diameter", type=float, required=True, help="particle diameter (A), sets the mask radius")
    ap.add_argument("--invert", action="store_true", help="multiply by -1 (dark particles in the tomogram)")
    ap.add_argument("--mask-margin", type=float, default=1.1, help="mask radius = margin x diameter/2")
    ap.add_argument("--soft", type=float, default=1.5, help="mask edge width (voxels)")
    ap.add_argument("--template", required=True)
    ap.add_argument("--mask", required=True)
    a = ap.parse_args()

    with mrcfile.open(a.map, permissive=True) as m:
        v = np.asarray(m.data, np.float64)
        vin = float(m.voxel_size.x)
    if len(set(v.shape)) != 1:
        raise SystemExit("map must be cubic")
    n = v.shape[0]
    # centre: shift centre of mass of the positive density to the box centre (at input sampling)
    pos = np.clip(v - np.median(v), 0, None)
    com = np.array(ndimage.center_of_mass(pos))
    v = ndimage.shift(v, (n // 2) - com, order=1, mode="constant", cval=float(np.median(v)))
    # resample
    n_out = int(round(n * vin / a.out_voxel))
    n_out += n_out % 2
    t = fourier_resample(v, n_out)
    vox_out = vin * n / n_out
    # crop / pad to box
    b = a.box
    if n_out >= b:
        s = n_out // 2 - b // 2
        t = t[s:s + b, s:s + b, s:s + b]
    else:
        p = (b - n_out) // 2
        t = np.pad(t, [(p, b - n_out - p)] * 3, mode="constant", constant_values=float(np.median(t)))
    t = t - np.median(t)
    if a.invert:
        t = -t
    # soft spherical mask
    r = a.mask_margin * a.diameter / 2 / vox_out
    zz, yy, xx = np.indices((b, b, b)) - b // 2
    d = np.sqrt(xx**2 + yy**2 + zz**2)
    mask = np.clip((r + a.soft - d) / a.soft, 0, 1)
    mask = 0.5 - 0.5 * np.cos(np.pi * mask)
    for path, arr in ((a.template, t), (a.mask, mask)):
        with mrcfile.new(path, overwrite=True) as m:
            m.set_data(arr.astype(np.float32))
            m.voxel_size = a.out_voxel   # header = tomogram voxel size (resampled grid differs by <0.01%)
    inside = mask > 0.5
    print(f"input {n}^3 @ {vin:.4f} A -> {n_out}^3 @ {vox_out:.4f} A, box {b} ({b*vox_out:.0f} A)")
    print(f"mask radius {r:.1f} voxels ({r*vox_out:.0f} A); centre-of-mass shift {np.round((n//2)-com,1)} input voxels")
    print(f"template mean inside mask {t[inside].mean():+.3g} (negative = dark particle, inverted={a.invert})")
    print("wrote", a.template, "and", a.mask)


if __name__ == "__main__":
    main()
