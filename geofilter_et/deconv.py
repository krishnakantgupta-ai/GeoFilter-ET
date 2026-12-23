"""Geometry-calibrated Wiener deconvolution of WBP tomograms.

The WBP transfer of an acquisition depends on where each Fourier voxel lies relative to the
sampled central planes. It is measured once per acquisition on a *calibration* phantom simulated
with the same tilt angles (noise-free), averaged within bins of (radial shell x support class),
and then used for a Wiener-type filter

    H(k) = G_sigma(k) * T_b / (T_b^2 + eps)          (b = bin of k)

which raises partially transferred bins and suppresses bins with no transfer (missing wedge,
inter-tilt gaps where WBP produces anti-correlated ringing). No ground truth of the target is used.

Because support classes are defined relative to the tilt axis, the per-bin transfer computed with
the axis along y applies unchanged to a tomogram with any in-plane axis angle.

Caveat: the transfer is specimen-dependent at low frequency (it reflects the specimen's extent);
match the calibration phantom's size, pixel size and CTF/dose settings to the data where possible.
"""
from __future__ import annotations

import numpy as np

from . import filters as F
from . import geometry as Gm
from . import simulate as S

__all__ = ["calibrate_transfer", "deconvolution_transfer", "deconvolve"]


def calibrate_transfer(n, angles_deg, scheme="geometry", nshell=48, seed=101, thickness=None, **project_kw):
    """Per-bin WBP transfer T for an n^3 box and the given tilt angles.

    Returns a 1-D array over the bins of ``filters.bin_labels(maps, scheme, nshell)``.
    ``thickness``: specimen (lamella) thickness in voxels; match it to the data.
    ``project_kw`` go to ``simulate.project`` (ctf, dose_per_tilt, apix, defocus).
    """
    ph = S.make_phantom(seed, n, thickness)
    G = F.rfft3(S.rasterize(ph))
    R = F.rfft3(S.wbp(S.project(ph, angles_deg, **project_kw), angles_deg))
    maps = Gm.support_maps((n,) * 3, angles_deg, 90.0)
    lab, nb = F.bin_labels(maps, scheme, nshell)
    w = F._rfft_weight(G.shape)
    num, den = F.binned_sums(lab, nb, (R * np.conj(G)).real, (G * np.conj(G)).real, weight=w)
    with np.errstate(invalid="ignore", divide="ignore"):
        T = np.where(den > 0, num / den, 0.0)
    ncl = nb // (nshell + 1)
    T = T / np.max(np.abs(T[: 5 * ncl]))
    # never invert contrast: make the low-frequency transfer positive (matters for ctf="signed")
    low = T[: 5 * ncl]
    if np.sum(low) < 0:
        T = -T
    return T


def deconvolution_transfer(shape, angles_deg, axis_deg=90.0, sigma=1.2, eps=0.03, scheme="geometry",
                           nshell=48, T=None, thickness=None, **project_kw):
    if len(set(shape)) != 1:
        raise ValueError("calibrated deconvolution needs a cubic volume; crop or pad first")
    if T is None:
        T = calibrate_transfer(shape[0], angles_deg, scheme, nshell, thickness=thickness, **project_kw)
    maps = Gm.support_maps(shape, angles_deg, axis_deg)
    lab, _ = F.bin_labels(maps, scheme, nshell)
    W = (T / (T * T + eps))[lab].astype(np.float32)
    return F.gaussian(maps["K"], sigma) * W


def deconvolve(vol, angles_deg, axis_deg=90.0, sigma=1.2, eps=0.03, scheme="geometry", **kw):
    """Apply geometry-calibrated Wiener deconvolution to a cubic tomogram."""
    vol = np.asarray(vol, np.float32)
    H = deconvolution_transfer(vol.shape, angles_deg, axis_deg, sigma, eps, scheme, **kw)
    return F.apply_transfer(vol, H)
