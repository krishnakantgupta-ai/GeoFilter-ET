"""Acquisition geometry -> Fourier-space support maps.

Conventions
-----------
* Volumes are numpy arrays indexed ``(z, y, x)``; z is the beam direction at 0 deg tilt.
* The tilt axis lies in the x-y plane. ``axis_deg`` is its angle measured counter-clockwise
  from +x (so ``axis_deg=90`` means the axis runs along y). The paper's Position056 value
  (IMOD rotation -95.89 deg, unoriented) corresponds to ``axis_deg=84.11``.
* Projection ``i`` at tilt ``theta_i`` integrates along the beam direction
  ``b_i = cos(theta_i) z + sin(theta_i) w`` with ``w = u x z``; by the Fourier slice theorem it
  samples the central plane with normal ``b_i``.
* All frequencies are in cycles/voxel; ``q = |k| / 0.5`` is normalised to Nyquist.

Every Fourier direction can be described by two angles in the plane spanned by (w, z):
``phi`` (the in-plane direction of k, comparable with the tilt angles) and ``delta`` (the
angular distance from phi to the nearest acquired tilt).  A direction with ``phi`` outside the
acquired tilt range lies in the *missing wedge*.  Inside the range ``delta <= max_gap/2``.
"""
from __future__ import annotations

import numpy as np

__all__ = [
    "read_tlt",
    "axis_vector",
    "fourier_grid",
    "support_maps",
    "support_classes",
    "crowther_q",
]


def read_tlt(path):
    """Read an IMOD-style .tlt / .rawtlt file (one angle in degrees per line)."""
    vals = []
    with open(path) as fh:
        for line in fh:
            line = line.strip()
            if line and not line.startswith("#"):
                vals.append(float(line.split()[0]))
    return np.asarray(vals, dtype=float)


def axis_vector(axis_deg: float):
    """Unit tilt-axis vector (ux, uy) in the x-y plane."""
    a = np.deg2rad(axis_deg)
    return float(np.cos(a)), float(np.sin(a))


def fourier_grid(shape, rfft: bool = True):
    """Broadcastable frequency arrays (kz, ky, kx) in cycles/voxel.

    With ``rfft=True`` the layout matches ``numpy.fft.rfftn`` (last axis halved), otherwise
    ``numpy.fft.fftn`` (unshifted).
    """
    nz, ny, nx = shape
    kz = np.fft.fftfreq(nz).astype(np.float32)[:, None, None]
    ky = np.fft.fftfreq(ny).astype(np.float32)[None, :, None]
    kx = (np.fft.rfftfreq(nx) if rfft else np.fft.fftfreq(nx)).astype(np.float32)[None, None, :]
    return kz, ky, kx


def _wrap180(a):
    """Wrap angles (deg) to [-90, 90)."""
    return (a + 90.0) % 180.0 - 90.0


def support_maps(shape, angles_deg, axis_deg: float = 90.0, rfft: bool = True):
    """Fourier support maps for a single-axis tilt series.

    Returns a dict of float32 / bool arrays on the requested FFT grid:

    ``K``      |k| (cycles/voxel)
    ``q``      |k|/0.5
    ``phi``    in-plane direction of k, comparable with tilt angles (deg)
    ``delta``  angular distance of phi to the nearest acquired tilt (deg)
    ``dmin``   distance of k to the nearest sampled central plane (cycles/voxel)
    ``theta``  arcsin(dmin/|k|): the 3-D angular distance used in the manuscript (deg)
    ``wedge``  True where phi is outside the acquired tilt range (missing wedge)
    """
    ang = np.sort(np.asarray(angles_deg, dtype=float))
    ux, uy = axis_vector(axis_deg)
    wx, wy = uy, -ux  # w = u x z
    kz, ky, kx = fourier_grid(shape, rfft=rfft)
    a = kx * wx + ky * wy
    b = np.broadcast_to(kz, np.broadcast_shapes(kz.shape, a.shape))
    a = np.broadcast_to(a, b.shape)
    r = np.sqrt(a * a + b * b)
    K = np.sqrt(r * r + _axis_component(kx, ky, ux, uy) ** 2)  # |k|^2 = (k.w)^2 + kz^2 + (k.u)^2
    phi = _wrap180(np.degrees(np.arctan2(-b, a))).astype(np.float32)
    delta = np.full(phi.shape, 180.0, np.float32)
    for t in ang:
        d = np.abs(_wrap180(phi - t))
        np.minimum(delta, d, out=delta)
    dmin = (r * np.abs(np.sin(np.deg2rad(delta)))).astype(np.float32)
    with np.errstate(invalid="ignore", divide="ignore"):
        theta = np.degrees(np.arcsin(np.clip(dmin / np.where(K > 0, K, 1.0), 0, 1))).astype(np.float32)
    lo, hi = ang.min(), ang.max()
    wedge = (phi < lo - 1e-6) | (phi > hi + 1e-6)
    if hi - lo >= 180.0 - 1e-6:
        wedge[:] = False
    return {
        "K": K.astype(np.float32),
        "q": (K / 0.5).astype(np.float32),
        "phi": phi,
        "delta": delta,
        "dmin": dmin,
        "theta": theta,
        "wedge": wedge,
        "n": int(shape[-1]),
        "spacing": float(np.mean(np.diff(ang))) if len(ang) > 1 else 180.0,
        "max_gap": float(np.max(np.diff(ang))) if len(ang) > 1 else 180.0,
    }


def _axis_component(kx, ky, ux, uy):
    return kx * ux + ky * uy


def support_classes(maps, scheme: str = "geometry"):
    """Integer class label per Fourier voxel, used to bin filters and FSCs.

    ``radial``   one class
    ``wedge``    0 = acquired tilt range, 1 = missing wedge
    ``angle``    0-2: acquired range split by delta/(max_gap/2) into thirds (on-plane .. mid-gap)
                 3: wedge margin (theta <= spacing/2), 4: wedge theta in (spacing/2, 10 deg],
                 5: deep wedge (theta > 10 deg)
    ``geometry`` (default) acquired range split by the *Fourier distance* to the nearest sampled
                 plane, dmin, in Fourier voxels (units of 1/N): 0: <0.5, 1: 0.5-1, 2: 1-2, 3: 2-4,
                 4: >=4; then 5-7 as the three wedge classes of ``angle``. Inter-plane gaps lose
                 signal once dmin exceeds ~1/thickness (Crowther), so dmin, not the angle, is the
                 physically relevant variable inside the tilt range.
    """
    shape = maps["wedge"].shape
    if scheme == "radial":
        return np.zeros(shape, np.int8)
    if scheme == "wedge":
        return maps["wedge"].astype(np.int8)
    th = maps["theta"]
    w = maps["wedge"]
    if scheme == "angle":
        half = maps["max_gap"] / 2.0
        lab = np.minimum((maps["delta"] / half * 3).astype(np.int8), 2)
        off = 3
    elif scheme == "geometry":
        d = maps["dmin"] * maps["n"]
        lab = np.digitize(d, [0.5, 1.0, 2.0, 4.0]).astype(np.int8)
        off = 5
    else:
        raise ValueError(scheme)
    lab = np.where(w & (th <= maps["spacing"] / 2), off, lab)
    lab = np.where(w & (th > maps["spacing"] / 2) & (th <= 10.0), off + 1, lab)
    lab = np.where(w & (th > 10.0), off + 2, lab)
    return lab.astype(np.int8)


N_CLASSES = {"radial": 1, "wedge": 2, "angle": 6, "geometry": 8}


def crowther_q(n_voxels: int, spacing_deg: float, thickness_voxels: float | None = None):
    """Nyquist-normalised frequency above which adjacent sampled planes are > 1 Fourier voxel apart.

    For an object of thickness D (voxels), planes separated by dtheta are resolved up to
    |k| ~ 1/(D * dtheta) (Crowther criterion). Default D = box size.
    """
    D = n_voxels if thickness_voxels is None else thickness_voxels
    k = 1.0 / (D * np.deg2rad(spacing_deg))
    return float(k / 0.5)
