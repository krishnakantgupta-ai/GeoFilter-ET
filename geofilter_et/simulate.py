"""Crowded cellular phantoms, analytic projections and weighted back-projection.

The phantom is a sum of 3-D Gaussian blobs (membranes, vesicles, microtubules, actin-like
filaments and macromolecular complexes). Its projections are computed *analytically* (a 3-D
Gaussian integrates to a 2-D Gaussian), so the forward model shares no interpolation with the
reconstruction and the study avoids the 'inverse crime' of rotating and back-rotating the same grid.

Image formation (optional): phase-flipped CTF (|CTF| envelope) and dose-dependent exposure
filtering (Grant & Grigorieff 2015 critical exposure) with a dose-symmetric tilt order, followed by
additive white Gaussian noise. Two independent noise realisations at half dose each model the
even/odd frame split used for half-set FSC.

Coordinates: voxel index i <-> coordinate i - N//2; volumes indexed (z, y, x); tilt axis = y.
"""
from __future__ import annotations

import numpy as np
from scipy import fft as sfft

__all__ = ["make_phantom", "rasterize", "project", "add_noise_halves", "wbp", "dose_symmetric_order", "Phantom"]


class Phantom(dict):
    """dict with keys x, y, z, sigma, amp, comp (component id) and names."""


COMPONENTS = ["vesicle", "membrane_sheet", "microtubule", "actin", "complex"]


def _fib_sphere(n):
    i = np.arange(n) + 0.5
    phi = np.arccos(1 - 2 * i / n)
    th = np.pi * (1 + 5**0.5) * i
    return np.stack([np.cos(th) * np.sin(phi), np.sin(th) * np.sin(phi), np.cos(phi)], 1)


def _unit(v):
    return v / np.linalg.norm(v)


def make_phantom(seed: int, N: int = 192, thickness: float | None = None) -> Phantom:
    """``thickness``: lamella thickness in voxels (default 0.4 N)."""
    rng = np.random.default_rng(seed)
    Zh = 0.20 * N if thickness is None else min(thickness / 2.0, 0.45 * N)
    R = 0.38 * N  # lamella half-thickness and lateral half-extent
    X, S, A, C = [], [], [], []

    def add(pts, sig, amp, comp):
        pts = np.atleast_2d(pts)
        X.append(pts); S.append(np.broadcast_to(sig, len(pts)).astype(float))
        A.append(np.broadcast_to(amp, len(pts)).astype(float)); C.append(np.full(len(pts), comp))

    # vesicles (spherical membranes, all orientations)
    for _ in range(rng.integers(2, 4)):
        r = rng.uniform(0.08 * N, 0.14 * N)
        c = np.array([rng.uniform(-R + r, R - r), rng.uniform(-R + r, R - r), rng.uniform(-(Zh - r), Zh - r)])
        n = int(4 * np.pi * r * r / 1.5**2)
        add(c + r * _fib_sphere(n), 1.2, 0.8, 0)
    # one gently curved membrane sheet crossing the lamella
    th = rng.uniform(0, np.pi)
    nrm = np.array([np.cos(th), np.sin(th), 0.0]); tan = np.array([-np.sin(th), np.cos(th), 0.0])
    u = np.arange(-R, R, 1.5); z = np.arange(-Zh, Zh, 1.5)
    U, Z = np.meshgrid(u, z, indexing="ij")
    off = rng.uniform(-0.2, 0.2) * N
    kappa = rng.uniform(-1, 1) / (3 * N)
    P = (off + kappa * U[..., None] ** 2) * nrm + U[..., None] * tan + Z[..., None] * np.array([0, 0, 1.0])
    add(P.reshape(-1, 3), 1.2, 0.8, 1)
    # microtubules: hollow tubes of 13 protofilaments, roughly parallel to the lamella
    for _ in range(2):
        d = _unit(np.array([*rng.normal(size=2), rng.normal() * 0.15]))
        e1 = _unit(np.cross(d, [0, 0, 1.0])); e2 = np.cross(d, e1)
        c = np.array([rng.uniform(-R / 2, R / 2), rng.uniform(-R / 2, R / 2), rng.uniform(-Zh / 3, Zh / 3)])
        L = 0.6 * N
        s = np.arange(-L / 2, L / 2, 1.6)
        ang = 2 * np.pi * np.arange(13) / 13
        pts = c + s[:, None, None] * d + 10.0 * (np.cos(ang)[None, :, None] * e1 + np.sin(ang)[None, :, None] * e2)
        add(pts.reshape(-1, 3), 1.2, 0.7, 2)
    # actin-like filaments in random 3-D directions
    for _ in range(8):
        d = _unit(rng.normal(size=3))
        c = np.array([rng.uniform(-R, R), rng.uniform(-R, R), rng.uniform(-Zh, Zh)])
        s = np.arange(-rng.uniform(0.15, 0.3) * N, rng.uniform(0.15, 0.3) * N, 1.4)
        add(c + s[:, None] * d, 1.1, 0.6, 3)
    # macromolecular complexes of different sizes and shapes
    for _ in range(350):
        rad = rng.uniform(2, 7)
        c = np.array([rng.uniform(-R, R), rng.uniform(-R, R), rng.uniform(-Zh, Zh)])
        nb = 3 + int(rad)
        v = rng.normal(size=(nb, 3)); v *= (rad * rng.uniform(0, 1, nb) ** (1 / 3) / np.linalg.norm(v, axis=1))[:, None]
        add(c + v, rng.uniform(1.2, 2.0, nb), 0.6, 4)

    P = np.concatenate(X)
    keep = (np.abs(P[:, 0]) <= R + 2) & (np.abs(P[:, 1]) <= R + 2) & (np.abs(P[:, 2]) <= Zh + 2)
    sig, amp, comp = (np.concatenate(a)[keep] for a in (S, A, C))
    P = P[keep]
    return Phantom(x=P[:, 0], y=P[:, 1], z=P[:, 2], sigma=sig, amp=amp, comp=comp, N=N, names=COMPONENTS)


def _splat(ndim_coords, sig, weight, N, out_shape):
    """Point-sampled Gaussian splatting (truncated at 3 sigma) via bincount."""
    total = np.zeros(int(np.prod(out_shape)), np.float64)
    c = N // 2
    for p in np.unique(np.ceil(3 * sig).astype(int)):
        sel = np.ceil(3 * sig).astype(int) == p
        if not sel.any():
            continue
        off = np.arange(-p, p + 1)
        grids = np.meshgrid(*([off] * len(ndim_coords)), indexing="ij")
        grids = [g.ravel()[None, :] for g in grids]
        base = [np.round(co[sel]).astype(int)[:, None] for co in ndim_coords]
        frac = [co[sel][:, None] - b for co, b in zip(ndim_coords, base)]
        d2 = sum((g - f) ** 2 for g, f in zip(grids, frac))
        w = weight[sel][:, None] * np.exp(-0.5 * d2 / sig[sel][:, None] ** 2)
        idx = [b + g + c for b, g in zip(base, grids)]
        ok = np.ones(w.shape, bool)
        for ii, n in zip(idx, out_shape):
            ok &= (ii >= 0) & (ii < n)
        flat = np.ravel_multi_index([ii[ok] for ii in idx], out_shape)
        total += np.bincount(flat, weights=w[ok], minlength=total.size)
    return total.reshape(out_shape).astype(np.float32)


def rasterize(ph: Phantom, components=None):
    """Ground-truth density on the (z, y, x) voxel grid (point-sampled Gaussians)."""
    N = ph["N"]
    sel = np.ones(len(ph["x"]), bool) if components is None else np.isin(ph["comp"], components)
    return _splat([ph["z"][sel], ph["y"][sel], ph["x"][sel]], ph["sigma"][sel], ph["amp"][sel], N, (N, N, N))


def dose_symmetric_order(angles):
    """Acquisition order index (0 = first) for a dose-symmetric scheme starting at the lowest |tilt|."""
    angles = np.asarray(angles)
    start = int(np.argmin(np.abs(angles)))
    order = np.empty(len(angles), int)
    seq = [start]; lo = hi = start; k = 0
    while len(seq) < len(angles):
        # groups of 2 alternating sides (Hagen scheme), falling back when a side runs out
        side = (k // 2) % 2
        if (side == 0 and hi + 1 < len(angles)) or lo == 0:
            hi += 1; seq.append(hi)
        else:
            lo -= 1; seq.append(lo)
        k += 1
    order[np.array(seq)] = np.arange(len(angles))
    return order


def _ctf(f, apix, defocus=40000.0, kv=300.0, cs_mm=2.7, ampc=0.07):
    lam = 12.2639 / np.sqrt(kv * 1e3 + 0.97845e-6 * (kv * 1e3) ** 2)
    s = f / apix
    chi = np.pi * lam * defocus * s**2 - 0.5 * np.pi * cs_mm * 1e7 * lam**3 * s**4
    return -(np.sqrt(1 - ampc**2) * np.sin(chi) + ampc * np.cos(chi))


def project(ph: Phantom, angles, ctf=True, dose_per_tilt=3.0, apix=10.0, defocus=40000.0):
    """Analytic projections (n_tilt, Ny, Ns) with optional CTF and exposure filter.

    ``ctf``: True = phase-flipped (|CTF|), "signed" = uncorrected CTF, False = none (e.g. phase plate).
    """
    N = ph["N"]
    angles = np.asarray(angles, float)
    w2 = ph["amp"] * ph["sigma"] * np.sqrt(2 * np.pi)  # line integral of a 3-D Gaussian
    out = np.empty((len(angles), N, N), np.float32)
    for i, t in enumerate(np.deg2rad(angles)):
        s = ph["x"] * np.cos(t) - ph["z"] * np.sin(t)
        out[i] = _splat([ph["y"], s], ph["sigma"], w2, N, (N, N))
    if ctf or dose_per_tilt:
        fy = np.fft.fftfreq(N)[:, None]; fx = np.fft.rfftfreq(N)[None, :]
        f = np.sqrt(fx**2 + fy**2)
        if ctf == "signed":
            env = _ctf(f, apix, defocus)
        elif ctf:
            env = np.abs(_ctf(f, apix, defocus))
        else:
            env = np.ones_like(f)
        order = dose_symmetric_order(angles)
        fA = np.maximum(f / apix, 1e-6)
        Ne = 0.245 * fA ** (-1.665) + 2.81
        for i in range(len(angles)):
            Ei = np.exp(-(order[i] + 0.5) * dose_per_tilt / (2 * Ne)) if dose_per_tilt else 1.0
            out[i] = sfft.irfft2(sfft.rfft2(out[i]) * env * Ei, s=(N, N))
    return out


def add_noise_halves(proj, snr, rng, ref_tilts=41):
    """Two half-dose noisy tilt series.

    ``snr`` is the per-projection power SNR (signal variance / noise variance) for a full-dose
    projection in a ``ref_tilts``-tilt series; at fixed total dose the per-projection noise variance
    scales with the number of tilts. Each half has twice the full-dose noise variance.
    """
    n = proj.shape[0]
    var_s = float(np.mean(np.var(proj, axis=(1, 2))))
    var_n = var_s / snr * (n / ref_tilts)
    sd_half = np.sqrt(2 * var_n)
    h1 = proj + rng.normal(0, sd_half, proj.shape).astype(np.float32)
    h2 = proj + rng.normal(0, sd_half, proj.shape).astype(np.float32)
    return h1, h2


def wbp(proj, angles, N=None):
    """Weighted (ramp-filtered) back-projection with linear interpolation; returns (z, y, x)."""
    n, Ny, Ns = proj.shape
    N = Ns if N is None else N
    pad = 2 * Ns
    ramp = np.abs(np.fft.rfftfreq(pad)).astype(np.float32)
    ramp[0] = 1.0 / (4 * pad)
    pf = sfft.irfft(sfft.rfft(proj, n=pad, axis=-1) * ramp, n=pad, axis=-1)[..., :Ns]
    pf = np.concatenate([np.zeros((n, Ny, 1), np.float32), pf.astype(np.float32), np.zeros((n, Ny, 2), np.float32)], -1)
    c = N // 2; cs = Ns // 2
    zz, xx = np.meshgrid(np.arange(N) - c, np.arange(N) - c, indexing="ij")
    acc = np.zeros((Ny, N, N), np.float32)
    for i, t in enumerate(np.deg2rad(angles)):
        s = xx * np.cos(t) - zz * np.sin(t) + cs + 1  # +1 for the left zero pad
        s = np.clip(s, 0, Ns + 1.999)
        i0 = np.floor(s).astype(np.intp); f = (s - i0).astype(np.float32)
        p = pf[i]
        acc += p[:, i0] * (1 - f) + p[:, i0 + 1] * f
    return (np.transpose(acc, (1, 0, 2)) * (np.pi / n)).copy()
