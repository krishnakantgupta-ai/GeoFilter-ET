"""Fourier transfer functions and filtering.

All transfers are real, non-negative arrays on the ``rfftn`` grid of the volume.
"""
from __future__ import annotations

import numpy as np
from scipy import fft as sfft
from scipy.ndimage import gaussian_filter

from .geometry import support_maps, support_classes

__all__ = [
    "gaussian",
    "butterworth",
    "reliability",
    "hgeom",
    "support_switch",
    "geomod",
    "shell_index",
    "bin_labels",
    "binned_sums",
    "fsc_wiener_weights",
    "oracle_weights",
    "apply_binned",
    "apply_transfer",
    "filter_volume",
]

WORKERS = -1


def rfft3(v):
    return sfft.rfftn(np.asarray(v, np.float32), workers=WORKERS)


def irfft3(V, shape):
    return sfft.irfftn(V, s=shape, workers=WORKERS).astype(np.float32)


# ---------------------------------------------------------------- analytic transfers
def gaussian(K, sigma):
    """Real-space Gaussian of SD ``sigma`` voxels."""
    return np.exp(-2.0 * np.pi**2 * sigma**2 * K**2).astype(np.float32)


def butterworth(q, qc, order=4):
    return (1.0 / (1.0 + (q / qc) ** (2 * order))).astype(np.float32)


def reliability(shape, angles_deg, axis_deg=90.0, sigma_f=None, smooth=2.0):
    """Original GeoFilter-ET reliability R(k) = smoothed exp(-0.5 (dmin/sigma_F)^2), rfft layout."""
    n = shape[-1]
    sigma_f = 1.0 / n if sigma_f is None else sigma_f
    full = support_maps(shape, angles_deg, axis_deg, rfft=False)
    R0 = np.exp(-0.5 * (full["dmin"] / sigma_f) ** 2)
    if smooth:
        R0 = np.fft.ifftshift(gaussian_filter(np.fft.fftshift(R0), smooth))
    return R0[..., : n // 2 + 1].astype(np.float32)


def hgeom(R, q, alpha=1.0):
    """Original geometry transfer exp(-alpha (1-R) q^2)."""
    return np.exp(-alpha * (1.0 - R) * q**2).astype(np.float32)


def support_switch(HG, Hg, theta, spacing):
    """Manuscript 'v4': Gaussian where theta <= spacing/2, Hgeom elsewhere."""
    return np.where(theta > spacing / 2.0, Hg, HG).astype(np.float32)


def geomod(K, q, theta, spacing, sigma, beta, width=0.25):
    """Smooth geometry-modulated Gaussian.

    H = H_G(sigma) * exp(-beta * s * q^2),  s = logistic((theta/(spacing/2) - 1)/width).
    ``beta=0`` reduces to a Gaussian; large beta suppresses the poorly supported (wedge) region.
    """
    s = 1.0 / (1.0 + np.exp(-(theta / (spacing / 2.0) - 1.0) / width))
    return (gaussian(K, sigma) * np.exp(-beta * s * q**2)).astype(np.float32)


# ---------------------------------------------------------------- binned (Wiener-type) filters
def shell_index(q, nshell=48, qmax=np.sqrt(3.0)):
    """Radial shell per voxel; shells are uniform in q up to 1, then one bin for corners."""
    s = np.floor(q * nshell).astype(np.int32)
    s = np.minimum(s, nshell)  # all q >= 1 in shell nshell
    return s


def bin_labels(maps, scheme="geometry", nshell=48):
    """Combined (shell, class) label per voxel and number of bins."""
    sh = shell_index(maps["q"], nshell)
    cl = support_classes(maps, scheme).astype(np.int32)
    from .geometry import N_CLASSES
    ncl = N_CLASSES[scheme]
    return sh * ncl + cl, (nshell + 1) * ncl


def _rfft_weight(rshape):
    """Multiplicity of each rfft column in the full spectrum (Parseval weights).

    ``rshape`` is the shape of the rfft array; an even real length is assumed.
    """
    m = rshape[-1]
    w = np.full(m, 2.0, np.float32)
    w[0] = 1.0
    w[-1] = 1.0
    return w[None, None, :]


def binned_sums(labels, nbins, *arrays, weight=None):
    """Sum each array over each label bin (weighted by rfft multiplicity)."""
    lab = labels.ravel()
    out = []
    for a in arrays:
        aa = a if weight is None else a * weight
        out.append(np.bincount(lab, weights=np.broadcast_to(aa, labels.shape).ravel().astype(np.float64), minlength=nbins))
    return out


def fsc_wiener_weights(V1, V2, labels, nbins, gmax=1.0):
    """Per-bin Wiener weights for the half-set average, from the half-set FSC.

    SNR_full = 2 FSC / (1 - FSC);  W = SNR/(1+SNR) = 2 FSC/(1+FSC).
    Returns (W per bin, FSC per bin, voxel count per bin).
    """
    w = _rfft_weight(labels.shape)
    c12 = (V1 * np.conj(V2)).real
    p1 = (V1 * np.conj(V1)).real
    p2 = (V2 * np.conj(V2)).real
    s12, s1, s2, n = binned_sums(labels, nbins, c12, p1, p2, np.ones(labels.shape, np.float32), weight=w)
    with np.errstate(invalid="ignore", divide="ignore"):
        fsc = np.where((s1 > 0) & (s2 > 0), s12 / np.sqrt(s1 * s2), 0.0)
    fsc = np.clip(fsc, 0.0, 0.999)
    W = 2 * fsc / (1 + fsc)
    return np.minimum(W, gmax), fsc, n


def oracle_weights(V, G, labels, nbins):
    """Least-squares optimal per-bin real weight given the ground truth spectrum G."""
    w = _rfft_weight(labels.shape)
    num, den = binned_sums(labels, nbins, (V * np.conj(G)).real, (V * np.conj(V)).real, weight=w)
    with np.errstate(invalid="ignore", divide="ignore"):
        W = np.where(den > 0, num / den, 0.0)
    return np.clip(W, 0.0, None)


def apply_binned(W, labels):
    return W[labels].astype(np.float32)


def apply_transfer(vol, H):
    return irfft3(rfft3(vol) * H, vol.shape)


# ---------------------------------------------------------------- user-level entry point
def filter_volume(vol, angles_deg, axis_deg=90.0, method="geomod", half1=None, half2=None,
                  sigma=1.0, beta=4.0, alpha=1.0, nshell=48, scheme="geometry", eps=0.03, **deconv_kw):
    """Filter a tomogram using its acquisition geometry.

    method:
      ``deconv``     geometry-calibrated Wiener deconvolution (sigma, eps; see geofilter_et.deconv)
      ``geomod``     smooth geometry-modulated Gaussian (sigma, beta)
      ``hgeom``      original GeoFilter-ET transfer (alpha)
      ``gaussian``   isotropic Gaussian control (sigma)
      ``fsc-wiener`` data-driven Wiener weights from two half tomograms (half1, half2), binned by
                     radial shell x acquisition support class (``scheme``)
    Returns the filtered float32 volume.
    """
    vol = np.asarray(vol, np.float32)
    if method == "fsc-wiener":
        if half1 is None or half2 is None:
            raise ValueError("fsc-wiener needs half1 and half2")
        maps = support_maps(vol.shape, angles_deg, axis_deg)
        lab, nb = bin_labels(maps, scheme, nshell)
        W, _, _ = fsc_wiener_weights(rfft3(half1), rfft3(half2), lab, nb)
        return apply_transfer(vol, apply_binned(W, lab))
    H = transfer_for(vol.shape, angles_deg, axis_deg, method, sigma=sigma, beta=beta, alpha=alpha,
                     nshell=nshell, scheme=scheme, eps=eps, **deconv_kw)
    return apply_transfer(vol, H)


def transfer_for(shape, angles_deg, axis_deg=90.0, method="deconv", sigma=1.0, beta=4.0, alpha=1.0,
                 nshell=48, scheme="geometry", eps=0.03, **deconv_kw):
    """Transfer function H (rfft layout) of a parameterised method for a volume of ``shape``."""
    maps = support_maps(shape, angles_deg, axis_deg)
    if method == "gaussian":
        return gaussian(maps["K"], sigma)
    if method == "geomod":
        return geomod(maps["K"], maps["q"], maps["theta"], maps["spacing"], sigma, beta)
    if method == "hgeom":
        return hgeom(reliability(shape, angles_deg, axis_deg), maps["q"], alpha)
    if method == "deconv":
        from .deconv import deconvolution_transfer
        return deconvolution_transfer(shape, angles_deg, axis_deg, sigma=sigma, eps=eps, scheme=scheme,
                                      nshell=nshell, **deconv_kw)
    raise ValueError(method)


def filter_tiled(vol, angles_deg, axis_deg=90.0, method="deconv", tile=256, overlap=32, **kw):
    """Filter a tomogram of any shape in overlapping cubic tiles with one transfer per tile size.

    Tiles are blended with linear ramps over the overlap. Edges are reflect-padded.
    """
    vol = np.asarray(vol, np.float32)
    H = transfer_for((tile,) * 3, angles_deg, axis_deg, method, **kw)
    step = tile - overlap
    shp = vol.shape
    pads = [(0, max(tile, int(np.ceil((s - overlap) / step)) * step + overlap) - s) for s in shp]
    v = np.pad(vol, pads, mode="reflect")
    ramp = np.ones(tile, np.float32)
    if overlap:
        r = (np.arange(overlap) + 0.5) / overlap
        ramp[:overlap] = r; ramp[-overlap:] = r[::-1]
    w3 = ramp[:, None, None] * ramp[None, :, None] * ramp[None, None, :]
    out = np.zeros(v.shape, np.float32); wsum = np.zeros(v.shape, np.float32)
    for z in range(0, v.shape[0] - overlap, step):
        for y in range(0, v.shape[1] - overlap, step):
            for x in range(0, v.shape[2] - overlap, step):
                sl = (slice(z, z + tile), slice(y, y + tile), slice(x, x + tile))
                out[sl] += apply_transfer(v[sl], H) * w3
                wsum[sl] += w3
    out /= np.maximum(wsum, 1e-6)
    return out[: shp[0], : shp[1], : shp[2]]
