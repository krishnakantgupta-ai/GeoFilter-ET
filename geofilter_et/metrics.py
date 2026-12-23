"""Evaluation metrics against a known ground truth.

After a least-squares affine calibration a*V + b, the normalised RMSE equals sqrt(1 - r^2),
where r is the Pearson correlation; both can therefore be computed in Fourier space for any
linear filter without an inverse FFT (``FourierScorer``).
"""
from __future__ import annotations

import numpy as np

from .filters import _rfft_weight, binned_sums, rfft3

__all__ = ["pearson", "nrmse_cal", "calibrate", "masked_rmse", "FourierScorer", "fsc_curve"]


def pearson(a, b):
    a = np.asarray(a, np.float64).ravel(); b = np.asarray(b, np.float64).ravel()
    a = a - a.mean(); b = b - b.mean()
    return float((a @ b) / np.sqrt((a @ a) * (b @ b)))


def nrmse_cal(v, gt):
    """RMSE of the affinely calibrated volume, divided by SD(gt) (= sqrt(1-r^2))."""
    r = pearson(v, gt)
    return float(np.sqrt(max(0.0, 1.0 - r * r)))


def calibrate(v, gt):
    v = np.asarray(v, np.float64); g = np.asarray(gt, np.float64)
    vm, gm = v.mean(), g.mean()
    a = ((v - vm) * (g - gm)).sum() / ((v - vm) ** 2).sum()
    return (a * (v - vm) + gm).astype(np.float32)


def masked_rmse(v, gt, mask):
    c = calibrate(v, gt)
    d = (c - gt)[mask]
    return float(np.sqrt(np.mean(d.astype(np.float64) ** 2)) / np.std(gt))


class FourierScorer:
    """Fast Pearson / NRMSE / removed-SD of H * FFT(V) against the ground truth."""

    def __init__(self, V, G):
        self.w = _rfft_weight(V.shape)
        self.w0 = self.w.copy()
        dc = np.zeros(V.shape, bool); dc[0, 0, 0] = True
        self.nz = ~dc
        self.A = ((V * np.conj(G)).real * self.w * self.nz).astype(np.float32)
        self.B = ((V * np.conj(V)).real * self.w * self.nz).astype(np.float32)
        self.gg = float(((G * np.conj(G)).real * self.w * self.nz).sum())

    def pearson(self, H):
        num = float((self.A * H).sum(dtype=np.float64))
        den = float((self.B * H * H).sum(dtype=np.float64))
        return num / np.sqrt(den * self.gg)

    def nrmse(self, H):
        r = self.pearson(H)
        return float(np.sqrt(max(0.0, 1 - r * r)))

    def removed_fraction(self, H):
        """SD(V - filtered)/SD(V)."""
        return float(np.sqrt((self.B * (1 - H) ** 2).sum(dtype=np.float64) / self.B.sum(dtype=np.float64)))


def fsc_curve(V, G, labels, nbins):
    """FSC between two spectra in each label bin."""
    w = _rfft_weight(labels.shape)
    s12, s1, s2 = binned_sums(labels, nbins, (V * np.conj(G)).real, (V * np.conj(V)).real, (G * np.conj(G)).real, weight=w)
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where((s1 > 0) & (s2 > 0), s12 / np.sqrt(s1 * s2), np.nan)
