import numpy as np
import pytest

from geofilter_et import geometry as g
from geofilter_et import filters as F
from geofilter_et import metrics as M
from geofilter_et import simulate as S

ANG = np.linspace(-74.0, 45.99, 41)


def test_wedge_fraction_and_poor_support_inside_wedge():
    m = g.support_maps((96,) * 3, ANG, 90.0)
    ins = (m["q"] <= 1) & (m["K"] > 0)
    assert abs(m["wedge"][ins].mean() - 60.01 / 180) < 0.01
    poor = m["theta"] > m["spacing"] / 2
    assert m["wedge"][ins & poor].all()  # poor support lies only in the missing wedge
    assert m["delta"][~m["wedge"]].max() <= m["max_gap"] / 2 + 1e-3


def test_axis_rotation_matches_manuscript_vector():
    ux, uy = g.axis_vector(84.11)
    assert np.allclose([ux, uy], [0.10261893, 0.99472074], atol=1e-6)


def test_single_tilt_backprojection_lies_on_predicted_plane():
    N = 64
    rng = np.random.default_rng(0)
    proj = rng.normal(size=(1, N, N)).astype(np.float32)
    for t in (-50.0, 20.0):
        vol = S.wbp(proj, [t])
        P = np.abs(np.fft.rfftn(vol)) ** 2
        m = g.support_maps(vol.shape, [t], 90.0)
        on = m["dmin"] < 1.0 / N
        wrong = g.support_maps(vol.shape, [-t], 90.0)["dmin"] < 1.0 / N
        # most energy on the predicted plane (box truncation and interpolation leak the rest)
        assert P[on].sum() / P.sum() > 0.7
        assert P[on].sum() > 5 * P[wrong & ~on].sum()


def test_fourier_scorer_matches_real_space():
    rng = np.random.default_rng(1)
    v = rng.normal(size=(32,) * 3).astype(np.float32)
    gt = (v + rng.normal(size=v.shape)).astype(np.float32)
    V, G = F.rfft3(v), F.rfft3(gt)
    sc = M.FourierScorer(V, G)
    K = g.support_maps(v.shape, ANG)["K"]
    H = F.gaussian(K, 1.0)
    vf = F.apply_transfer(v, H)
    assert abs(sc.pearson(H) - M.pearson(vf, gt)) < 1e-4
    assert abs(sc.nrmse(H) - M.nrmse_cal(vf, gt)) < 1e-4


def test_transfers_are_unity_at_dc():
    m = g.support_maps((32,) * 3, ANG)
    R = F.reliability((32,) * 3, ANG)
    for H in (F.gaussian(m["K"], 2), F.hgeom(R, m["q"]), F.geomod(m["K"], m["q"], m["theta"], m["spacing"], 1, 5)):
        assert abs(H[0, 0, 0] - 1) < 1e-6 and H.min() >= 0 and H.max() <= 1 + 1e-6


def test_fsc_wiener_identical_halves_gives_unity():
    rng = np.random.default_rng(2)
    v = rng.normal(size=(32,) * 3).astype(np.float32)
    out = F.filter_volume(v, ANG, method="fsc-wiener", half1=v, half2=v)
    assert np.corrcoef(out.ravel(), v.ravel())[0, 1] > 0.999


def test_calibrated_deconvolution_improves_on_wbp():
    from geofilter_et.deconv import deconvolve
    n = 64
    ang = np.arange(-60.0, 60.01, 3.0)
    ph = S.make_phantom(7, n)
    gt = S.rasterize(ph)
    P = S.project(ph, ang)
    h1, h2 = S.add_noise_halves(P, 1.0, np.random.default_rng(0))
    full = (S.wbp(h1, ang) + S.wbp(h2, ang)) / 2
    out = deconvolve(full, ang, 90.0, sigma=1.2, eps=0.03)
    assert np.isfinite(out).all()
    assert M.nrmse_cal(out, gt) < M.nrmse_cal(full, gt)


def test_support_classes_cover_all_voxels():
    m = g.support_maps((48,) * 3, ANG)
    for scheme, n in g.N_CLASSES.items():
        lab = g.support_classes(m, scheme)
        assert lab.min() >= 0 and lab.max() < n


def test_cli_roundtrip(tmp_path):
    pytest.importorskip("mrcfile")
    from geofilter_et.cli import main
    from geofilter_et.io import write_mrc, read_mrc
    rng = np.random.default_rng(3)
    v = rng.normal(size=(32,) * 3).astype(np.float32)
    write_mrc(tmp_path / "t.mrc", v)
    (tmp_path / "t.tlt").write_text("\n".join(f"{a:.2f}" for a in ANG))
    assert main(["--tomo", str(tmp_path / "t.mrc"), "--tlt", str(tmp_path / "t.tlt"), "--method", "geomod",
                 "-o", str(tmp_path / "o.mrc")]) == 0
    assert main(["--tlt", str(tmp_path / "t.tlt"), "--report", "--size", "32"]) == 0
    out, _ = read_mrc(tmp_path / "o.mrc")
    assert out.shape == v.shape and np.isfinite(out).all()
