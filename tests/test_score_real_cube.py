# -*- coding: utf-8 -*-
"""score_real_cube.py on a small synthetic cube with a known answer: reference, band detection, masks, metric directions."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

import score_real_cube as sc  # noqa: E402

S, Y, X = 80, 56, 56
BAND_CH, HWHM = 40, 4.0


@pytest.fixture(scope="module")
def toy():
    """Central "cell" disk (rho=0.04), background rho=0.005; one Lorentzian band at ch40; broad NRB reference; white noise 5e-4."""
    rng = np.random.default_rng(0)
    ch = np.arange(S)
    ref = 0.5 + 0.5 * np.exp(-0.5 * ((ch - 45) / 30.0) ** 2)
    chi = 1.0 / ((BAND_CH - ch) - 1j * HWHM)
    chi = chi / np.abs(chi).max()
    yy, xx = np.mgrid[:Y, :X]
    cell = (yy - Y / 2) ** 2 + (xx - X / 2) ** 2 < 15 ** 2
    rho = np.where(cell, 0.04, 0.005)
    scale = np.where(cell, 1.05, 0.95)
    cube = scale[None] * ref[:, None, None] * np.abs(1 + rho[None] * chi[:, None, None]) ** 2
    cube = cube + rng.normal(0, 5e-4, cube.shape)
    truth = (rho[None] * chi.imag[:, None, None]).astype(np.float32)
    return cube.astype(np.float32), ref, truth, cell


def test_reference_detects_band_and_masks(toy):
    cube, ref, truth, cell = toy
    kk = sc.kk_pec_reference(cube, ref)
    b = sc.detect_band(kk)
    assert abs(b["peak"] - BAND_CH) <= 2 and b["lo"] < BAND_CH < b["hi"]
    c, bg = sc.cell_background_masks(kk[b["lo"]:b["hi"]].mean(axis=0))
    assert c.sum() > 50 and bg.sum() > 50
    assert (c & cell).sum() / c.sum() > 0.95 and (bg & ~cell).sum() / bg.sum() > 0.95


def test_metrics_rank_clean_output_above_peaky_noise(toy):
    """Truth + white noise vs truth + peak-like (spectrally smooth) noise: the latter has lower N_eff, higher acf1, lower CNR."""
    cube, ref, truth, _ = toy
    rng = np.random.default_rng(1)
    white = truth * 2 + rng.normal(0, 2e-3, truth.shape).astype(np.float32)
    k = np.exp(-0.5 * (np.arange(-12, 13) / 4.0) ** 2)
    k /= np.sqrt((k ** 2).sum())
    raw = rng.normal(0, 1, (S + 24,) + truth.shape[1:])
    smooth = np.apply_along_axis(lambda v: np.convolve(v, k, mode="valid"), 0, raw)[:S] * 6e-3
    peaky = truth * 2 + smooth.astype(np.float32)
    res = sc.score_predictions(cube, {"white": white, "peaky": peaky}, ref)
    w, p = res["methods"]["white"], res["methods"]["peaky"]
    assert w["neff_band_bg"] > 3 * p["neff_band_bg"]
    assert p["acf1_bg"] > 0.8 > w["acf1_bg"]
    assert w["cnr_px"] > p["cnr_px"]
    assert w["corr_ref_s2"] > 0.9
    assert set(res["gates"]) == {"white", "peaky"}
    sc.print_scorecard(res)


def test_amplitude_slope_recovers_scaling(toy):
    cube, ref, truth, _ = toy
    kk = sc.kk_pec_reference(cube, ref)
    res = sc.score_predictions(cube, {"x3": kk * 3.0}, ref, ref=kk)
    assert res["methods"]["x3"]["amp_slope"] == pytest.approx(3.0, rel=1e-3)
    assert res["methods"]["x3"]["cnr_px"] == pytest.approx(res["methods"]["KK+PEC (reference)"]["cnr_px"], rel=1e-3)


def test_exclude_mask_removes_pixels_from_background_statistics(toy):
    """exclude_mask only affects the background mask and pixel-noise statistics; without it results are unchanged."""
    cube, ref, truth, cell = toy
    kk = sc.kk_pec_reference(cube, ref)
    pred = {"x2": kk * 2.0}
    base = sc.score_predictions(cube, pred, ref, ref=kk)
    again = sc.score_predictions(cube, pred, ref, ref=kk, exclude_mask=None)
    assert base["methods"] == again["methods"] and again["excluded_pixels"] == 0
    excl = np.zeros(cell.shape, bool)
    excl[:, : cell.shape[1] // 2] = True  # exclude the left half
    res = sc.score_predictions(cube, pred, ref, ref=kk, exclude_mask=excl)
    assert res["excluded_pixels"] == int(excl.sum())
    assert res["mask_fraction"]["bg"] < base["mask_fraction"]["bg"]
    for name in ("KK+PEC (reference)", "x2"):
        assert np.isfinite(res["methods"][name]["noise_px"]) and np.isfinite(res["methods"][name]["neff_band_bg"])
    # scaling unaffected by the exclusion: 2x input still gives 2x noise
    assert res["methods"]["x2"]["noise_px"] == pytest.approx(2 * res["methods"]["KK+PEC (reference)"]["noise_px"], rel=1e-6)
    with pytest.raises(ValueError):
        sc.score_predictions(cube, pred, ref, ref=kk, exclude_mask=np.zeros((3, 3), bool))


def test_load_cube_syx_moves_spectral_axis(tmp_path):
    arr = np.zeros((10, 12, 30), dtype=np.float32)
    np.save(tmp_path / "c.npy", arr)
    assert sc.load_cube_syx(tmp_path / "c.npy", n_wl=30).shape == (30, 10, 12)
    assert sc.load_cube_syx(tmp_path / "c.npy").shape == (10, 12, 30)  # without n_wl the shortest axis is spectral
