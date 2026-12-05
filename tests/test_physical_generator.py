# -*- coding: utf-8 -*-
"""Generator tests for the physical amplitude mode.

Covers: GT equals the KK target, how eps / s enter the GT, per-spectrum sampling, bitwise-unchanged legacy mode,
folder naming and the manifest overwrite guard.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest
import torch

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

import data_generation as dg  # noqa: E402
import generate_lowsnr_splits as gl  # noqa: E402
from pi_losses import hilbert_transform_padded  # noqa: E402

S = 200
INTERIOR = slice(20, 180)


@pytest.fixture
def physical_200():
    """200 points, channel linewidths, physical amplitude; global state restored afterwards."""
    # These tests check v1 physics / reproducibility, so the v1 settings are pinned explicitly.
    saved = (dg.WAVE_POINTS, dg.LINEWIDTH_MODE, dg.LINEWIDTH_FWHM_CH, dg.N_PEAKS_RANGE, dg.AMPLITUDE_MODE,
             dg.EPSILON_RANGE, dg.SCALE_RANGE, dg.INTENSITY_SCALE, dg.NOISE_STD_RANGE, dg.NOISE_COLORED, dict(dg.NOISE_COLOR))
    dg.set_wave_points(S)
    dg.set_linewidth("channels", (6.0, 30.0), n_peaks=(1, 6))
    dg.set_amplitude("physical", (0.004, 0.03), (0.85, 1.25), 2.0)
    yield
    dg.set_wave_points(saved[0])
    dg.set_linewidth(saved[1], saved[2], n_peaks=saved[3])
    dg.set_amplitude(saved[4], saved[5], saved[6], saved[7])
    dg.set_noise_model(std_range=saved[8], colored=saved[9], color=saved[10])


def _hilbert(v: np.ndarray) -> np.ndarray:
    return hilbert_transform_padded(torch.tensor(v, dtype=torch.float64)[None], 4, "taper").numpy()[0]


def test_gt_is_hilbert_pair_of_z_for_interior_peaks(physical_200):
    """Padded Hilbert transform of z = x/A - A ~ GT: median relative error < 0.1 when all peaks are inside the window."""
    np.random.seed(11)
    errs = []
    while len(errs) < 40:
        cars, raman, p = dg.get_spectrum(7, noise_std=0.0, return_parts=True, wave_points=S)
        centers = p["peak_centers_nu"] * (S - 1)
        if np.any((centers < 20 + p["fwhm_ch"]) | (centers > 180 - p["fwhm_ch"])):
            continue
        A = p["nrb_amplitude"]
        z = cars / A - A
        h = _hilbert(z)
        errs.append(np.linalg.norm(h[INTERIOR] - raman[INTERIOR]) / np.linalg.norm(raman[INTERIOR]))
    assert np.median(errs) < 0.1, np.median(errs)


def test_epsilon_and_scale_enter_gt_exactly(physical_200):
    """Given eps, s: GT = 2*sqrt(sK/2)*eps*Im(chi), A = sqrt(sK/2)*E, x = |A + sqrt(sK/2)*eps*chi|^2 (no noise)."""
    np.random.seed(5)
    eps, s, K = 0.02, 1.1, dg.INTENSITY_SCALE
    cars, raman, p = dg.get_spectrum(7, epsilon=eps, noise_std=0.0, return_parts=True, wave_points=S, scale=s)
    a = np.sqrt(s * K / 2.0)
    assert np.allclose(raman, 2.0 * a * eps * p["chi3"].imag)
    assert np.allclose(p["nrb_amplitude"], a * p["envelope"])
    assert np.allclose(cars, np.abs(a * (p["envelope"] + eps * p["chi3"])) ** 2)
    assert p["scale"] == s and p["epsilon"] == eps and p["intensity_scale"] == K


def test_gt_integral_scales_linearly_with_epsilon_and_sqrt_scale(physical_200):
    """Same chi: GT is proportional to eps and to sqrt(s)."""
    def gt(eps, s, seed=7):
        np.random.seed(seed)
        _, r, _ = dg.get_spectrum(7, epsilon=eps, noise_std=0.0, return_parts=True, wave_points=S, scale=s)
        return r.sum()
    assert np.isclose(gt(0.02, 1.0) / gt(0.01, 1.0), 2.0)
    assert np.isclose(gt(0.01, 4.0) / gt(0.01, 1.0), 2.0)


def test_epsilon_sampled_per_spectrum_log_uniform(physical_200):
    """eps varies per spectrum, stays in range and is ~log-uniform; s is ~uniform."""
    np.random.seed(3)
    eps = np.array([dg.get_spectrum(7, noise_std=0.0, return_parts=True, wave_points=S)[2]["epsilon"] for _ in range(600)])
    lo, hi = dg.EPSILON_RANGE
    assert eps.min() >= lo and eps.max() <= hi
    assert len(np.unique(np.round(eps, 8))) > 500  # not a fixed value
    u = (np.log(eps) - np.log(lo)) / (np.log(hi) - np.log(lo))  # log-uniform -> u ~ U(0,1)
    assert abs(u.mean() - 0.5) < 0.05 and abs(u.std() - 1 / np.sqrt(12)) < 0.03
    np.random.seed(4)
    sc = np.array([dg.get_spectrum(7, noise_std=0.0, return_parts=True, wave_points=S)[2]["scale"] for _ in range(600)])
    assert sc.min() >= dg.SCALE_RANGE[0] and sc.max() <= dg.SCALE_RANGE[1]


def test_legacy_amplitude_mode_is_bitwise_unchanged(physical_200):
    """legacy amplitude + channel linewidths, seed 32 -> first 5 spectra bit-identical to data_synthetic_eps0p02_n0p001_nwl200_fwhm6-30ch."""
    folder = REPO / "all synthetic data" / "data_synthetic_eps0p02_n0p001_nwl200_fwhm6-30ch"
    if not (folder / "CARS_synthetic.npy").is_file():
        pytest.skip("reference dataset not present")
    dg.set_amplitude("legacy")
    np.random.seed(32)
    x, y = dg.generate_batch(5, degree=gl.DEGREE, epsilon=0.02, noise_std=0.001, wave_points=S)
    assert np.array_equal(x.astype(np.float32), np.load(folder / "CARS_synthetic.npy")[:5])
    assert np.array_equal(y.astype(np.float32), np.load(folder / "Raman_synthetic.npy")[:5])


def test_legacy_rejects_scale_argument(physical_200):
    dg.set_amplitude("legacy")
    with pytest.raises(ValueError):
        dg.get_spectrum(7, scale=1.0, wave_points=S)


def test_physical_folder_name(physical_200):
    name = dg.physical_combo_folder("0p001", S)
    assert name == "data_synthetic_phys_eps0p004-0p03_n0p001_nwl200_fwhm6-30ch"
    dg.set_amplitude(epsilon_range=(0.01, 0.1))
    assert dg.physical_combo_folder("0p000", S).startswith("data_synthetic_phys_eps0p01-0p1_n0p000")


def test_generate_splits_writes_all_arrays_and_guards_overwrite(physical_200, tmp_path):
    """Small generation: all files present, settings in the manifest; eps range is in the folder name; conflicting settings are refused."""
    written = gl.main(wave_points=S, root=tmp_path, n_train=20, n_test=10, noise_mode="baked")
    assert len(written) == 4
    f = written[1]
    assert f.name == "data_synthetic_phys_eps0p004-0p03_n0p001_nwl200_fwhm6-30ch"
    for stem in ("CARS", "Raman", "NRB_amplitude", "epsilon", "scale"):
        for part, n in (("synthetic", 30), ("train", 20), ("test", 10)):
            arr = np.load(f / f"{stem}_{part}.npy")
            assert arr.shape[0] == n and arr.dtype == np.float32
    import json
    meta = json.loads((f / "manifest.json").read_text(encoding="utf-8"))
    assert meta["amplitude"]["amplitude_mode"] == "physical"
    assert meta["amplitude"]["epsilon_range"] == [0.004, 0.03]
    assert meta["noise_std"] == 0.001 and meta["n_train"] == 20
    assert "noise_model" not in meta and "split_policy" not in meta  # v1 manifests carry no v2 keys
    # same settings: rebuilding in place is allowed
    gl.main(wave_points=S, root=tmp_path, n_train=20, n_test=10, noise_mode="baked")
    # changed n_train (guarded key) -> refused unless --force
    with pytest.raises(FileExistsError):
        gl.main(wave_points=S, root=tmp_path, n_train=25, n_test=10, noise_mode="baked")
    gl.main(wave_points=S, root=tmp_path, n_train=25, n_test=10, force=True, noise_mode="baked")
    assert np.load(f / "CARS_train.npy").shape[0] == 25
