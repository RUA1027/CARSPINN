# -*- coding: utf-8 -*-
"""Empirical noise bank: extraction, sampling, dataset generation, fresh-noise training, tag parsing."""
from __future__ import annotations

import json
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
import real_noise_bank as rnb  # noqa: E402
import train as T  # noqa: E402
from dataset import get_dataset  # noqa: E402

S = 200


# ---------------- extraction ----------------
@pytest.fixture(scope="module")
def toy_cube():
    """96x96 px, 80 channels: a central "cell" disk with a Raman band, weak background; white noise sigma=1e-3."""
    rng = np.random.default_rng(0)
    s, y, x = 80, 96, 96
    ch = np.arange(s)
    ref = 0.5 + 0.5 * np.exp(-0.5 * ((ch - 45) / 30.0) ** 2)
    chi = 1.0 / ((40 - ch) - 1j * 4.0)
    chi = chi / np.abs(chi).max()
    yy, xx = np.mgrid[:y, :x]
    cell = (yy - y / 2) ** 2 + (xx - x / 2) ** 2 < 18 ** 2
    rho = np.where(cell, 0.04, 0.003)
    cube = ref[:, None, None] * np.abs(1 + rho[None] * chi[:, None, None]) ** 2
    cube = cube + rng.normal(0, 1e-3, cube.shape)
    return cube.astype(np.float32), ref, cell


def test_extract_noise_bank_masks_splits_and_level(toy_cube):
    cube, ref, cell = toy_cube
    bank = rnb.extract_noise_bank(cube, ref, name="toy", margin=6, spatial_sigma=3.0, tile=16, border=6)
    bm, em, tc = bank["bank_mask"], bank["eval_mask"], bank["tile_class"]
    assert not (bm & cell).any() and not (em & cell).any()  # cell pixels never enter the bank
    assert not (bm & em).any()  # scoring-only pixels and bank pixels are disjoint
    ty, tx = np.indices(cell.shape)
    assert np.array_equal(tc, ((ty // 16) + 2 * (tx // 16)) % 4)
    assert bank["train"].shape == (int((bm & (tc <= 1)).sum()), 80) and bank["test"].shape == (int((bm & (tc == 2)).sum()), 80)
    assert np.allclose(bank["train"].mean(axis=0), 0.0, atol=1e-6)  # train bank is zero-mean per channel
    # white noise sigma=1e-3: residual rms after trend removal should be close to 1e-3
    assert bank["meta"]["rms_per_channel"]["train"] == pytest.approx(1e-3, rel=0.1)
    assert abs(bank["meta"]["spectral_acf_train"]["lag1"]) < 0.1  # white noise is spectrally uncorrelated


def test_noise_bank_roundtrip_and_name_validation(toy_cube, tmp_path):
    cube, ref, _ = toy_cube
    bank = rnb.extract_noise_bank(cube, ref, name="toy", margin=6, spatial_sigma=3.0, tile=16, border=6)
    p = rnb.save_noise_bank(tmp_path / "bank.npz", bank)
    back = rnb.load_noise_bank(p)
    for k in ("train", "test", "bank_mask", "eval_mask", "tile_class"):
        assert np.array_equal(back[k], bank[k])
    assert back["meta"]["name"] == "toy"
    with pytest.raises(ValueError):
        rnb.extract_noise_bank(cube, ref, name="Bad_Name", margin=6, spatial_sigma=3.0, tile=16, border=6)


# ---------------- sampling ----------------
def _bank_model(rows, scale=(0.5, 1.5)):
    return {"kind": dg.NOISE_BANK_KIND, "bank_name": "toy", "bank_file": "noise_bank.npz", "scale_range": list(scale), "_bank": rows}


def test_sample_noise_from_bank():
    rng = np.random.default_rng(0)
    rows = rng.normal(0, 1e-3, (50, S)).astype(np.float32)
    n = dg.sample_noise(S, np.random.default_rng(1), model=_bank_model(rows, (1.0, 1.0)))
    assert any(np.allclose(n, r) for r in rows)  # with scale 1 the draw is one of the bank rows
    n2, sig = dg.sample_noise(S, np.random.default_rng(2), model=_bank_model(rows), return_std=True)
    j = int(np.argmax(rows @ n2 / (np.linalg.norm(rows, axis=1) * np.linalg.norm(n2))))
    a = float(n2 @ rows[j] / (rows[j] @ rows[j]))
    assert np.allclose(n2, a * rows[j], atol=1e-9) and 0.5 <= a <= 1.5 and sig == pytest.approx(np.sqrt((n2 ** 2).mean()))
    np.random.seed(3)  # the global RNG works too
    assert dg.sample_noise(S, model=_bank_model(rows)).shape == (S,)
    assert dg.noise_folder_token(_bank_model(rows)) == "nbank-toy"
    with pytest.raises(ValueError):
        dg.sample_noise(S, rng, model={k: v for k, v in _bank_model(rows).items() if k != "_bank"})
    with pytest.raises(ValueError):
        dg.sample_noise(S + 1, rng, model=_bank_model(rows))


# ---------------- dataset generation / fresh noise / tag ----------------
@pytest.fixture
def v2_globals():
    saved = (dg.WAVE_POINTS, dg.LINEWIDTH_MODE, dg.LINEWIDTH_FWHM_CH, dg.N_PEAKS_RANGE, dg.AMPLITUDE_MODE,
             dg.EPSILON_RANGE, dg.SCALE_RANGE, dg.INTENSITY_SCALE, dg.NOISE_STD_RANGE, dg.NOISE_COLORED, dict(dg.NOISE_COLOR))
    dg.set_wave_points(S)
    dg.set_linewidth("channels", (6.0, 30.0), n_peaks=(1, 6))
    dg.set_amplitude("physical", (0.002, 0.03), (0.85, 1.25), 2.0)
    dg.set_noise_model(std_range=(0.0, 0.002), colored=True)
    yield
    dg.set_wave_points(saved[0])
    dg.set_linewidth(saved[1], saved[2], n_peaks=saved[3])
    dg.set_amplitude(saved[4], saved[5], saved[6], saved[7])
    dg.set_noise_model(std_range=saved[8], colored=saved[9], color=saved[10])


@pytest.fixture
def toy_bank_file(tmp_path):
    rng = np.random.default_rng(7)
    bank = {
        "train": rng.normal(0, 2e-3, (400, S)).astype(np.float32),
        "test": rng.normal(0, 2e-3, (150, S)).astype(np.float32),
        "bank_mask": np.zeros((8, 8), bool), "eval_mask": np.zeros((8, 8), bool), "tile_class": np.zeros((8, 8), np.int8),
        "meta": {"name": "toy"},
    }
    return rnb.save_noise_bank(tmp_path / "bank_toy.npz", bank), bank


def _best_row(rows, v):
    c = rows @ v / (np.linalg.norm(rows, axis=1) * np.linalg.norm(v))
    j = int(np.argmax(c))
    return j, float(c[j]), float(v @ rows[j] / (rows[j] @ rows[j]))


def test_generate_with_noise_bank_same_clean_spectra_real_noise(v2_globals, tmp_path, toy_bank_file):
    bank_path, bank = toy_bank_file
    root = tmp_path / "syn"
    param = gl.main(wave_points=S, root=root, n_train=60, n_test=20)[0]
    f = gl.main(wave_points=S, root=root, n_train=60, n_test=20, noise_bank=bank_path)[0]
    assert f.name == "data_synthetic_phys_eps0p002-0p03_pk1-6_nbank-toy_nwl200_fwhm6-30ch"
    assert (f / "noise_bank.npz").is_file()
    for stem in ("CARS_clean", "Raman", "NRB_amplitude", "epsilon", "scale", "n_peaks"):  # only the noise differs
        assert np.array_equal(np.load(f / f"{stem}_synthetic.npy"), np.load(param / f"{stem}_synthetic.npy")), stem
    meta = json.loads((f / "manifest.json").read_text(encoding="utf-8"))
    nm = meta["noise_model"]
    assert nm["kind"] == dg.NOISE_BANK_KIND and nm["bank_name"] == "toy" and nm["scale_range"] == [0.5, 1.5] and nm["test_scale"] == 1.0
    assert meta["tag"] == "phys_eps0p002-0p03_pk1-6_nbank-toy" and "_bank" not in nm
    te = np.load(f / "CARS_test.npy").astype(np.float64) - np.load(f / "CARS_clean_test.npy").astype(np.float64)
    tr = np.load(f / "CARS_train.npy").astype(np.float64) - np.load(f / "CARS_clean_train.npy").astype(np.float64)
    for v in te[:10]:  # fixed test split: test bank x 1.0
        _, c, a = _best_row(bank["test"].astype(np.float64), v)
        assert c > 0.9999 and a == pytest.approx(1.0, abs=1e-3)
    for v in tr[:10]:  # training rows: train bank x U(0.5, 1.5)
        _, c, a = _best_row(bank["train"].astype(np.float64), v)
        assert c > 0.9999 and 0.5 - 1e-3 <= a <= 1.5 + 1e-3
    # nested extension + noise bank: name gets _tr; clean spectra are checked against the parametric _tr folder
    gl.main(wave_points=S, root=root, n_train=60, n_test=20, train_total=150)
    fn = gl.main(wave_points=S, root=root, n_train=60, n_test=20, train_total=150, noise_bank=bank_path)[0]
    assert fn.name == "data_synthetic_phys_eps0p002-0p03_pk1-6_nbank-toy_tr150_nwl200_fwhm6-30ch"


def test_generate_with_noise_bank_rejects_conflicts(v2_globals, tmp_path, toy_bank_file):
    bank_path, _ = toy_bank_file
    with pytest.raises(ValueError):
        gl.main(wave_points=S, root=tmp_path, n_train=60, n_test=20, noise_bank=bank_path, white_noise=True)
    with pytest.raises(ValueError):
        gl.main(wave_points=S, root=tmp_path, n_train=60, n_test=20, noise_bank=bank_path, noise_mode="baked")
    bad = rnb.save_noise_bank(tmp_path / "bad.npz", {"train": np.zeros((10, S + 1), np.float32), "test": np.zeros((10, S + 1), np.float32),
                                                     "bank_mask": np.zeros((2, 2), bool), "eval_mask": np.zeros((2, 2), bool),
                                                     "tile_class": np.zeros((2, 2), np.int8), "meta": {"name": "bad"}})
    with pytest.raises(ValueError):
        gl.main(wave_points=S, root=tmp_path, n_train=60, n_test=20, noise_bank=bad)


def test_fresh_noise_uses_train_bank_only_and_tag_parses(v2_globals, tmp_path, toy_bank_file):
    bank_path, bank = toy_bank_file
    f = gl.main(wave_points=S, root=tmp_path, n_train=60, n_test=20, noise_bank=bank_path)[0]
    ds = get_dataset(str(f), scale_type="none", n_wl=S, fresh_noise=True)
    torch.manual_seed(0)
    for i in (0, 7, 59):
        x, _ = ds[i]
        v = (x - ds.cars_clean[i]).numpy().astype(np.float64)
        _, c_tr, a = _best_row(bank["train"].astype(np.float64), v)
        _, c_te, _ = _best_row(bank["test"].astype(np.float64), v)
        assert c_tr > 0.9999 and c_te < 0.9 and 0.5 - 1e-3 <= a <= 1.5 + 1e-3
    (f / "noise_bank.npz").unlink()
    with pytest.raises(ValueError, match="noise_bank.npz is missing"):
        get_dataset(str(f), scale_type="none", n_wl=S, fresh_noise=True)
    c = T.build_config("physical", "phys_eps0p002-0p03_pk1-6_nbank-cells_tr10k", save_dir=tmp_path)
    assert c["data_folder"].name == "data_synthetic_phys_eps0p002-0p03_pk1-6_nbank-cells_tr10k_nwl200_fwhm6-30ch"
    assert c["ckpt_best"].name == "model_RamPINN_phys_eps0p002-0p03_pk1-6_nbank-cells_tr10k_supervised_nwl200_fwhm6-30ch_kkpad4_eq_fresh_best.pth"
    with pytest.raises(ValueError):
        T.build_config("physical", "phys_eps0p002-0p03_pk1-6_nbank-Cells", save_dir=tmp_path)
