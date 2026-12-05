# -*- coding: utf-8 -*-
"""v2 generator: weak-peak prior (peak-free spectra off by default but supported), measured noise model, fresh datasets, v1 reproducibility."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pytest

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

import data_generation as dg  # noqa: E402
import generate_lowsnr_splits as gl  # noqa: E402

S = 200
V1 = REPO / "all synthetic data" / "data_synthetic_phys_eps0p004-0p03_n0p001_nwl200_fwhm6-30ch"


@pytest.fixture
def restore_globals():
    saved = (dg.WAVE_POINTS, dg.LINEWIDTH_MODE, dg.LINEWIDTH_FWHM_CH, dg.N_PEAKS_RANGE, dg.AMPLITUDE_MODE,
             dg.EPSILON_RANGE, dg.SCALE_RANGE, dg.INTENSITY_SCALE, dg.NOISE_STD_RANGE, dg.NOISE_COLORED, dict(dg.NOISE_COLOR))
    dg.set_wave_points(S)
    yield
    dg.set_wave_points(saved[0])
    dg.set_linewidth(saved[1], saved[2], n_peaks=saved[3])
    dg.set_amplitude(saved[4], saved[5], saved[6], saved[7])
    dg.set_noise_model(std_range=saved[8], colored=saved[9], color=saved[10])


def _acf(Z: np.ndarray, lags: int = 6) -> np.ndarray:
    z = Z - Z.mean(axis=1, keepdims=True)
    a0 = (z * z).mean()
    return np.array([(z[:, :-k] * z[:, k:]).mean() / a0 for k in range(1, lags + 1)])


def test_v2_defaults_no_empty_spectra_but_weak_eps_floor():
    """By default no peak-free spectra are generated (N_PEAKS_RANGE starts at 1); weak peaks come from the low end of
    EPSILON_RANGE. Peak-free spectra remain available via an explicit n_peaks=(0, ...)."""
    assert dg.N_PEAKS_RANGE == (1, 6) and dg.EPSILON_RANGE[0] <= 0.002
    assert dg.NOISE_STD_RANGE == (0.0, 0.002) and dg.NOISE_COLORED


def test_empty_spectrum_override_has_zero_gt_zero_epsilon_and_pure_nrb_cars(restore_globals):
    """Explicit n_peaks=(0, 0): the peak-free mechanism itself still works."""
    dg.set_linewidth("channels", (6.0, 30.0), n_peaks=(0, 0))
    dg.set_amplitude("physical")
    np.random.seed(0)
    cars, raman, p = dg.get_spectrum(7, noise_std=0.0, return_parts=True, wave_points=S)
    assert p["n_peaks"] == 0 and p["epsilon"] == 0.0
    assert np.all(raman == 0.0)
    assert np.allclose(cars, p["nrb_amplitude"] ** 2)


def test_colored_noise_matches_measured_autocorrelation(restore_globals):
    """jitter=0, fixed sigma: total sigma exact, ACF matches cells.tif (lag1 +0.31, lag2 +0.15, lag4 -0.10, lag5 -0.09)."""
    rng = np.random.default_rng(0)
    model = {**dg.noise_model_settings(), "std_range": [0.00144, 0.00144], "fraction_jitter": 0.0}
    Z = np.stack([dg.sample_noise(S, rng, model=model) for _ in range(6000)])
    assert np.sqrt((Z ** 2).mean()) == pytest.approx(0.00144, rel=0.03)
    a = _acf(Z)
    measured = np.array([0.306, 0.153, -0.018, -0.100, -0.089, -0.035])
    assert np.max(np.abs(a - measured)) < 0.04, a


def test_white_noise_option_and_zero_std(restore_globals):
    rng = np.random.default_rng(1)
    white = {**dg.noise_model_settings(), "colored": False, "std_range": [0.001, 0.001]}
    Z = np.stack([dg.sample_noise(S, rng, model=white) for _ in range(3000)])
    assert abs(_acf(Z)[0]) < 0.02
    zero = {**dg.noise_model_settings(), "std_range": [0.0, 0.0]}
    assert np.all(dg.sample_noise(S, rng, model=zero) == 0.0)


def test_sample_noise_std_is_uniform_and_global_rng_reproducible(restore_globals):
    rng = np.random.default_rng(2)
    sig = np.array([dg.sample_noise(S, rng, return_std=True)[1] for _ in range(4000)])
    assert sig.min() >= 0.0 and sig.max() <= 0.002 and abs(sig.mean() - 0.001) < 3e-5
    np.random.seed(5)
    a = dg.sample_noise(S)
    np.random.seed(5)
    assert np.array_equal(a, dg.sample_noise(S))


def test_set_noise_model_validates(restore_globals):
    with pytest.raises(ValueError):
        dg.set_noise_model(color={"band_fraction": 0.8, "low_fraction": 0.3})
    with pytest.raises(ValueError):
        dg.set_noise_model(color={"no_such_key": 1.0})
    with pytest.raises(ValueError):
        dg.set_noise_model(std_range=(0.002, 0.001))


def test_v2_folder_name_and_token(restore_globals):
    """Default number-of-peaks range is (1, 6), as in v1."""
    dg.set_linewidth("channels", (6.0, 30.0), n_peaks=(1, 6))
    dg.set_amplitude("physical", (0.002, 0.03))
    dg.set_noise_model(std_range=(0.0, 0.002), colored=True)
    assert dg.physical_v2_folder(S) == "data_synthetic_phys_eps0p002-0p03_pk1-6_n0-0p002c_nwl200_fwhm6-30ch"
    dg.set_noise_model(colored=False)
    assert dg.noise_folder_token() == "n0-0p002"


def test_fresh_generation_writes_clean_and_fixed_realisation(restore_globals, tmp_path):
    """Explicit n_peaks=(0, 6) through the full generate_lowsnr_splits pipeline (empty spectra, manifest, n_peaks/eps = 0)."""
    dg.set_linewidth("channels", (6.0, 30.0), n_peaks=(0, 6))
    dg.set_amplitude("physical", (0.002, 0.03), (0.85, 1.25), 2.0)
    dg.set_noise_model(std_range=(0.0, 0.002), colored=True)
    written = gl.main(wave_points=S, root=tmp_path, n_train=60, n_test=20)
    assert len(written) == 1
    f = written[0]
    assert f.name == "data_synthetic_phys_eps0p002-0p03_pk0-6_n0-0p002c_nwl200_fwhm6-30ch"
    for stem in ("CARS", "CARS_clean", "Raman", "NRB_amplitude", "epsilon", "scale", "n_peaks", "noise_std"):
        for part, n in (("synthetic", 80), ("train", 60), ("test", 20)):
            assert np.load(f / f"{stem}_{part}.npy").shape[0] == n
    meta = json.loads((f / "manifest.json").read_text(encoding="utf-8"))
    assert meta["noise_mode"] == "fresh" and meta["split_policy"] == "head_tail"
    assert meta["tag"] == "phys_eps0p002-0p03_pk0-6_n0-0p002c"
    assert meta["noise_model"]["std_range"] == [0.0, 0.002] and meta["noise_model"]["colored"] is True
    assert meta["linewidth"]["n_peaks_range"] == [0, 6] and meta["amplitude"]["epsilon_range"] == [0.002, 0.03]
    cars, clean = np.load(f / "CARS_synthetic.npy"), np.load(f / "CARS_clean_synthetic.npy")
    sig = np.load(f / "noise_std_synthetic.npy")
    assert not np.array_equal(cars, clean)
    assert np.sqrt(((cars - clean) ** 2).mean()) == pytest.approx(np.sqrt((sig ** 2).mean()), rel=0.25)
    npk, raman, eps = np.load(f / "n_peaks_synthetic.npy"), np.load(f / "Raman_synthetic.npy"), np.load(f / "epsilon_synthetic.npy")
    assert np.all(raman[npk == 0] == 0) and np.all(eps[npk == 0] == 0) and np.all(eps[npk > 0] >= 0.002)
    # same settings: allowed; new noise model -> new folder; same name but different n_train -> refused
    gl.main(wave_points=S, root=tmp_path, n_train=60, n_test=20)
    with pytest.raises(FileExistsError):
        gl.main(wave_points=S, root=tmp_path, n_train=61, n_test=20)
    w2 = gl.main(wave_points=S, root=tmp_path, n_train=60, n_test=20, white_noise=True)
    assert w2[0].name.endswith("_n0-0p002_nwl200_fwhm6-30ch")


# ---------------- nested training-set extension (--n-train) ----------------
_STEMS = ("CARS", "CARS_clean", "Raman", "NRB_amplitude", "epsilon", "scale", "n_peaks", "noise_std")


def _v2_defaults():
    dg.set_linewidth("channels", (6.0, 30.0), n_peaks=(1, 6))
    dg.set_amplitude("physical", (0.002, 0.03), (0.85, 1.25), 2.0)
    dg.set_noise_model(std_range=(0.0, 0.002), colored=True)


def test_train_size_token_and_nested_folder_name(restore_globals):
    assert dg.train_size_token(None) == "" and dg.train_size_token(10000) == "_tr10k" and dg.train_size_token(150) == "_tr150"
    with pytest.raises(ValueError):
        dg.train_size_token(0)
    _v2_defaults()
    assert (dg.physical_v2_folder(S, train_token=dg.train_size_token(10000))
            == "data_synthetic_phys_eps0p002-0p03_pk1-6_n0-0p002c_tr10k_nwl200_fwhm6-30ch")
    # no token = base dataset, unchanged name
    assert dg.physical_v2_folder(S) == "data_synthetic_phys_eps0p002-0p03_pk1-6_n0-0p002c_nwl200_fwhm6-30ch"


def test_nested_extension_keeps_base_train_head_and_test_bit_identical(restore_globals, tmp_path):
    """Base 60 train + 20 test -> nested 150 train: first 60 train and all 20 test spectra bit-identical, 90 new spectra
    drawn further along the RNG stream; the base folder is not modified."""
    _v2_defaults()
    base = gl.main(wave_points=S, root=tmp_path, n_train=60, n_test=20)[0]
    base_bytes = {s: (base / f"{s}_synthetic.npy").read_bytes() for s in _STEMS}
    nested = gl.main(wave_points=S, root=tmp_path, n_train=60, n_test=20, train_total=150)[0]
    assert nested.name == "data_synthetic_phys_eps0p002-0p03_pk1-6_n0-0p002c_tr150_nwl200_fwhm6-30ch"
    for s in _STEMS:
        b_tr, b_te = np.load(base / f"{s}_train.npy"), np.load(base / f"{s}_test.npy")
        n_tr, n_te = np.load(nested / f"{s}_train.npy"), np.load(nested / f"{s}_test.npy")
        assert n_tr.shape[0] == 150 and n_te.shape[0] == 20
        assert np.array_equal(n_tr[:60], b_tr), s
        assert np.array_equal(n_te, b_te), s
        assert (base / f"{s}_synthetic.npy").read_bytes() == base_bytes[s]  # base dataset untouched
    extra, test = np.load(nested / "CARS_clean_train.npy")[60:], np.load(nested / "CARS_clean_test.npy")
    assert not any(np.array_equal(e, t) for e in extra for t in test)
    meta = json.loads((nested / "manifest.json").read_text(encoding="utf-8"))
    assert meta["tag"] == "phys_eps0p002-0p03_pk1-6_n0-0p002c_tr150"
    assert meta["n_train"] == 150 and meta["n_test"] == 20 and meta["split_policy"] == "head_tail"
    assert meta["nested"]["base_tag"] == "phys_eps0p002-0p03_pk1-6_n0-0p002c"
    assert meta["nested"]["base_n_train"] == 60 and meta["nested"]["n_extra_train"] == 90
    # train_total == base size -> the base dataset itself
    again = gl.main(wave_points=S, root=tmp_path, n_train=60, n_test=20, train_total=60)[0]
    assert again == base and (base / "CARS_synthetic.npy").read_bytes() == base_bytes["CARS"]


def test_nested_extension_rejects_bad_requests(restore_globals, tmp_path):
    _v2_defaults()
    with pytest.raises(ValueError):
        gl.main(wave_points=S, root=tmp_path, n_train=60, n_test=20, train_total=30)  # can only grow
    with pytest.raises(ValueError):
        gl.main(wave_points=S, root=tmp_path, n_train=60, n_test=20, train_total=150, noise_mode="baked")
    with pytest.raises(ValueError):
        gl.main(wave_points=S, root=tmp_path, n_train=60, n_test=20, train_total=150, amplitude_mode="legacy")


def test_nested_extension_refuses_when_base_on_disk_differs(restore_globals, tmp_path):
    """Same settings but the base on disk differs (generator changed) -> error, and no nested folder is written."""
    _v2_defaults()
    base = gl.main(wave_points=S, root=tmp_path, n_train=60, n_test=20)[0]
    raman_test = np.load(base / "Raman_test.npy")
    raman_test[0, 50] += 1e-3
    np.save(base / "Raman_test.npy", raman_test)
    with pytest.raises(RuntimeError, match="nested check failed"):
        gl.main(wave_points=S, root=tmp_path, n_train=60, n_test=20, train_total=150)
    assert not (tmp_path / "data_synthetic_phys_eps0p002-0p03_pk1-6_n0-0p002c_tr150_nwl200_fwhm6-30ch").exists()


def test_v1_physical_dataset_still_reproduces_bitwise(restore_globals):
    """v2 changes must not alter the v1 RNG sequence: seed 102, first 5 spectra bit-identical to the v1 data on disk."""
    if not (V1 / "CARS_synthetic.npy").is_file():
        pytest.skip("v1 physical dataset not present")
    dg.set_linewidth("channels", (6.0, 30.0), n_peaks=(1, 6))
    dg.set_amplitude("physical", (0.004, 0.03), (0.85, 1.25), 2.0)
    np.random.seed(102)
    b = dg.generate_batch_physical(5, degree=gl.DEGREE, noise_std=0.001, wave_points=S)
    assert np.array_equal(b["cars"].astype(np.float32), np.load(V1 / "CARS_synthetic.npy")[:5])
    assert np.array_equal(b["raman"].astype(np.float32), np.load(V1 / "Raman_synthetic.npy")[:5])
