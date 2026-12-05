# -*- coding: utf-8 -*-
"""dataset.py extra arrays, train.py config parsing and smoke training of both pipelines."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest
import torch

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

import train as T  # noqa: E402
from dataset import get_dataset  # noqa: E402
from physical_model import units_from_state_dict  # noqa: E402

PHYS = REPO / "all synthetic data" / "data_synthetic_phys_eps0p004-0p03_n0p001_nwl200_fwhm6-30ch"
LEGACY = REPO / "all synthetic data" / "data_synthetic_eps0p02_n0p001_nwl200_fwhm6-30ch"
needs_phys = pytest.mark.skipif(not (PHYS / "CARS_synthetic.npy").is_file(), reason="physical dataset not generated")
needs_legacy = pytest.mark.skipif(not (LEGACY / "CARS_synthetic.npy").is_file(), reason="legacy dataset missing")


@needs_phys
def test_get_dataset_physical_loads_extras_and_keeps_physical_units():
    ds = get_dataset(str(PHYS), scale_type="none", n_wl=200)
    n = len(ds)
    assert ds.epsilon.shape == (n,) and ds.scale.shape == (n,) and ds.nrb_amp.shape == (n, 200)
    assert 0.004 <= float(ds.epsilon.min()) and float(ds.epsilon.max()) <= 0.03
    assert float(ds.raman.max()) < 0.2  # physical units (~0.01-0.06), not stretched to 1
    assert float(ds.cars.max()) > 0.9  # raw intensity, not min-max scaled
    x, y = ds[0]
    assert x.shape == (200,) and y.shape == (200,)  # __getitem__ contract unchanged


@needs_legacy
def test_get_dataset_legacy_has_no_extras():
    ds = get_dataset(str(LEGACY), scale_type="minmax", n_wl=200)
    assert ds.epsilon is None and ds.scale is None and ds.nrb_amp is None
    assert abs(float(ds.raman.max()) - 1.0) < 1e-5  # minmax pipeline: GT scaled to 1


def test_build_config_physical_and_minmax_names(tmp_path):
    # v1 dataset with both v2 switches off -> same weight name as the first GPU run
    p = T.build_config("physical", "n0p001", 200, "_fwhm6-30ch", "supervised", 4, "taper", (0.004, 0.03), tmp_path, tmp_path / "sm",
                       scale_equivariant=False, fresh_noise=False)
    assert p["data_folder"].name == "data_synthetic_phys_eps0p004-0p03_n0p001_nwl200_fwhm6-30ch"
    assert p["ckpt_best"].name == "model_RamPINN_phys_eps0p004-0p03_n0p001_supervised_nwl200_fwhm6-30ch_kkpad4_best.pth"
    assert p["scale_type"] == "none"
    m = T.build_config("minmax", "eps0p02_n0p001", 200, "_fwhm6-30ch", "unsupervised", 1, "taper", (0.004, 0.03), tmp_path, tmp_path / "sm")
    assert m["data_folder"].name == "data_synthetic_eps0p02_n0p001_nwl200_fwhm6-30ch"
    assert m["ckpt_best"].name == "model_RamPINN_eps0p02_n0p001_unsupervised_nwl200_fwhm6-30ch_best.pth"
    assert m["scale_type"] == "minmax"
    # full folder names and the short form without 'n' resolve to the same noise level
    assert T.build_config("physical", "data_synthetic_phys_eps0p004-0p03_n0p002_nwl200_fwhm6-30ch", save_dir=tmp_path,
                          fresh_noise=False)["tag"] == "phys_eps0p004-0p03_n0p002"
    assert T.build_config("physical", "0p005", save_dir=tmp_path, fresh_noise=False)["tag"] == "phys_eps0p004-0p03_n0p005"
    # v1 datasets have no clean spectra: FRESH_NOISE=True must raise
    with pytest.raises(ValueError):
        T.build_config("physical", "n0p001", save_dir=tmp_path, fresh_noise=True)
    with pytest.raises(ValueError):
        T.build_config("physical", "eps0p02_n0p001", save_dir=tmp_path)
    with pytest.raises(ValueError):
        T.build_config("minmax", "n0p001", save_dir=tmp_path)
    with pytest.raises(ValueError):
        T.build_config("other", "n0p001", save_dir=tmp_path)


@needs_phys
def test_smoke_train_physical_pipeline(tmp_path):
    """Real dataset, model and loss: one epoch truncated to 24 batches; weights and metadata are written, metrics computable."""
    cfg = T.build_config("physical", "n0p001", 200, "_fwhm6-30ch", "supervised", 4, "taper", (0.004, 0.03), save_dir=tmp_path,
                         scale_equivariant=False, fresh_noise=False)
    ev = T.main(cfg, num_epochs=1, eval_every=1, max_train_batches=24)
    for k in ("mse", "pearson", "amp_log2", "amp_fit", "eps_fit", "eps_fit_gt", "nrb_rel"):
        assert k in ev
    assert np.isfinite(ev["mse"])
    assert cfg["ckpt_best"].is_file() and cfg["ckpt_latest"].is_file() and cfg["ckpt_infer"].is_file()
    state = torch.load(cfg["ckpt_infer"], map_location="cpu", weights_only=False)
    assert units_from_state_dict(state)["resonant_unit"] == pytest.approx(0.02, rel=1e-6)
    latest = torch.load(cfg["ckpt_latest"], map_location="cpu", weights_only=False)
    assert latest["pipeline"] == "physical" and latest["model_class"] == "RamPINNPhysical" and latest["scale_type"] == "none"
    assert latest["dataset_manifest"]["amplitude"]["amplitude_mode"] == "physical"
    assert latest["kk_pad_factor"] == 4


@needs_legacy
def test_smoke_train_minmax_pipeline_still_works(tmp_path):
    cfg = T.build_config("minmax", "eps0p02_n0p001", 200, "_fwhm6-30ch", "supervised", 4, "taper", (0.004, 0.03), save_dir=tmp_path)
    ev = T.main(cfg, num_epochs=1, eval_every=1, max_train_batches=8)
    assert "psnr" in ev and np.isfinite(ev["mse"])
    latest = torch.load(cfg["ckpt_latest"], map_location="cpu", weights_only=False)
    assert latest["pipeline"] == "minmax" and latest["model_class"] == "RamPINN"
    with pytest.raises(KeyError):
        units_from_state_dict(torch.load(cfg["ckpt_infer"], map_location="cpu", weights_only=False))
