# -*- coding: utf-8 -*-
"""dataset3d: fresh / fixed noise, nested seeds, preload equivalence, noise-bank lookup."""
from __future__ import annotations

import numpy as np
import pytest
import torch
from torch.utils.data import DataLoader

import dataset3d as ds
import physics3d as ph


def test_fresh_noise_changes_and_fixed_noise_is_reproducible(toy_settings, toy_bank):
    tr = ds.PatchDataset(ds.train_seeds(3), settings=toy_settings, bank=toy_bank["train"], fresh=True, verbose=False)
    te = ds.PatchDataset(ds.test_seeds(2), settings=toy_settings, bank=toy_bank["test"], fresh=False, noise_seed=9,
                         noise_scale_range=(1.0, 1.0), verbose=False)
    x1, y1 = tr[0]
    x2, y2 = tr[0]
    assert torch.equal(y1, y2) and not torch.equal(x1, x2)  # same GT, new noise on every access
    assert x1.shape == (toy_settings.n_wl, toy_settings.patch, toy_settings.patch) and x1.dtype == torch.float32
    assert torch.equal(te[1][0], te[1][0])
    te2 = ds.PatchDataset(ds.test_seeds(2), settings=toy_settings, bank=toy_bank["test"], fresh=False, noise_seed=9,
                          noise_scale_range=(1.0, 1.0), verbose=False)
    assert torch.equal(te[1][0], te2[1][0])  # same realisation after rebuilding
    # torch.manual_seed makes fresh noise reproducible
    torch.manual_seed(0)
    a = tr[1][0]
    torch.manual_seed(0)
    b = tr[1][0]
    assert torch.equal(a, b)
    assert tr.fresh_noise and not te.fresh_noise
    with pytest.raises(ValueError):
        ds.PatchDataset(ds.test_seeds(2), settings=toy_settings, bank=toy_bank["test"], fresh=False, verbose=False)


def test_seeds_are_nested_and_disjoint(toy_settings):
    assert np.array_equal(ds.train_seeds(5), ds.train_seeds(10)[:5])
    assert not set(ds.train_seeds(10_000)).intersection(set(ds.test_seeds(1000)))
    small = ds.PatchDataset(ds.train_seeds(3), settings=toy_settings, verbose=False)
    big = ds.PatchDataset(ds.train_seeds(6), settings=toy_settings, verbose=False)
    assert np.array_equal(small.cars_clean, big.cars_clean[:3]) and np.array_equal(small.raman, big.raman[:3])
    with pytest.raises(ValueError):
        ds.PatchDataset([1, 1], settings=toy_settings, verbose=False)


def test_preload_false_matches_preload_true(toy_settings, toy_bank):
    a = ds.PatchDataset(ds.test_seeds(3), settings=toy_settings, bank=toy_bank["test"], fresh=False, noise_seed=1, preload=True, verbose=False)
    b = ds.PatchDataset(ds.test_seeds(3), settings=toy_settings, bank=toy_bank["test"], fresh=False, noise_seed=1, preload=False, verbose=False)
    assert a.noise.kind == "empirical_bank_rows"  # bank= is wrapped as BankRowSource
    assert b.cars_clean is None
    for i in range(3):
        assert torch.equal(a[i][0], b[i][0]) and torch.equal(a[i][1], b[i][1])
        assert np.array_equal(a.eps[i], b.eps[i]) and np.array_equal(a.label[i], b.label[i])


def test_make_datasets_and_dataloader(toy_settings, toy_bank):
    tr, te = ds.make_datasets(6, 4, toy_bank, settings=toy_settings, verbose=False)
    assert len(tr) == 6 and len(te) == 4
    xb, yb = next(iter(DataLoader(tr, batch_size=4, shuffle=True)))
    assert xb.shape == (4, toy_settings.n_wl, toy_settings.patch, toy_settings.patch) and yb.shape == xb.shape
    assert te.noise_scale_range == (1.0, 1.0) and tr.noise_scale_range == (0.5, 1.5)
    assert tr.nrb_amp is None and te.nrb_amp is not None  # the training set does not store the NRB GT
    man = ds.dataset_manifest(6, 4, toy_bank, toy_bank["path"], toy_settings)
    assert man["tag"] == ph.dataset_tag("toy", 6, toy_settings, noise_mode="rows") and man["noise_model"]["kind"] == "empirical_bank"
    assert man["noise_model"]["noise_mode"] == "rows"
    assert man["settings"]["pixel_physics_from_1d"]["amplitude"]["amplitude_mode"] == "physical"


def test_build_noise_sources_modes(toy_bank, tmp_path):
    src = ds.build_noise_sources(toy_bank, mode="rows", verbose=False)
    assert src["train"].kind == "empirical_bank_rows" and src["meta"]["kind"] == "empirical_bank_rows"
    with pytest.raises(FileNotFoundError):  # field mode without a cube raises (no silent fallback)
        ds.build_noise_sources(toy_bank, mode="field", cube_path=tmp_path / "nope.tif", verbose=False)
    with pytest.raises(ValueError):
        ds.build_noise_sources(toy_bank, mode="shuffle", verbose=False)


def test_find_and_load_bank(tmp_path, toy_bank):
    assert ds.find_noise_bank(tmp_path, "toy", toy_bank["path"]) == toy_bank["path"]
    (tmp_path / "all real data").mkdir()
    dst = tmp_path / "all real data" / "noise_bank_toy.npz"
    dst.write_bytes(toy_bank["path"].read_bytes())
    assert ds.find_noise_bank(tmp_path, "toy") == dst
    b = ds.load_bank(dst)
    assert b["train"].dtype == np.float32 and b["meta"]["name"] == "toy"
    with pytest.raises(FileNotFoundError):
        ds.find_noise_bank(tmp_path, "nothere")
