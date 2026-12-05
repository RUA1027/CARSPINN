# -*- coding: utf-8 -*-
"""Shared fixtures for the rampinn3d tests: small scale (P=16, S=64, base=8) + a toy noise bank; runs on CPU in under a minute.

Run (from the repo root)::  pytest rampinn3d/tests -q
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

R3D = Path(__file__).resolve().parents[1]
for _p in (str(R3D.parent), str(R3D)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import physics3d as ph  # noqa: E402
from real_noise_bank import save_noise_bank  # noqa: E402

TOY_S, TOY_P, TOY_BASE = 64, 16, 8


@pytest.fixture(scope="session")
def toy_settings() -> ph.PatchSettings:
    return ph.PatchSettings(patch=TOY_P, n_wl=TOY_S)


@pytest.fixture(scope="session")
def toy_bank(tmp_path_factory) -> dict:
    """Toy noise bank (white noise sigma=0.002, same magnitude as the real bank) in the real_noise_bank npz format."""
    rng = np.random.default_rng(123)
    bank = {
        "train": (rng.standard_normal((400, TOY_S)) * 0.002).astype(np.float32),
        "test": (rng.standard_normal((150, TOY_S)) * 0.002).astype(np.float32),
        "bank_mask": np.zeros((8, 8), bool),
        "eval_mask": np.zeros((8, 8), bool),
        "tile_class": np.zeros((8, 8), np.int8),
        "meta": {"name": "toy", "kind": "toy white noise", "band": {"lo": 26, "hi": 35, "peak": 30, "fwhm": 8}},
    }
    path = save_noise_bank(tmp_path_factory.mktemp("bank") / "noise_bank_toy.npz", bank)
    bank["path"] = path
    return bank


@pytest.fixture(scope="session")
def toy_ref(tmp_path_factory) -> Path:
    ref = 0.5 + 0.5 * np.exp(-0.5 * ((np.arange(TOY_S) - 30) / 25.0) ** 2)
    p = tmp_path_factory.mktemp("ref") / "toy_ref.npy"
    np.save(p, ref)
    return p
