# -*- coding: utf-8 -*-
"""noise_field3d: residual definition, split and guard band, contiguous windows, preservation of spatial correlation."""
from __future__ import annotations

import numpy as np
import pytest

import noise_field3d as nf
import physics3d as ph
from score_real_cube import gaussian_blur

S, H, W = 40, 192, 192


def _lag1(field: np.ndarray, axis: int) -> tuple[float, float]:
    """Lag-1 spatial autocorrelation of an (S,h,w) field along X / Y (per channel, averaged)."""
    v1, v2 = (field[:, :-1], field[:, 1:]) if axis == 1 else (field[:, :, :-1], field[:, :, 1:])
    a = v1.reshape(v1.shape[0], -1).astype(np.float64)
    b = v2.reshape(v2.shape[0], -1).astype(np.float64)
    a = a - a.mean(1, keepdims=True)
    b = b - b.mean(1, keepdims=True)
    return float(np.mean((a * b).mean(1) / np.sqrt((a ** 2).mean(1) * (b ** 2).mean(1))))


@pytest.fixture(scope="module")
def fake_cube():
    """Toy cube: smooth envelope x per-pixel brightness + spatially correlated noise (correlation length 1.5 px)."""
    rng = np.random.default_rng(3)
    ch = np.arange(S)
    env = 0.6 + 0.4 * np.exp(-0.5 * ((ch - 20) / 12.0) ** 2)
    bright = 0.8 + 0.2 * ph.smooth_field(rng, (H, W), 20.0)
    clean = env[:, None, None] * bright[None]
    noise = np.stack([gaussian_blur(rng.standard_normal((H, W)), 1.5) for _ in range(S)])
    noise = noise / noise.std() * 0.004
    cube = (clean + noise).astype(np.float32)
    far = np.zeros((H, W), bool)
    far[8:-8, 8:-8] = True
    bank = {"bank_mask": far & (np.indices((H, W))[1] < W // 2), "eval_mask": far & (np.indices((H, W))[1] >= W // 2),
            "meta": {"name": "fake"}}
    return cube, bank, far


def test_residual_field_matches_the_1d_definition(fake_cube):
    cube, _, _ = fake_cube
    r = nf.residual_field(cube, spatial_sigma=6.0)
    m = cube.astype(np.float64).mean(0)
    shape = cube / m[None]
    expect = (shape - np.stack([gaussian_blur(shape[k], 6.0) for k in range(S)])) * m[None]
    assert r.dtype == np.float32 and r.shape == cube.shape
    assert np.abs(r - expect).max() < 1e-5 * float(np.abs(expect).max())
    with pytest.raises(ValueError):
        nf.residual_field(np.zeros((S, H, W)))  # zero-mean pixels


def test_split_masks_are_disjoint_and_guarded(fake_cube):
    _, _, far = fake_cube
    m = nf.split_masks(far, block=48, guard=8)
    assert not (m["train"] & m["test"]).any() and not (m["train"] & m["eval"]).any() and not (m["test"] & m["eval"]).any()
    assert m["used"].sum() >= (m["train"] | m["test"]).sum()  # used is not eroded, so it covers more
    ys1, xs1 = np.nonzero(m["train"])
    ys2, xs2 = np.nonzero(m["test"])
    d2 = (ys1[:, None] - ys2[None, ::37]) ** 2 + (xs1[:, None] - xs2[None, ::37]) ** 2
    assert np.sqrt(d2.min()) >= 8.0  # regions separated by at least the guard width
    assert nf.split_masks(far, block=48, guard=0)["train"].sum() > m["train"].sum()


def test_field_source_preserves_the_spatial_correlation(fake_cube):
    """Contiguous windows keep the spatial correlation; per-pixel rows erase it."""
    cube, bank, far = fake_cube
    field = nf.residual_field(cube)
    out = nf.build_field_sources_from_field(field, far, name="fake", block=48, guard=8, verbose=False)
    src = out["train"]
    rng = np.random.default_rng(0)
    draws = np.stack([src.draw(16, rng, (1.0, 1.0)) for _ in range(24)])
    truth_x, truth_y = _lag1(field, 2), _lag1(field, 1)
    got_x = float(np.mean([_lag1(d, 2) for d in draws]))
    got_y = float(np.mean([_lag1(d, 1) for d in draws]))
    assert abs(got_x - truth_x) < 0.08 and abs(got_y - truth_y) < 0.08, (got_x, truth_x, got_y, truth_y)
    assert truth_x > 0.4  # the toy cube itself is spatially correlated
    # per-pixel rows from the same pixel pool: correlation destroyed
    rows = nf.residual_field(cube)[:, far].T
    rsrc = nf.BankRowSource(rows, name="fake", split="train")
    rdraw = np.stack([rsrc.draw(16, np.random.default_rng(1), (1.0, 1.0)) for _ in range(8)])
    assert abs(float(np.mean([_lag1(d, 2) for d in rdraw]))) < 0.08


def test_field_source_draws_real_windows_and_flips(fake_cube):
    cube, bank, far = fake_cube
    field = nf.residual_field(cube)
    out = nf.build_field_sources_from_field(field, far, name="fake", block=48, guard=8, verbose=False)
    src = out["train"]
    P = 16
    o = src.origins(P)
    assert o.shape[0] > 50 and o.shape[1] == 2
    for y0, x0 in o[:: max(1, o.shape[0] // 20)]:
        assert src.allowed[y0 : y0 + P, x0 : x0 + P].all()
    rng = np.random.default_rng(5)
    w = src.draw(P, rng, (1.0, 1.0))
    # a draw is a (mirrored) window of the field (times 1.0)
    hits = 0
    for y0, x0 in o:
        base = src.field[:, y0 : y0 + P, x0 : x0 + P]
        for v in (base, base[:, ::-1], base[:, :, ::-1], base[:, ::-1, ::-1]):
            if np.allclose(w, v, atol=1e-6):
                hits += 1
                break
    assert hits >= 1
    assert w.shape == (S, P, P) and w.dtype == np.float32 and w.flags["C_CONTIGUOUS"]
    # scale range applies; per-pixel scaling is refused
    a = np.max(np.abs(src.draw(P, np.random.default_rng(7), (3.0, 3.0)))) / np.max(np.abs(src.draw(P, np.random.default_rng(7), (1.0, 1.0))))
    assert abs(a - 3.0) < 1e-4
    with pytest.raises(ValueError):
        src.draw(P, rng, mode="pixel")
    with pytest.raises(ValueError):
        src.origins(10_000)  # window too large


def test_build_field_sources_from_a_cube_file(tmp_path, fake_cube):
    cube, bank, far = fake_cube
    p = tmp_path / "fake_cube.npy"
    np.save(p, np.moveaxis(cube, 0, -1))  # stored as (Y,X,S); load_cube_syx must transpose it back
    out = nf.build_field_sources(p, bank, n_wl=S, block=48, guard=8, verbose=False)
    assert out["train"].n_wl == S and out["test"].n_wl == S
    assert not (out["train"].allowed & out["test"].allowed).any()
    assert out["meta"]["kind"] == "empirical_field" and out["meta"]["outliers_excluded_px"] >= 0
    assert out["meta"]["split_block_px"] == 48 and out["meta"]["name"] == "fake"
    # channel offset removed: per-channel mean of the training region ~ 0
    assert np.abs(out["field"][:, out["train"].allowed].mean(axis=1)).max() < 1e-6
    with pytest.raises(ValueError):
        nf.build_field_sources(p, {**bank, "bank_mask": np.zeros((4, 4), bool), "eval_mask": np.zeros((4, 4), bool)}, n_wl=S, verbose=False)


def test_exclude_mask_for_scoring(fake_cube):
    _, bank, far = fake_cube
    used = nf.split_masks(far, block=48, guard=8)["used"]
    m = nf.exclude_mask_for_scoring(bank, used)
    assert m.shape == far.shape and m.sum() >= bank["bank_mask"].sum() and m.sum() >= used.sum()
    assert np.array_equal(nf.exclude_mask_for_scoring(bank, None), bank["bank_mask"])
