# -*- coding: utf-8 -*-
"""physics3d: per-pixel physics identical to 1D, unchanged marginals, determinism, noise-bank sampling."""
from __future__ import annotations

import numpy as np
import pytest

import data_generation as dg
import physics3d as ph


def test_patch_is_deterministic_and_seed_dependent(toy_settings):
    a, b, c = ph.synthesize_patch(7, toy_settings), ph.synthesize_patch(7, toy_settings), ph.synthesize_patch(8, toy_settings)
    for k in ("cars_clean", "raman", "nrb_amp", "eps", "scale", "label"):
        assert np.array_equal(a[k], b[k]), k
    assert not np.array_equal(a["cars_clean"], c["cars_clean"])
    assert a["cars_clean"].shape == (toy_settings.n_wl, toy_settings.patch, toy_settings.patch)
    assert a["cars_clean"].dtype == np.float32 and a["label"].dtype == np.int8


def test_global_numpy_rng_is_not_disturbed(toy_settings):
    np.random.seed(11)
    before = np.random.rand(3)
    np.random.seed(11)
    ph.synthesize_patch(3, toy_settings)
    ph.sample_material(99, toy_settings.n_wl)
    after = np.random.rand(3)
    assert np.array_equal(before, after)


def test_material_matches_1d_random_chi3_under_same_seed(toy_settings):
    """sample_material equals the 1D random_chi3 -> build_chi3 -> apply_instrument_response bit-for-bit."""
    S = toy_settings.n_wl
    nu = dg.frequency_axis(S)
    m = ph.sample_material(4242, S)
    state = np.random.get_state()
    np.random.seed(4242 % (2**32 - 1))
    params = dg.random_chi3(S)
    chi = dg.apply_instrument_response(dg.build_chi3(params, nu=nu))
    np.random.set_state(state)
    assert np.array_equal(m["chi3"], chi) and m["n_peaks"] == params.shape[0]
    assert np.isclose(np.abs(m["chi3"]).max(), 1.0)


def test_interior_pixels_follow_the_1d_physics(toy_settings):
    """Interior pixels (one-hot alpha) follow the 1D get_spectrum formulas for I, r and A."""
    K = dg.INTENSITY_SCALE
    checked = 0
    for seed in range(6):
        p = ph.synthesize_patch(seed, toy_settings)
        alpha = p["_alpha"]
        ys, xs = np.nonzero(alpha.max(axis=0) == 1)
        for y, x in list(zip(ys, xs))[:: max(1, ys.size // 5)]:
            k = int(p["label"][y, x])
            e, s = float(p["_eps_k"][k, y, x]), float(p["scale"][y, x])
            amp = np.sqrt(s * K / 2)
            chi, E = p["_materials"][k]["chi3"], p["_envelope"]
            assert np.allclose(p["cars_clean"][:, y, x], np.abs(amp * (E + e * chi)) ** 2, rtol=1e-5, atol=1e-6)
            assert np.allclose(p["raman"][:, y, x], 2 * amp * e * chi.imag, rtol=1e-5, atol=1e-8)
            assert np.allclose(p["nrb_amp"][:, y, x], amp * E, rtol=1e-6)
            assert np.isclose(p["eps"][y, x], e, rtol=1e-6)
            checked += 1
    assert checked > 20


def test_marginal_distributions_match_the_1d_ranges(toy_settings):
    """Interior eps marginal is logU(EPSILON_RANGE), s is U(SCALE_RANGE) (quantile error < 0.05)."""
    ps = [ph.synthesize_patch(i, toy_settings) for i in range(150)]
    eps = np.concatenate([q["eps"][q["_alpha"].max(axis=0) == 1].ravel() for q in ps])
    lo, hi = np.log(dg.EPSILON_RANGE)
    assert eps.min() >= dg.EPSILON_RANGE[0] - 1e-9 and eps.max() <= dg.EPSILON_RANGE[1] + 1e-9
    u = (np.log(eps) - lo) / (hi - lo)
    q = np.quantile(u, [0.1, 0.3, 0.5, 0.7, 0.9])
    assert np.all(np.abs(q - np.array([0.1, 0.3, 0.5, 0.7, 0.9])) < 0.05), q
    s = np.concatenate([q_["scale"].ravel() for q_ in ps])
    s_lo, s_hi = dg.SCALE_RANGE
    assert s.min() >= s_lo - 1e-6 and s.max() <= s_hi + 1e-6
    qs = (np.quantile(s, [0.1, 0.5, 0.9]) - s_lo) / (s_hi - s_lo)
    assert np.all(np.abs(qs - np.array([0.1, 0.5, 0.9])) < 0.05), qs
    # all material counts and envelope families occur; limited boundary share
    assert {q_["meta"]["n_materials"] for q_ in ps} == {1, 2, 3}
    assert {q_["meta"]["envelope_family"] for q_ in ps} == set(dg.ENVELOPE_FAMILIES)
    bf = np.array([q_["meta"]["boundary_fraction"] for q_ in ps])
    assert bf.mean() < 0.25 and bf.max() < 0.6
    for q_ in ps:
        assert np.allclose(q_["_alpha"].sum(axis=0), 1.0)
        assert 1 <= min(q_["meta"]["n_peaks"]) and max(q_["meta"]["n_peaks"]) <= dg.N_PEAKS_RANGE[1]


def test_smooth_field_is_unit_variance_and_normal_cdf_is_accurate():
    rng = np.random.default_rng(0)
    f = np.stack([ph.smooth_field(rng, (24, 24), L) for L in (2.0, 5.0, 12.0) for _ in range(60)])
    assert abs(f.mean()) < 0.05 and abs(f.std() - 1.0) < 0.06
    x = np.linspace(-4, 4, 201)
    import math

    exact = np.array([0.5 * (1 + math.erf(v / math.sqrt(2))) for v in x])
    assert np.abs(ph.normal_cdf(x) - exact).max() < 2e-7


def test_add_bank_noise_draws_bank_rows_times_a_scalar(toy_settings, toy_bank):
    p = ph.synthesize_patch(1, toy_settings)
    bank = toy_bank["test"]
    rng = np.random.default_rng(5)
    x, info = ph.add_bank_noise(p["cars_clean"], bank, rng, (0.5, 1.5), "patch", return_info=True)
    noise = (x - p["cars_clean"]).astype(np.float64)
    assert x.dtype == np.float32 and x.shape == p["cars_clean"].shape
    assert 0.5 <= info["scale"] <= 1.5 and info["rms"] > 0
    # per-pixel noise = a bank row x one patch-level scalar (float32 tolerance 2e-6)
    for y, xk in ((0, 0), (3, 9), (15, 15)):
        n = noise[:, y, xk]
        hit = np.where(np.all(np.abs(bank.astype(np.float64) * float(info["scale"]) - n[None, :]) < 2e-6, axis=1))[0]
        assert hit.size == 1, hit
    # pixel mode: scalar differs per pixel
    x2, info2 = ph.add_bank_noise(p["cars_clean"], bank, np.random.default_rng(5), (0.5, 1.5), "pixel", return_info=True)
    assert info2["scale"].shape == (toy_settings.patch, toy_settings.patch) and np.ptp(info2["scale"]) > 0
    with pytest.raises(ValueError):
        ph.add_bank_noise(p["cars_clean"], bank[:, :10], rng)
    with pytest.raises(ValueError):
        ph.add_bank_noise(p["cars_clean"], bank, rng, mode="row")


def test_dataset_tag_format(toy_settings):
    assert ph.dataset_tag("cells", 1000, toy_settings) == "phys3d_eps0p002-0p03_pk1-6_nfield-cells_p16_tr1k"
    assert ph.dataset_tag("cells", 250, ph.PatchSettings()) == "phys3d_eps0p002-0p03_pk1-6_nfield-cells_p32_tr250"
    # the two noise modes have different tags
    assert ph.dataset_tag("cells", 2000, None, noise_mode="rows") == "phys3d_eps0p002-0p03_pk1-6_nbank-cells_p32_tr2k"
    with pytest.raises(ValueError):
        ph.dataset_tag("cells", 100, None, noise_mode="white")
