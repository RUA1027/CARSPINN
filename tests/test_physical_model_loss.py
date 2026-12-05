# -*- coding: utf-8 -*-
"""RamPINNPhysical, physical_loss and the physical metrics."""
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
from networks import RamPINN  # noqa: E402
from physical_model import NRB_FLOOR, RESONANT_UNIT, RamPINNPhysical, units_from_state_dict  # noqa: E402
from pi_losses import composite_loss, physical_loss  # noqa: E402
from utils import amplitude_log2_ratio, integral_physical, linearity_fit, mse_physical, pearson_physical  # noqa: E402

S = 200


@pytest.fixture
def gt_batch():
    """8 noise-free physical spectra: x, r_GT, A_GT."""
    saved = (dg.WAVE_POINTS, dg.LINEWIDTH_MODE, dg.LINEWIDTH_FWHM_CH, dg.N_PEAKS_RANGE, dg.AMPLITUDE_MODE,
             dg.EPSILON_RANGE, dg.SCALE_RANGE, dg.INTENSITY_SCALE)
    # at least one peak per spectrum (loss tests need a non-zero GT)
    dg.set_wave_points(S); dg.set_linewidth("channels", (6.0, 30.0), n_peaks=(1, 6)); dg.set_amplitude("physical", (0.004, 0.03), (0.85, 1.25), 2.0)
    np.random.seed(21)
    b = dg.generate_batch_physical(8, degree=7, noise_std=0.0, wave_points=S)
    dg.set_wave_points(saved[0]); dg.set_linewidth(saved[1], saved[2], n_peaks=saved[3]); dg.set_amplitude(saved[4], saved[5], saved[6], saved[7])
    f = lambda k: torch.tensor(b[k], dtype=torch.float32)
    return f("cars"), f("raman"), f("nrb_amplitude"), torch.tensor(b["epsilon"], dtype=torch.float32)


# ---------------- model ----------------
def test_model_outputs_positive_correct_shape_and_scale():
    torch.manual_seed(0)
    m = RamPINNPhysical(S).eval()
    x = torch.rand(4, S) + 0.3
    with torch.no_grad():
        r, a = m(x)
    assert r.shape == (4, S) and a.shape == (4, S)
    assert torch.all(r > 0) and torch.all(a >= NRB_FLOOR)
    # initial scale: Raman output ~ label magnitude (~0.01), NRB amplitude ~0.5-1
    assert 1e-3 < r.mean().item() < 0.1 and 0.3 < a.mean().item() < 2.0


def test_model_parameters_match_rampinn_and_buffers_are_saved():
    m, ref = RamPINNPhysical(S), RamPINN(S)
    assert [n for n, _ in m.named_parameters()] == [n for n, _ in ref.named_parameters()]
    sd = m.state_dict()
    # buffers are float32, compare approximately
    assert units_from_state_dict(sd) == pytest.approx({"resonant_unit": RESONANT_UNIT, "nrb_unit": 1.0, "nrb_floor": NRB_FLOOR}, rel=1e-6)
    # min-max weights lack the buffers -> strict loading must fail
    with pytest.raises(RuntimeError):
        RamPINNPhysical(S).load_state_dict(ref.state_dict(), strict=True)
    with pytest.raises(KeyError):
        units_from_state_dict(ref.state_dict())


def test_model_state_dict_roundtrip_is_deterministic():
    torch.manual_seed(1)
    m1 = RamPINNPhysical(S, resonant_unit=0.05).eval()
    m2 = RamPINNPhysical(S).eval()
    m2.load_state_dict(m1.state_dict())
    assert float(m2.resonant_unit) == pytest.approx(0.05, rel=1e-6)  # units travel with the weights
    x = torch.rand(2, S)
    with torch.no_grad():
        assert all(torch.equal(p, q) for p, q in zip(m1(x), m2(x)))


# ---------------- loss ----------------
def test_physical_loss_is_zero_data_and_small_kk_at_ground_truth(gt_batch):
    x, r, a, _ = gt_batch
    total, comp = physical_loss(r, r, a, x, {"mse": 1, "kk": 1, "nrb": 1}, resonant_unit=RESONANT_UNIT, return_components=True)
    assert comp["mse"] == 0.0
    assert comp["kk"] < 0.15  # only window-truncation error remains (GT and H[z] are the same quantity)
    assert comp["nrb"] < 1e-3  # the true amplitude is smooth
    assert torch.isfinite(total)


def test_physical_loss_units_and_lambdas(gt_batch):
    x, r, a, _ = gt_batch
    off = r + RESONANT_UNIT  # off by one unit everywhere -> data term exactly 1
    _, comp = physical_loss(r, off, a, x, {}, resonant_unit=RESONANT_UNIT, return_components=True)
    assert abs(comp["mse"] - 1.0) < 1e-5
    t1 = physical_loss(r, off, a, x, {"mse": 1.0, "kk": 0.0, "nrb": 0.0}, resonant_unit=RESONANT_UNIT)
    t2 = physical_loss(r, off, a, x, {"mse": 2.0, "kk": 0.0, "nrb": 0.0}, resonant_unit=RESONANT_UNIT)
    assert torch.isclose(t2, 2 * t1)


def test_physical_loss_gradients_reach_both_heads(gt_batch):
    x, r, a, _ = gt_batch
    y_res = (r * 0.5).clone().requires_grad_(True)
    y_nrb = (a * 1.05).clone().requires_grad_(True)
    physical_loss(r, y_res, y_nrb, x, {"mse": 10, "kk": 1, "nrb": 10}, resonant_unit=RESONANT_UNIT).backward()
    assert y_res.grad is not None and y_res.grad.abs().sum() > 0
    assert y_nrb.grad is not None and y_nrb.grad.abs().sum() > 0


def test_physical_loss_rejects_nonpositive_nrb(gt_batch):
    x, r, a, _ = gt_batch
    bad = a.clone(); bad[0, 0] = 0.0
    with pytest.raises(ValueError):
        physical_loss(r, r, bad, x, {}, resonant_unit=RESONANT_UNIT)


def test_official_composite_loss_untouched():
    """Default call of the official loss matches its original formula bit-for-bit (regression guard)."""
    torch.manual_seed(3)
    yr, ys, yn, xc = (torch.rand(3, S) for _ in range(4))
    lam = {"mse": 10.0, "kk": 1.0, "nrb": 10.0}
    from pi_losses import hilbert_transform
    ref = (lam["mse"] * torch.mean((ys - yr) ** 2) + lam["kk"] * torch.mean((ys - hilbert_transform(xc - yn)) ** 2)
           + lam["nrb"] * (torch.mean((yn[:, 1:] - yn[:, :-1]) ** 2) + torch.mean((yn[:, 2:] - 2 * yn[:, 1:-1] + yn[:, :-2]) ** 2)))
    assert torch.equal(composite_loss(yr, ys, yn, xc, lam), ref)


# ---------------- metrics ----------------
def test_metrics_identity_and_scaling(gt_batch):
    _, r, _, eps = gt_batch
    assert mse_physical(r, r).item() == 0.0
    assert abs(pearson_physical(r, r).item() - 1.0) < 1e-5
    assert amplitude_log2_ratio(r, r).item() == 0.0
    assert abs(amplitude_log2_ratio(2 * r, r).item() - 1.0) < 1e-5  # doubled amplitude -> log2 ratio = 1
    fit = linearity_fit(integral_physical(r), integral_physical(r))
    assert abs(fit["slope"] - 1) < 1e-6 and abs(fit["intercept"]) < 1e-6 and abs(fit["r2"] - 1) < 1e-9
    # concentration ladder: int r_GT strongly correlated with eps (s and line shape add scatter)
    assert linearity_fit(eps, integral_physical(r))["slope"] > 0


def test_physical_loss_relative_kk_is_bounded_when_target_is_garbage(gt_batch):
    """With A off by 20% the relative KK term is O(1) while the absolute one is O(100); with correct A they differ by a constant."""
    x, r, a, _ = gt_batch
    bad_a = a * 1.2
    _, rel = physical_loss(r, r * 0 + 0.014, bad_a, x, {}, resonant_unit=RESONANT_UNIT, return_components=True)
    _, absl = physical_loss(r, r * 0 + 0.014, bad_a, x, {}, resonant_unit=RESONANT_UNIT, kk_relative=False, return_components=True)
    assert rel["kk"] < 2.0 and absl["kk"] > 20.0 and absl["kk"] > 10 * rel["kk"]
    _, rel_ok = physical_loss(r, r, a, x, {}, resonant_unit=RESONANT_UNIT, return_components=True)
    _, abs_ok = physical_loss(r, r, a, x, {}, resonant_unit=RESONANT_UNIT, kk_relative=False, return_components=True)
    assert 0.2 < rel_ok["kk"] / abs_ok["kk"] < 1.0  # O(1) constant after convergence


def test_physical_loss_relative_kk_gradient_reaches_both_heads(gt_batch):
    x, r, a, _ = gt_batch
    y_res = (r * 0.5).clone().requires_grad_(True)
    y_nrb = (a * 1.1).clone().requires_grad_(True)
    physical_loss(r, y_res, y_nrb, x, {"mse": 0.0, "kk": 1.0, "nrb": 0.0}, resonant_unit=RESONANT_UNIT).backward()
    assert y_res.grad.abs().sum() > 0 and y_nrb.grad.abs().sum() > 0
