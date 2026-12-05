# -*- coding: utf-8 -*-
"""networks3d / losses3d: shapes, per-pixel sqrt(k) equivariance, translation equivariance, rebuild, bitwise equality with the 1D loss."""
from __future__ import annotations

import numpy as np
import pytest
import torch

import losses3d as ls
import networks3d as nt
import physics3d as ph
from physical_model import RamPINNPhysical
from pi_losses import physical_loss

S, P = 64, 16


@pytest.fixture(scope="module")
def net():
    torch.manual_seed(0)
    return nt.RamPINN3D(S, base_channels=8).eval()


@pytest.fixture(scope="module")
def batch(toy_settings):
    ps = [ph.synthesize_patch(i, toy_settings) for i in range(2)]
    x = torch.from_numpy(np.stack([q["cars_clean"] for q in ps]))
    y = torch.from_numpy(np.stack([q["raman"] for q in ps]))
    return x, y


def test_shapes_and_positivity(net, batch):
    x, _ = batch
    with torch.no_grad():
        r, a = net(x)
        r2, a2 = net(torch.rand(1, S, 12, 20) + 0.5)  # non-patch, non-power-of-two size
    assert r.shape == (2, S, P, P) and a.shape == (2, S, P, P)
    assert r2.shape == (1, S, 12, 20) and a2.shape == (1, S, 12, 20)
    assert torch.all(r > 0) and torch.all(a >= float(net.nrb_floor))
    with pytest.raises(ValueError):
        net(torch.rand(4, S))  # 1D input rejected


def test_per_pixel_sqrt_k_equivariance(net, batch):
    x, _ = batch
    k = torch.rand(2, 1, P, P) * 4 + 0.1  # a different factor per pixel
    with torch.no_grad():
        r, a = net(x)
        rk, ak = net(x * k)
    assert torch.allclose(rk, r * k.sqrt(), rtol=1e-4, atol=1e-8)
    assert torch.allclose(ak, a * k.sqrt(), rtol=1e-4, atol=1e-8)


def test_translation_equivariance_in_the_interior(net, batch):
    x, _ = batch
    with torch.no_grad():
        r, _ = net(x)
        rs, _ = net(torch.roll(x, shifts=(3, -2), dims=(2, 3)))
    back = torch.roll(rs, shifts=(-3, 2), dims=(2, 3))
    inner = (slice(None), slice(None), slice(5, 11), slice(5, 11))
    assert torch.allclose(back[inner], r[inner], rtol=1e-4, atol=1e-7)


def test_interp_spectral_is_identity_on_spatial_dims():
    t = torch.rand(1, 3, 10, 5, 7)
    assert torch.equal(nt.interp_spectral(t, 10), t)
    u = nt.interp_spectral(t, 20)
    assert u.shape == (1, 3, 20, 5, 7)
    # spatial size unchanged; spectral interpolation equals 1D linear interpolation
    ref = torch.nn.functional.interpolate(t[0, :, :, 2, 3][None], size=20, mode="linear", align_corners=False)[0]
    assert torch.allclose(u[0, :, :, 2, 3], ref, atol=1e-6)


def test_receptive_radius_and_param_count():
    assert nt.RamPINN3D.spatial_receptive_radius() == 10
    n = nt.count_parameters(nt.RamPINN3D(200, base_channels=32))
    assert 4_000_000 < n < 5_000_000, n
    with pytest.raises(ValueError):
        nt.RamPINN3D(200, base_channels=7)


def test_rebuild_from_state_dict_and_refuse_1d_weights(net):
    st = net.state_dict()
    m, info = nt.model_from_state_dict(st, S)
    m.load_state_dict(st, strict=True)
    assert info["base_channels"] == 8 and info["scale_equivariant"] and info["pipeline"] == "physical3d"
    st1d = RamPINNPhysical(S, scale_equivariant=True).state_dict()
    with pytest.raises(KeyError):
        nt.model_from_state_dict(st1d, S)
    with pytest.raises(RuntimeError):
        nt.RamPINN3D(S, base_channels=8).load_state_dict(st1d, strict=True)
    # non-equivariant weights have no input_scale_floor
    st_ne = nt.RamPINN3D(S, base_channels=8, scale_equivariant=False).state_dict()
    assert "input_scale_floor" not in st_ne and not nt.model_from_state_dict(st_ne, S)[1]["scale_equivariant"]


def test_loss_equals_1d_physical_loss_on_flattened_pixels(net, batch):
    x, y = batch
    net.train()
    r, a = net(x)
    lam = {"mse": 10.0, "kk": 1.0, "nrb": 10.0}
    L3, c3 = ls.physical_loss_3d(y, r, a, x, lam, resonant_unit=float(net.resonant_unit), return_components=True)
    f = ls.flatten_pixels
    L1, c1 = physical_loss(f(y), f(r), f(a), f(x), lam, resonant_unit=float(net.resonant_unit), return_components=True)
    assert float(L3) == float(L1) and c3 == c1
    L3.backward()
    assert net.out_res.weight.grad is not None and net.out_nrb.weight.grad is not None
    assert torch.isfinite(net.enc1.spec.weight.grad).all()
    net.eval()
    assert torch.equal(ls.unflatten_pixels(f(x), x.shape), x)
    assert f(x)[P + 3].equal(x[0, :, 1, 3])  # pixel i = b*H*W + y*W + x
