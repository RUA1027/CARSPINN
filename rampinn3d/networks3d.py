# -*- coding: utf-8 -*-
"""RamPINN3D: the official 1D RamPINN U-Net (networks.py) lifted layer by layer to a (2+1)D spatial-spectral network.

    official 1D                                  3D (this file)
    input (B,S) -> (B,1,S)                       input (B,S,H,W) -> (B,1,S,H,W)
    ConvBlock1D: Conv1d(k=5)->BN->ReLU           ConvBlock2p1D: spectral Conv3d(5,1,1)->BN->ReLU -> spatial Conv3d(1,3,3)->BN->ReLU
    AvgPool1d(2) along the spectrum              AvgPool3d((2,1,1)): spectral pooling only, full spatial resolution kept
    SelfAttention1D                              SpectralSelfAttention: same attention per pixel (no spatial attention)
    UpBlock1D                                    UpBlock2p1D: spectral x2 upsampling -> ConvBlock2p1D
    channels 64/128/256/512                      base_channels * (1/2/4/8), default base 32 (~4.3M parameters)
    softplus heads + sqrt(m) equivariance        same, with m = per-pixel spectral mean (B,1,H,W)

Spatial receptive field: 10 spatial 3x3 convolutions (4 encoder + 2 bottleneck + 4 decoder) -> radius 10 px.
Tiled inference with >= 10 px margins reproduces a whole-image forward pass exactly (eval-mode BN is affine).

Buffers: resonant_unit / nrb_unit / nrb_floor (as in 1D), input_scale_floor (equivariance marker),
arch_base_channels (3D marker, used to rebuild the model). A 1D checkpoint cannot be strict-loaded into this class.
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

import _paths  # noqa: F401
from physical_model import INPUT_SCALE_FLOOR, NRB_FLOOR, NRB_UNIT, RESONANT_UNIT  # same units as 1D

DEFAULT_BASE_CHANNELS = 32
SPECTRAL_KERNEL = 5
SPATIAL_KERNEL = 3


class ConvBlock2p1D(nn.Module):
    """(2+1)D version of the official ConvBlock1D(k=5): spectral conv + spatial conv, each followed by BN + ReLU."""

    def __init__(self, in_channels: int, out_channels: int):
        super().__init__()
        self.spec = nn.Conv3d(in_channels, out_channels, kernel_size=(SPECTRAL_KERNEL, 1, 1),
                              padding=(SPECTRAL_KERNEL // 2, 0, 0), bias=False)
        self.bn_spec = nn.BatchNorm3d(out_channels)
        # replicate padding: no artificial zero step at patch / tile edges
        self.spat = nn.Conv3d(out_channels, out_channels, kernel_size=(1, SPATIAL_KERNEL, SPATIAL_KERNEL),
                              padding=(0, SPATIAL_KERNEL // 2, SPATIAL_KERNEL // 2), bias=False, padding_mode="replicate")
        self.bn_spat = nn.BatchNorm3d(out_channels)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = F.relu(self.bn_spec(self.spec(x)), inplace=True)
        return F.relu(self.bn_spat(self.spat(x)), inplace=True)


def interp_spectral(x: torch.Tensor, size: int) -> torch.Tensor:
    """Linear interpolation of (B,C,T,H,W) along the spectral axis to `size` (spatial size unchanged)."""
    if int(x.shape[2]) == int(size):
        return x
    return F.interpolate(x, size=(int(size), int(x.shape[3]), int(x.shape[4])), mode="trilinear", align_corners=False)


class UpBlock2p1D(nn.Module):
    """Spectral x2 upsampling followed by a (2+1)D block (official UpBlock1D)."""

    def __init__(self, in_channels: int, out_channels: int):
        super().__init__()
        self.block = ConvBlock2p1D(in_channels, out_channels)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = interp_spectral(x, 2 * int(x.shape[2]))
        return self.block(x)


class SpectralSelfAttention(nn.Module):
    """Official SelfAttention1D applied per pixel over its spectral positions (T, C); pixels do not interact."""

    def __init__(self, dim: int):
        super().__init__()
        self.q = nn.Linear(dim, dim)
        self.k = nn.Linear(dim, dim)
        self.v = nn.Linear(dim, dim)
        self.scale = dim**-0.5

    def forward(self, x: torch.Tensor) -> torch.Tensor:  # (B, C, T, H, W)
        B, C, T, H, W = x.shape
        t = x.permute(0, 3, 4, 2, 1).reshape(B * H * W, T, C)  # one length-T sequence per pixel
        Q, K, V = self.q(t), self.k(t), self.v(t)
        attn = torch.softmax(Q @ K.transpose(-2, -1) * self.scale, dim=-1)
        out = attn @ V  # (BHW, T, C)
        return out.reshape(B, H, W, T, C).permute(0, 4, 3, 1, 2)


class RamPINN3D(nn.Module):
    """(2+1)D RamPINN: input (B,S,H,W) raw CARS intensity, outputs (r_hat, A_hat), each (B,S,H,W) in physical units."""

    def __init__(
        self,
        input_len: int,
        base_channels: int = DEFAULT_BASE_CHANNELS,
        resonant_unit: float = RESONANT_UNIT,
        nrb_unit: float = NRB_UNIT,
        nrb_floor: float = NRB_FLOOR,
        scale_equivariant: bool = True,
    ):
        super().__init__()
        c = int(base_channels)
        if c < 2 or c % 2:
            raise ValueError(f"base_channels must be an even integer >= 2, got {base_channels}")
        if resonant_unit <= 0 or nrb_unit <= 0 or nrb_floor < 0:
            raise ValueError(f"bad units: resonant_unit={resonant_unit}, nrb_unit={nrb_unit}, nrb_floor={nrb_floor}")
        self.orig_len = int(input_len)
        self.base_channels = c

        self.enc1 = ConvBlock2p1D(1, c)
        self.enc2 = ConvBlock2p1D(c, 2 * c)
        self.enc3 = ConvBlock2p1D(2 * c, 4 * c)
        self.enc4 = ConvBlock2p1D(4 * c, 8 * c)
        self.pool = nn.AvgPool3d((2, 1, 1))
        self.bottleneck = nn.Sequential(ConvBlock2p1D(8 * c, 8 * c), SpectralSelfAttention(8 * c), ConvBlock2p1D(8 * c, 8 * c))

        self.up_res1 = UpBlock2p1D(8 * c + 8 * c, 4 * c)
        self.up_res2 = UpBlock2p1D(4 * c + 4 * c, 2 * c)
        self.up_res3 = UpBlock2p1D(2 * c + 2 * c, c)
        self.up_res4 = UpBlock2p1D(c + c, c // 2)
        self.out_res = nn.Conv3d(c // 2, 1, kernel_size=1)

        self.up_nrb1 = UpBlock2p1D(8 * c + 8 * c, 4 * c)
        self.up_nrb2 = UpBlock2p1D(4 * c + 4 * c, 2 * c)
        self.up_nrb3 = UpBlock2p1D(2 * c + 2 * c, c)
        self.up_nrb4 = UpBlock2p1D(c + c, c // 2)
        self.out_nrb = nn.Conv3d(c // 2, 1, kernel_size=1)

        self.register_buffer("resonant_unit", torch.tensor(float(resonant_unit)))
        self.register_buffer("nrb_unit", torch.tensor(float(nrb_unit)))
        self.register_buffer("nrb_floor", torch.tensor(float(nrb_floor)))
        self.register_buffer("arch_base_channels", torch.tensor(int(c)))
        self.scale_equivariant = bool(scale_equivariant)
        if self.scale_equivariant:
            self.register_buffer("input_scale_floor", torch.tensor(INPUT_SCALE_FLOOR))

    @staticmethod
    def spatial_receptive_radius() -> int:
        """Spatial receptive radius (px) = number of 3x3 spatial convolutions on the input-to-output path."""
        return 10 * (SPATIAL_KERNEL // 2)

    def _decode(self, ups, out_conv, b, e1, e2, e3, e4):
        d1 = ups[0](torch.cat([interp_spectral(b, e4.shape[2]), e4], dim=1))
        d2 = ups[1](torch.cat([interp_spectral(d1, e3.shape[2]), e3], dim=1))
        d3 = ups[2](torch.cat([interp_spectral(d2, e2.shape[2]), e2], dim=1))
        d4 = ups[3](torch.cat([interp_spectral(d3, e1.shape[2]), e1], dim=1))
        return out_conv(d4)  # (B,1,~2S,H,W), interpolated back to S like the official model

    def forward(self, x: torch.Tensor, custom_output_dim: bool = False) -> tuple[torch.Tensor, torch.Tensor]:
        if x.dim() != 4:
            raise ValueError(f"RamPINN3D expects (B, S, H, W), got {tuple(x.shape)}")
        root_m = None
        if self.scale_equivariant:
            # one scalar m per pixel (spectral mean): exact per-pixel sqrt(k) equivariance
            m = x.mean(dim=1, keepdim=True).clamp_min(self.input_scale_floor)  # (B,1,H,W)
            x = x / m
            root_m = torch.sqrt(m)
        x = x.unsqueeze(1)  # (B,1,S,H,W)

        e1 = self.enc1(x)
        e2 = self.enc2(self.pool(e1))
        e3 = self.enc3(self.pool(e2))
        e4 = self.enc4(self.pool(e3))
        b = self.bottleneck(self.pool(e4))

        out_res = F.softplus(self._decode((self.up_res1, self.up_res2, self.up_res3, self.up_res4), self.out_res, b, e1, e2, e3, e4)) * self.resonant_unit
        out_nrb = F.softplus(self._decode((self.up_nrb1, self.up_nrb2, self.up_nrb3, self.up_nrb4), self.out_nrb, b, e1, e2, e3, e4)) * self.nrb_unit + self.nrb_floor

        temp_len = self.orig_len if not custom_output_dim else int(x.shape[2])
        out_res = interp_spectral(out_res, temp_len).squeeze(1)  # (B,S,H,W)
        out_nrb = interp_spectral(out_nrb, temp_len).squeeze(1)
        if root_m is not None:
            out_res = out_res * root_m
            out_nrb = out_nrb * root_m
        return out_res, out_nrb


def count_parameters(model: nn.Module) -> int:
    return int(sum(p.numel() for p in model.parameters()))


# Activations kept for backward ~= ACT_ELEMENTS_COEFF * batch * base_channels * n_wl * patch^2 elements
# (counted block by block: encoder 16 + bottleneck ~6 + two decoder heads 40 each).
# Reference: batch 8 / base 32 / S 200 / P 32 in bf16 -> estimate 10.7 GB, measured peak ~9.5 GB (fits a 24 GB RTX 4090).
ACT_ELEMENTS_COEFF = 102


def estimate_activation_gb(batch: int, base_channels: int, n_wl: int, patch: int, bytes_per_elem: int = 2) -> float:
    """Rough training activation memory (GB). bytes_per_elem: 2 with AMP (bf16/fp16), 4 without."""
    n = ACT_ELEMENTS_COEFF * int(batch) * int(base_channels) * int(n_wl) * int(patch) ** 2
    return float(n * int(bytes_per_elem) / 1e9)


def suggest_memory_fix(batch: int, base_channels: int, n_wl: int, patch: int, budget_gb: float, bytes_per_elem: int = 2) -> str:
    """A few (batch, base_channels) combinations that fit into budget_gb."""
    opts = []
    for b in (batch, batch // 2, batch // 4, 2, 1):
        for c in (base_channels, 24, 16):
            if b < 1 or c < 2 or c % 2:
                continue
            gb = estimate_activation_gb(b, c, n_wl, patch, bytes_per_elem)
            if gb <= 0.75 * float(budget_gb) and (b, c) != (batch, base_channels):
                opts.append((gb, b, c))
    opts = sorted({(round(g, 1), b, c) for g, b, c in opts}, key=lambda t: (-t[1], -t[2]))[:4]
    return "; ".join(f"BATCH_SIZE={b}, BASE_CHANNELS={c} (~{g:.1f} GB)" for g, b, c in opts) or "BATCH_SIZE=1, BASE_CHANNELS=16"


def model_from_state_dict(state: dict, input_len: int) -> tuple[RamPINN3D, dict]:
    """Rebuild RamPINN3D from a state_dict (weights not loaded yet). Raises if it is not a 3D checkpoint."""
    if "arch_base_channels" not in state:
        raise KeyError("not a RamPINN3D checkpoint: missing buffer 'arch_base_channels' (a 1D RamPINN weight? use physical_model.model_from_state_dict)")
    keys = ("resonant_unit", "nrb_unit", "nrb_floor")
    missing = [k for k in keys if k not in state]
    if missing:
        raise KeyError(f"RamPINN3D checkpoint missing unit buffers {missing}")
    units = {k: float(state[k]) for k in keys}
    eq = "input_scale_floor" in state
    model = RamPINN3D(int(input_len), base_channels=int(state["arch_base_channels"]), resonant_unit=units["resonant_unit"],
                      nrb_unit=units["nrb_unit"], nrb_floor=units["nrb_floor"], scale_equivariant=eq)
    return model, {"pipeline": "physical3d", "scale_equivariant": eq, "units": units, "base_channels": int(state["arch_base_channels"])}
