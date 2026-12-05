# -*- coding: utf-8 -*-
"""3D loss: flatten (B,S,H,W) to (B*H*W, S) and call the 1D pi_losses.physical_loss directly.

All three terms of physical_loss are defined per spectrum, so averaging over the pixels of a patch gives exactly the
1D value on the same pixels. There is no spatial loss term; spatial information enters only through the network.
"""
from __future__ import annotations

import torch

import _paths  # noqa: F401
from pi_losses import physical_loss


def flatten_pixels(t: torch.Tensor) -> torch.Tensor:
    """(B,S,H,W) -> (B*H*W, S); pixel i = b*H*W + y*W + x, spectrum last (same layout as 1D (N,S))."""
    if t.dim() == 2:
        return t
    if t.dim() != 4:
        raise ValueError(f"expected (B,S,H,W) or (N,S), got {tuple(t.shape)}")
    B, S, H, W = t.shape
    return t.permute(0, 2, 3, 1).reshape(B * H * W, S)


def unflatten_pixels(t: torch.Tensor, shape: tuple[int, int, int, int]) -> torch.Tensor:
    """Inverse of flatten_pixels: (B*H*W, S) -> (B,S,H,W)."""
    B, S, H, W = (int(v) for v in shape)
    return t.reshape(B, H, W, S).permute(0, 3, 1, 2)


def physical_loss_3d(
    y_raman: torch.Tensor,
    y_res: torch.Tensor,
    y_nrb_amp: torch.Tensor,
    x_cars: torch.Tensor,
    lambdas: dict[str, float],
    *,
    resonant_unit: float,
    nrb_unit: float = 1.0,
    kk_pad_factor: int = 4,
    kk_pad_mode: str = "taper",
    kk_relative: bool = True,
    return_components: bool = False,
):
    """Same arguments as pi_losses.physical_loss, with (B,S,H,W) tensors."""
    return physical_loss(
        flatten_pixels(y_raman), flatten_pixels(y_res), flatten_pixels(y_nrb_amp), flatten_pixels(x_cars), lambdas,
        resonant_unit=float(resonant_unit), nrb_unit=float(nrb_unit), kk_pad_factor=int(kk_pad_factor),
        kk_pad_mode=str(kk_pad_mode), kk_relative=bool(kk_relative), return_components=return_components,
    )
