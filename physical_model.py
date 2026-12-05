# -*- coding: utf-8 -*-
"""RamPINNPhysical: RamPINN subclass for the physical-amplitude pipeline.

Same parameters as the official RamPINN (networks.py is untouched); only the output activations change:
  * Raman head:  r_hat = softplus(.) * RESONANT_UNIT            (non-negative, unbounded, physical units)
  * NRB head:    A_hat = softplus(.) * NRB_UNIT + NRB_FLOOR      (NRB field amplitude, strictly positive)
The units are stored as buffers, so a checkpoint carries them and cannot be mixed up with min-max checkpoints.

Optional scale-equivariant wrapper (scale_equivariant=True):
  m = mean(x) per spectrum, the backbone sees x/m, both outputs are multiplied back by sqrt(m).
  Hence F(k*x) = sqrt(k) * F(x) holds exactly, independent of BatchNorm statistics.
  The extra buffer `input_scale_floor` marks an equivariant checkpoint (used by model_from_state_dict).
"""
from __future__ import annotations

import torch
import torch.nn.functional as F

from networks import RamPINN

RESONANT_UNIT = 0.02  # output scale of the Raman head (typical label range 0.009-0.054)
NRB_UNIT = 1.0  # output scale of the NRB amplitude head (typical amplitude 0.5-1.2)
NRB_FLOOR = 1e-3  # lower bound of the NRB amplitude, avoids division by zero in x/A
INPUT_SCALE_FLOOR = 1e-6  # lower bound of m = mean(x) in the equivariant wrapper


class RamPINNPhysical(RamPINN):
    """RamPINN with physical-unit output heads (and optional scale equivariance)."""

    def __init__(
        self,
        input_len: int,
        resonant_unit: float = RESONANT_UNIT,
        nrb_unit: float = NRB_UNIT,
        nrb_floor: float = NRB_FLOOR,
        scale_equivariant: bool = False,
    ):
        super().__init__(input_len)
        if resonant_unit <= 0 or nrb_unit <= 0 or nrb_floor < 0:
            raise ValueError(f"bad units: resonant_unit={resonant_unit}, nrb_unit={nrb_unit}, nrb_floor={nrb_floor}")
        self.register_buffer("resonant_unit", torch.tensor(float(resonant_unit)))
        self.register_buffer("nrb_unit", torch.tensor(float(nrb_unit)))
        self.register_buffer("nrb_floor", torch.tensor(float(nrb_floor)))
        # Registered only when enabled, so equivariant and non-equivariant checkpoints cannot be loaded into each other.
        self.scale_equivariant = bool(scale_equivariant)
        if self.scale_equivariant:
            self.register_buffer("input_scale_floor", torch.tensor(INPUT_SCALE_FLOOR))

    def forward(self, x: torch.Tensor, custom_output_dim: bool = False) -> tuple[torch.Tensor, torch.Tensor]:
        """Same as RamPINN.forward except for the output activations (and the optional x/m, *sqrt(m) wrapper)."""
        root_m = None
        if self.scale_equivariant:
            m = x.mean(dim=-1, keepdim=True).clamp_min(self.input_scale_floor)  # (B, 1)
            x = x / m
            root_m = torch.sqrt(m)
        x = x.unsqueeze(1)  # (B, 1, T)

        e1 = self.enc1(x)
        e2 = self.enc2(self.pool(e1))
        e3 = self.enc3(self.pool(e2))
        e4 = self.enc4(self.pool(e3))

        b = self.bottleneck(self.pool(e4))

        d1r = self.up_res1(torch.cat([F.interpolate(b, size=e4.shape[-1], mode="linear"), e4], dim=1))
        d2r = self.up_res2(torch.cat([F.interpolate(d1r, size=e3.shape[-1], mode="linear"), e3], dim=1))
        d3r = self.up_res3(torch.cat([F.interpolate(d2r, size=e2.shape[-1], mode="linear"), e2], dim=1))
        d4r = self.up_res4(torch.cat([F.interpolate(d3r, size=e1.shape[-1], mode="linear"), e1], dim=1))
        out_res = F.softplus(self.out_res(d4r)).squeeze(1) * self.resonant_unit

        d1n = self.up_nrb1(torch.cat([F.interpolate(b, size=e4.shape[-1], mode="linear"), e4], dim=1))
        d2n = self.up_nrb2(torch.cat([F.interpolate(d1n, size=e3.shape[-1], mode="linear"), e3], dim=1))
        d3n = self.up_nrb3(torch.cat([F.interpolate(d2n, size=e2.shape[-1], mode="linear"), e2], dim=1))
        d4n = self.up_nrb4(torch.cat([F.interpolate(d3n, size=e1.shape[-1], mode="linear"), e1], dim=1))
        out_nrb = F.softplus(self.out_nrb(d4n)).squeeze(1) * self.nrb_unit + self.nrb_floor

        temp_len = self.orig_len if not custom_output_dim else x.shape[-1]
        out_res = F.interpolate(out_res.unsqueeze(1), size=temp_len, mode="linear", align_corners=False).squeeze(1)
        out_nrb = F.interpolate(out_nrb.unsqueeze(1), size=temp_len, mode="linear", align_corners=False).squeeze(1)
        if root_m is not None:
            # Both outputs are field amplitudes: scaling the intensity by k scales them by sqrt(k).
            out_res = out_res * root_m
            out_nrb = out_nrb * root_m
        return out_res, out_nrb


def units_from_state_dict(state: dict) -> dict:
    """Read the output units from a RamPINNPhysical state_dict (KeyError if it is not one)."""
    keys = ("resonant_unit", "nrb_unit", "nrb_floor")
    missing = [k for k in keys if k not in state]
    if missing:
        raise KeyError(f"not a RamPINNPhysical checkpoint: missing buffers {missing}")
    return {k: float(state[k]) for k in keys}


def model_from_state_dict(state: dict, input_len: int):
    """Rebuild the right model class from a state_dict (weights are NOT loaded yet).

    Unit buffers present -> RamPINNPhysical (plus `input_scale_floor` -> scale-equivariant); otherwise official RamPINN.
    Returns (model, info) with info = {"pipeline": "physical"|"minmax", "scale_equivariant": bool, "units": dict|None}.
    """
    try:
        units = units_from_state_dict(state)
    except KeyError:
        return RamPINN(int(input_len)), {"pipeline": "minmax", "scale_equivariant": False, "units": None}
    eq = "input_scale_floor" in state
    model = RamPINNPhysical(int(input_len), resonant_unit=units["resonant_unit"], nrb_unit=units["nrb_unit"],
                            nrb_floor=units["nrb_floor"], scale_equivariant=eq)
    return model, {"pipeline": "physical", "scale_equivariant": eq, "units": units}
