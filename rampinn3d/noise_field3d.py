# -*- coding: utf-8 -*-
"""2-D sampling of real noise for the 3D model.

The 1D noise bank stores one residual row per background pixel, so drawing rows independently per pixel gives
spatially white noise. Real cells.tif noise is strongly spatially correlated (lag-1 ACF of the far-background
residual: +0.67 along X, +0.48 along Y; +0.81 / +0.82 on the band-averaged map). Training on spatially white noise
would teach the network that neighbourhood averaging removes noise, which does not hold on real data.

Therefore noise is taken as contiguous P x P windows of the real residual field
    resid = (x/m - gaussian_spatial(x/m, sigma=6)) * m      (same definition as real_noise_bank)
computed from cells.tif on the fly; the far-background mask is read from the 1D noise bank npz.

Split (coarse 96-px blocks + 8-px guard band between classes):
    cls = ((ty // 96) + 2 * (tx // 96)) % 4      0,1 -> training windows, 2 -> test windows, 3 -> real-data scoring only
Training windows may overlap (only ~17 independent 32x32 blocks); random mirror flips add variety.
No 90-degree rotations: the noise is anisotropic (fixed scan direction).
Pixels to exclude when scoring real data = 1D bank pixels | 3D used region (exclude_mask_for_scoring).
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

import _paths  # noqa: F401
import data_generation as dg
from score_real_cube import erode, gaussian_blur, load_cube_syx

SPLIT_BLOCK = 96  # coarse split block size (px)
SPLIT_GUARD = 8  # guard band between classes (px); the spatial noise ACF is ~0.09 at lag 5
SPATIAL_SIGMA = 6.0  # local-trend scale, same as real_noise_bank
OUTLIER_FACTOR = 5.0  # same as real_noise_bank: pixels with rms > factor * median are excluded
CLASS_TRAIN, CLASS_TEST, CLASS_EVAL = (0, 1), (2,), (3,)


def residual_field(cube_syx: np.ndarray, spatial_sigma: float = SPATIAL_SIGMA) -> np.ndarray:
    """(S,Y,X) -> residual field (S,Y,X) float32, identical to the residual in real_noise_bank.extract_noise_bank."""
    cube = np.asarray(cube_syx, dtype=np.float64)
    if cube.ndim != 3:
        raise ValueError(f"cube must be (S,Y,X), got {cube.shape}")
    m = cube.mean(axis=0)
    if np.any(m <= 0):
        raise ValueError("cube has non-positive mean intensity pixels; subtract offsets / check the input")
    shape = cube / m[None]
    trend = np.stack([gaussian_blur(shape[k], float(spatial_sigma)) for k in range(cube.shape[0])])
    return ((shape - trend) * m[None]).astype(np.float32)


def split_masks(far: np.ndarray, block: int = SPLIT_BLOCK, guard: int = SPLIT_GUARD) -> dict:
    """far (Y,X) -> disjoint "train" / "test" / "eval" masks separated by `guard` px, plus the "used" region."""
    far = np.asarray(far, dtype=bool)
    ty, tx = np.indices(far.shape)
    cls = ((ty // int(block)) + 2 * (tx // int(block))) % 4
    raw = {"train": np.isin(cls, CLASS_TRAIN), "test": np.isin(cls, CLASS_TEST), "eval": np.isin(cls, CLASS_EVAL)}
    # Erode the class regions (not `far`, which is already away from cells and the border), then intersect.
    out = {k: (far & (erode(v, int(guard)) if guard else v)) for k, v in raw.items()}
    # used: whole 3D train + test regions (un-eroded, conservative), excluded from real-data scoring
    out["used"] = far & (raw["train"] | raw["test"])
    out["tile_class"] = cls.astype(np.int8)
    return out


def _window_origins(allowed: np.ndarray, patch: int) -> np.ndarray:
    """All (y0, x0) with allowed[y0:y0+P, x0:x0+P] entirely True (integral image, O(HW))."""
    P = int(patch)
    a = np.asarray(allowed, dtype=np.int32)
    if min(a.shape) < P:
        return np.empty((0, 2), np.int32)
    I = np.pad(np.cumsum(np.cumsum(a, axis=0), axis=1), ((1, 0), (1, 0)))
    s = I[P:, P:] - I[:-P, P:] - I[P:, :-P] + I[:-P, :-P]
    ys, xs = np.nonzero(s == P * P)
    return np.stack([ys, xs], axis=1).astype(np.int32)


class FieldWindowSource:
    """Noise source returning contiguous P x P windows of the real residual field (default)."""

    kind = "empirical_field"

    def __init__(self, field: np.ndarray, allowed: np.ndarray, *, name: str, split: str, flips: bool = True):
        self.field = np.ascontiguousarray(np.asarray(field, dtype=np.float32))
        self.allowed = np.asarray(allowed, dtype=bool)
        if self.allowed.shape != self.field.shape[1:]:
            raise ValueError(f"allowed {self.allowed.shape} != field spatial shape {self.field.shape[1:]}")
        self.name, self.split, self.flips = str(name), str(split), bool(flips)
        self._origins: dict[int, np.ndarray] = {}

    @property
    def n_wl(self) -> int:
        return int(self.field.shape[0])

    def origins(self, patch: int) -> np.ndarray:
        p = int(patch)
        if p not in self._origins:
            o = _window_origins(self.allowed, p)
            if o.shape[0] == 0:
                raise ValueError(f"no {p}x{p} window fits inside the '{self.split}' region "
                                 f"({int(self.allowed.sum())} px): lower PATCH or SPLIT_GUARD, or raise SPLIT_BLOCK")
            self._origins[p] = o
        return self._origins[p]

    def draw(self, patch: int, rng: np.random.Generator, scale_range=None, mode: str = "patch") -> np.ndarray:
        """(S,P,P) float32 noise: random window x random mirror flip x a ~ U(scale_range)."""
        if mode != "patch":
            raise ValueError(f"field windows only support per-patch scaling (got mode={mode!r}): "
                             "per-pixel scaling would destroy the measured spatial correlation")
        o = self.origins(patch)
        y0, x0 = o[int(rng.integers(o.shape[0]))]
        w = self.field[:, y0 : y0 + int(patch), x0 : x0 + int(patch)]
        if self.flips:
            # mirror flips only (no 90-degree rotation: X / Y correlations differ)
            if rng.integers(2):
                w = w[:, ::-1, :]
            if rng.integers(2):
                w = w[:, :, ::-1]
        lo, hi = (float(v) for v in (dg.NOISE_BANK_SCALE_RANGE if scale_range is None else scale_range))
        return np.ascontiguousarray(w * np.float32(rng.uniform(lo, hi)))

    def meta(self) -> dict:
        return {"kind": self.kind, "name": self.name, "split": self.split, "pixels": int(self.allowed.sum()),
                "independent_blocks_approx": int(self.allowed.sum()) // 1024, "flips": self.flips}


class BankRowSource:
    """Independent 1D bank rows per pixel (spatially white noise). Kept as a control."""

    kind = "empirical_bank_rows"

    def __init__(self, rows: np.ndarray, *, name: str, split: str):
        self.rows = np.ascontiguousarray(np.asarray(rows, dtype=np.float32))
        if self.rows.ndim != 2:
            raise ValueError(f"bank rows must be (N,S), got {self.rows.shape}")
        self.name, self.split = str(name), str(split)

    @property
    def n_wl(self) -> int:
        return int(self.rows.shape[1])

    def draw(self, patch: int, rng: np.random.Generator, scale_range=None, mode: str = "patch") -> np.ndarray:
        P = int(patch)
        S = self.n_wl
        idx = rng.integers(0, self.rows.shape[0], size=P * P)
        w = self.rows[idx].T.reshape(S, P, P)
        lo, hi = (float(v) for v in (dg.NOISE_BANK_SCALE_RANGE if scale_range is None else scale_range))
        if mode == "patch":
            return np.ascontiguousarray(w * np.float32(rng.uniform(lo, hi)))
        if mode == "pixel":
            return np.ascontiguousarray(w * rng.uniform(lo, hi, size=(P, P)).astype(np.float32)[None])
        raise ValueError(f"noise scale mode must be 'patch' or 'pixel', got {mode!r}")

    def meta(self) -> dict:
        return {"kind": self.kind, "name": self.name, "split": self.split, "rows": int(self.rows.shape[0])}


def build_field_sources_from_field(
    field: np.ndarray,
    far: np.ndarray,
    *,
    name: str,
    block: int = SPLIT_BLOCK,
    guard: int = SPLIT_GUARD,
    outlier_factor: float = OUTLIER_FACTOR,
    flips: bool = True,
    verbose: bool = True,
) -> dict:
    """Residual field + far-background mask -> {"train", "test": FieldWindowSource, "masks", "meta", "field"}."""
    field = np.asarray(field, dtype=np.float32)
    far = np.asarray(far, dtype=bool)
    if far.shape != field.shape[1:]:
        raise ValueError(f"far mask {far.shape} does not match the field {field.shape[1:]}")
    masks = split_masks(far, block, guard)
    # A systematic per-channel offset is not noise: subtract the training-region mean (as in real_noise_bank).
    offset = field[:, masks["train"]].mean(axis=1) if masks["train"].any() else np.zeros(field.shape[0], np.float32)
    field = field - offset[:, None, None].astype(np.float32)
    # Outlier pixels (rms > outlier_factor * median over far background) never enter a window.
    rms = np.sqrt((field.astype(np.float64) ** 2).mean(axis=0))
    thr = float(outlier_factor) * float(np.median(rms[far]))
    ok = rms <= thr
    n_out = int((far & ~ok).sum())
    src = {s: FieldWindowSource(field, masks[s] & ok, name=str(name), split=s, flips=flips) for s in ("train", "test")}
    meta = {
        "kind": "empirical_field", "name": str(name),
        "split_block_px": int(block), "split_guard_px": int(guard),
        "split_rule": f"((ty//{block}) + 2*(tx//{block})) % 4: 0,1 = train windows, 2 = test windows, 3 = scoring only",
        "outliers_excluded_px": n_out, "outlier_factor": float(outlier_factor),
        "channel_offset_removed_rms": float(np.sqrt((offset.astype(np.float64) ** 2).mean())),
        "train": src["train"].meta(), "test": src["test"].meta(),
        "eval_only_px": int((masks["eval"] & ok).sum()),
        "residual": "(x/m - gaussian_spatial(x/m, sigma)) * m, m = per-pixel spectral mean (same as real_noise_bank)",
        "units": "raw CARS intensity (additive noise, same units as the network input)",
    }
    if verbose:
        print(f"[noise field] train {src['train'].meta()['pixels']} px "
              f"(~{src['train'].meta()['independent_blocks_approx']} independent 32x32 blocks), "
              f"test {src['test'].meta()['pixels']} px, scoring-only {meta['eval_only_px']} px, outliers {n_out} px", flush=True)
    return {"train": src["train"], "test": src["test"], "masks": masks, "meta": meta, "field": field}


def build_field_sources(
    cube_path: str | Path,
    bank: dict,
    *,
    n_wl: int,
    block: int = SPLIT_BLOCK,
    guard: int = SPLIT_GUARD,
    spatial_sigma: float = SPATIAL_SIGMA,
    outlier_factor: float = OUTLIER_FACTOR,
    flips: bool = True,
    verbose: bool = True,
) -> dict:
    """cells.tif + the 1D noise-bank masks -> noise sources (residual field computed on the fly, ~3 s)."""
    cube = load_cube_syx(cube_path, n_wl=int(n_wl))
    if cube.shape[0] != int(n_wl):
        raise ValueError(f"cube spectral length {cube.shape[0]} != n_wl {n_wl}")
    far = np.asarray(bank["bank_mask"], dtype=bool) | np.asarray(bank["eval_mask"], dtype=bool)
    if far.shape != cube.shape[1:]:
        raise ValueError(f"bank masks {far.shape} do not match cube {cube.shape[1:]}: the bank came from another cube")
    if verbose:
        print(f"[noise field] {cube_path}", flush=True)
    out = build_field_sources_from_field(residual_field(cube, spatial_sigma), far, name=bank["meta"]["name"],
                                         block=block, guard=guard, outlier_factor=outlier_factor, flips=flips, verbose=verbose)
    out["meta"].update({"cube": str(cube_path), "spatial_sigma_px": float(spatial_sigma)})
    return out


def exclude_mask_for_scoring(bank: dict, used_3d: np.ndarray | None = None) -> np.ndarray:
    """Pixels to exclude when scoring real data: 1D noise-bank pixels | region used by the 3D noise windows."""
    m = np.asarray(bank["bank_mask"], dtype=bool).copy()
    if used_3d is not None:
        m |= np.asarray(used_3d, dtype=bool)
    return m
