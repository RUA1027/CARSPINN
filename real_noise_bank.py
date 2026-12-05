# -*- coding: utf-8 -*-
"""Empirical noise bank: additive noise samples taken from background pixels of a real CARS cube.

Training draws fresh noise rows from this bank instead of a parametric noise model.
Steps:
  1. KK+PEC reference -> cell / background masks; the background is eroded by `margin` px and the image border removed.
  2. Residual = (x/m - spatial_gaussian(x/m, sigma)) * m, m = per-pixel spectral mean (removes brightness and slow trends).
  3. Pixels are split by tile class (ty//tile + 2*(tx//tile)) % 4: 0,1 -> train bank, 2 -> test bank,
     3 -> reserved for real-data scoring only (score_real_cube excludes bank pixels via `bank_mask`).
  4. Per-channel offset removed; rows with rms > outlier_factor * median are dropped.

Usage (from the repo root)::

    python real_noise_bank.py --cube "all real data/user_real_data/cell_data/cells.tif" \\
        --nrb-ref "all real data/cell_examples/nrb_ref.npy" --name cells \\
        --out "all real data/noise_bank_cells.npz"
"""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import numpy as np

from estimate_real_stats import load_ref
from score_real_cube import cell_background_masks, detect_band, erode, gaussian_blur, kk_pec_reference, load_cube_syx

BANK_KEYS = ("train", "test", "bank_mask", "eval_mask", "tile_class", "meta")


def extract_noise_bank(
    cube_syx: np.ndarray,
    nrb_ref: np.ndarray,
    *,
    name: str = "cells",
    margin: int = 12,
    spatial_sigma: float = 6.0,
    tile: int = 32,
    border: int = 12,
    outlier_factor: float = 5.0,
    ref_cube: np.ndarray | None = None,
) -> dict:
    """Return {train (N1,S), test (N2,S), bank_mask (Y,X), eval_mask (Y,X), tile_class (Y,X), meta}."""
    if not re.fullmatch(r"[a-z0-9]+", name):
        raise ValueError(f"bank name must be lowercase letters/digits (it goes into folder names), got {name!r}")
    cube = np.asarray(cube_syx, dtype=np.float64)
    s, h, w = cube.shape
    ref = kk_pec_reference(cube.astype(np.float32), nrb_ref) if ref_cube is None else ref_cube
    band = detect_band(ref)
    cell, bg = cell_background_masks(ref[band["lo"]:band["hi"]].mean(axis=0))
    far = erode(bg, int(margin))
    far[:border, :] = far[-border:, :] = False
    far[:, :border] = far[:, -border:] = False

    m = cube.mean(axis=0)
    if np.any(m <= 0):
        raise ValueError("cube has non-positive mean intensity pixels; subtract offsets / check the input")
    shape = cube / m[None]
    trend = np.stack([gaussian_blur(shape[k], float(spatial_sigma)) for k in range(s)])
    resid = (shape - trend) * m[None]  # absolute units; brightness and slow spatial trend removed

    ty, tx = np.indices((h, w))
    tile_class = ((ty // int(tile)) + 2 * (tx // int(tile))) % 4
    train_mask = far & (tile_class <= 1)
    test_mask = far & (tile_class == 2)
    eval_mask = far & (tile_class == 3)

    def rows(mask):
        return resid[:, mask].T.astype(np.float64)

    train, test = rows(train_mask), rows(test_mask)
    if train.shape[0] < 100 or test.shape[0] < 20:
        raise ValueError(f"too few background pixels for a noise bank (train {train.shape[0]}, test {test.shape[0]}); "
                         "reduce margin / tile or check the masks")
    offset = train.mean(axis=0)  # systematic per-channel offset is not noise
    train, test = train - offset, test - offset

    def drop_outliers(a):
        r = np.sqrt((a ** 2).mean(axis=1))
        keep = r <= float(outlier_factor) * np.median(r)
        return a[keep], int((~keep).sum())

    train, n_drop_tr = drop_outliers(train)
    test, n_drop_te = drop_outliers(test)
    rms = lambda a: float(np.sqrt((a ** 2).mean()))
    z = train - train.mean(axis=1, keepdims=True)
    a0 = (z * z).mean()
    acf = {f"lag{k}": float((z[:, :-k] * z[:, k:]).mean() / a0) for k in (1, 3, 6, 10, 20)}
    meta = {
        "name": name,
        "kind": "empirical noise bank (real background residuals)",
        "cube_shape_syx": [int(s), int(h), int(w)],
        "band": {k: int(v) for k, v in band.items()},
        "margin_px": int(margin),
        "border_px": int(border),
        "spatial_sigma_px": float(spatial_sigma),
        "tile_px": int(tile),
        "tile_classes": "(ty//tile + 2*(tx//tile)) % 4: 0,1 = train bank, 2 = test bank, 3 = eval only (never in a bank)",
        "n_train": int(train.shape[0]),
        "n_test": int(test.shape[0]),
        "n_eval_pixels": int(eval_mask.sum()),
        "outliers_dropped": {"train": n_drop_tr, "test": n_drop_te, "factor_of_median_rms": float(outlier_factor)},
        "rms_per_channel": {"train": rms(train), "test": rms(test)},
        "channel_offset_removed_rms": rms(offset),
        "spectral_acf_train": acf,
        "units": "raw CARS intensity (additive noise, same units as the network input)",
        "residual": "(x/m - gaussian_spatial(x/m, sigma)) * m, m = per-pixel spectral mean",
    }
    return {"train": train.astype(np.float32), "test": test.astype(np.float32), "bank_mask": train_mask | test_mask,
            "eval_mask": eval_mask, "tile_class": tile_class.astype(np.int8), "meta": meta}


def save_noise_bank(path: str | Path, bank: dict) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, train=bank["train"], test=bank["test"], bank_mask=bank["bank_mask"], eval_mask=bank["eval_mask"],
                        tile_class=bank["tile_class"], meta=np.array(json.dumps(bank["meta"], ensure_ascii=False)))
    return path


def load_noise_bank(path: str | Path) -> dict:
    with np.load(Path(path), allow_pickle=False) as z:
        missing = [k for k in BANK_KEYS if k not in z.files]
        if missing:
            raise ValueError(f"{path} is not a noise bank (missing {missing})")
        out = {k: z[k] for k in BANK_KEYS if k != "meta"}
        out["meta"] = json.loads(str(z["meta"]))
    return out


def main(argv: list[str] | None = None) -> dict:
    ap = argparse.ArgumentParser(description="Extract an empirical noise bank from the background of a real CARS cube.")
    ap.add_argument("--cube", required=True, help="real CARS cube (.tif/.npy), spectral axis of length len(nrb_ref)")
    ap.add_argument("--nrb-ref", required=True, help="NRB reference spectrum (.npy/.txt), only used to find cell/background masks")
    ap.add_argument("--out", required=True, help="output .npz")
    ap.add_argument("--name", default="cells", help="short lowercase name; appears in dataset folder / weight names as _nbank-{name}")
    ap.add_argument("--margin", type=int, default=12, help="erode the background mask by this many pixels (stay away from cells)")
    ap.add_argument("--spatial-sigma", type=float, default=6.0, help="spatial Gaussian sigma (px) of the local trend removed")
    ap.add_argument("--tile", type=int, default=32, help="tile size (px) for the train / test / eval split")
    args = ap.parse_args(argv)
    ref_spec = load_ref(Path(args.nrb_ref))
    cube = load_cube_syx(args.cube, n_wl=ref_spec.size)
    print(f"cube {cube.shape}; computing KK+PEC reference for the masks ...")
    bank = extract_noise_bank(cube, ref_spec, name=args.name, margin=args.margin, spatial_sigma=args.spatial_sigma, tile=args.tile)
    out = save_noise_bank(args.out, bank)
    print(json.dumps(bank["meta"], indent=2, ensure_ascii=False))
    print("wrote", out)
    return bank


if __name__ == "__main__":
    main()
