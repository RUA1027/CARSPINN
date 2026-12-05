# -*- coding: utf-8 -*-
"""Tiled RamPINN3D inference on a real cube (cells.tif) -> TIF -> score_real_cube scoring.

Tiling reproduces a whole-image forward pass exactly: the network is fully convolutional, spatial convolutions use
replicate padding, eval-mode BN is affine, and m is computed per pixel, so each output pixel depends only on inputs
within spatial_receptive_radius() = 10 px. The cube is reflect-padded by `margin`, cut into overlapping tiles, and only
the central (tile - 2*margin)^2 of each tile is kept (margin >= 10).

Usage (from the repo root)::

    python rampinn3d/infer3d.py --weights best            # best weights of the default configuration
    python rampinn3d/infer3d.py --weights rampinn3d/saved_models/model_RamPINN3D_..._best.pth --extra-tif outputs/xxx.tif

Output: rampinn3d/outputs/cell_hyperspectral_raman_{stem}.tif (+ _nrb_), score_{stem}.json / .png.
The TIF format matches the 1D infer_cell_hyperspectral.ipynb (ImageJ ZYX stack, same metadata keys).
"""
from __future__ import annotations

import argparse
import json
import re
import time
from pathlib import Path

import numpy as np
import torch

import _paths  # noqa: F401
from _paths import HERE, REPO
import noise_field3d as nf
from dataset3d import find_noise_bank
from estimate_real_stats import load_ref
from machine_config import real_root, resolve_device
from networks3d import RamPINN3D, model_from_state_dict
from score_real_cube import kk_pec_reference, load_cube_syx, print_scorecard, save_figure, score_predictions, to_jsonable
import train3d

TILE = 64  # inference tile size (px); larger = less overlap overhead, more GPU memory
MARGIN = 12  # cropped border per tile (>= receptive radius 10)
BATCH_TILES = 4
OUTPUT_DIR = HERE / "outputs"
CELL_TIF = real_root() / "user_real_data" / "cell_data" / "cells.tif"  # data folders: machine_config.py
NRB_REF = real_root() / "cell_examples" / "nrb_ref.npy"
# 1D outputs scored alongside (relative to the repo root; skipped if missing)
EXTRA_TIFS_TO_SCORE = [
    "outputs/cell_hyperspectral_raman_phys_eps0p002-0p03_pk1-6_nbank-cells_tr10k_supervised_nwl200_fwhm6-30ch_kkpad4_eq_fresh.tif",
    "outputs/cell_hyperspectral_raman_phys_eps0p002-0p03_pk1-6_n0-0p002c_tr10k_supervised_nwl200_fwhm6-30ch_kkpad4_eq_fresh.tif",
]


def resolve_weights(spec: str | Path, cfg: dict | None = None) -> Path:
    """"best" / "latest" / "infer" -> weights of the default config; otherwise a file name or path
    (relative paths are tried in rampinn3d/saved_models, rampinn3d/, then the repo root)."""
    s = str(spec)
    cfg = train3d.build_config() if cfg is None else cfg
    alias = {"best": cfg["ckpt_best"], "latest": cfg["ckpt_latest"], "infer": cfg["ckpt_infer"]}
    if s in alias:
        p = Path(alias[s])
    else:
        p = Path(s)
        if not p.is_absolute() and not p.is_file():
            for base in (Path(cfg["ckpt_best"]).parent, HERE, REPO):
                if (base / p).is_file():
                    p = base / p
                    break
    if not p.is_file():
        raise FileNotFoundError(f"weights not found: {spec} -> {p}")
    return p


def load_model(path: str | Path, n_wl: int, device) -> tuple[RamPINN3D, dict, dict | None]:
    """Load a best (plain state_dict) or latest (full payload) file. Returns (model.eval(), info, payload|None)."""
    obj = torch.load(Path(path), map_location="cpu", weights_only=False)
    payload = obj if isinstance(obj, dict) and "model_state_dict" in obj else None
    state = obj["model_state_dict"] if payload is not None else obj
    model, info = model_from_state_dict(state, int(n_wl))
    model.load_state_dict(state, strict=True)
    return model.to(device).eval(), info, payload


def tile_starts(n_pad: int, tile: int, margin: int) -> list[int]:
    stride = tile - 2 * margin
    if stride <= 0:
        raise ValueError(f"tile ({tile}) must exceed 2*margin ({2 * margin})")
    starts = list(range(0, n_pad - tile + 1, stride))
    if not starts or starts[-1] + tile < n_pad:
        starts.append(n_pad - tile)
    return starts


@torch.inference_mode()
def predict_cube(model, cube_syx: np.ndarray, device, *, tile: int = TILE, margin: int = MARGIN, batch_tiles: int = BATCH_TILES,
                 divisor: float = 1.0, use_amp: bool = False, progress: bool = True, want_nrb: bool = True) -> tuple[np.ndarray, np.ndarray | None]:
    """(S,Y,X) -> (raman (S,Y,X), nrb (S,Y,X) | None), float32, physical units (as in 1D)."""
    cube = np.asarray(cube_syx, dtype=np.float32)
    if cube.ndim != 3:
        raise ValueError(f"cube must be (S,Y,X), got {cube.shape}")
    if divisor != 1.0:
        cube = cube / np.float32(divisor)
    S, Y, X = cube.shape
    m = int(margin)
    if m < model.spatial_receptive_radius():
        raise ValueError(f"margin {m} < spatial receptive radius {model.spatial_receptive_radius()}: tiles would not match a whole-image pass")
    pad = np.pad(cube, ((0, 0), (m, m), (m, m)), mode="reflect")
    Yp, Xp = Y + 2 * m, X + 2 * m
    ty, tx = min(int(tile), Yp), min(int(tile), Xp)
    ys, xs = tile_starts(Yp, ty, m), tile_starts(Xp, tx, m)
    jobs = [(y0, x0) for y0 in ys for x0 in xs]
    raman = np.empty((S, Y, X), np.float32)
    nrb = np.empty((S, Y, X), np.float32) if want_nrb else None
    t0 = time.time()
    model.eval()
    amp_ok = bool(use_amp) and torch.device(device).type == "cuda"
    for j in range(0, len(jobs), int(batch_tiles)):
        chunk = jobs[j : j + int(batch_tiles)]
        x = torch.from_numpy(np.stack([pad[:, y0 : y0 + ty, x0 : x0 + tx] for y0, x0 in chunk])).to(device)
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16, enabled=amp_ok):
            r, a = model(x)
        r = r.float().cpu().numpy()
        a = a.float().cpu().numpy() if want_nrb else None
        for i, (y0, x0) in enumerate(chunk):
            hy, hx = ty - 2 * m, tx - 2 * m
            raman[:, y0 : y0 + hy, x0 : x0 + hx] = r[i, :, m : m + hy, m : m + hx]
            if want_nrb:
                nrb[:, y0 : y0 + hy, x0 : x0 + hx] = a[i, :, m : m + hy, m : m + hx]
        if progress and (j == 0 or (j // int(batch_tiles) + 1) % 10 == 0 or j + int(batch_tiles) >= len(jobs)):
            print(f"  tiles {min(j + int(batch_tiles), len(jobs))}/{len(jobs)}  ({time.time() - t0:.0f}s)", flush=True)
    return raman, nrb


def write_cube_tif(path: Path, cube: np.ndarray, kind: str, extra_meta: dict | None = None) -> Path:
    import tifffile

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if cube.ndim != 3:
        raise ValueError(f"{kind} cube must be (S,Y,X), got {cube.shape}")
    meta = {
        "axes": "ZYX", "layout": "(S,Y,X)", "slices": int(cube.shape[0]), "n_wavelengths": int(cube.shape[0]), "kind": kind,
        "pipeline": "physical3d", "scale_equivariant": "yes",
        # ImageJ metadata values must not contain "=" (tifffile drops them on read)
        "units": "raman sqrt(2sK)*eps*Im(chi); nrb amplitude" if kind.startswith("raman") or kind.startswith("nrb") else "",
    }
    # ImageJ metadata must be ASCII: escape anything else (e.g. non-ASCII folder names)
    meta.update({k: str(v).encode("ascii", "backslashreplace").decode("ascii") for k, v in (extra_meta or {}).items()})
    tifffile.imwrite(path, cube.astype(np.float32, copy=False), photometric="minisblack", imagej=True, metadata=meta)
    print(f"wrote {path}  shape={tuple(cube.shape)}  bytes={path.stat().st_size}", flush=True)
    return path


def output_stem(weights_path: Path) -> str:
    """Weight name -> output stem (drop the model_RamPINN3D_ prefix and _best/_latest suffix)."""
    s = Path(weights_path).stem
    s = re.sub(r"^model_RamPINN3D_", "", s)
    return re.sub(r"_(best|latest)$", "", s)


def locate_exclude_mask(repo_root: Path, bank_name: str, noise_mode: str = "field") -> np.ndarray | None:
    """Background pixels excluded from scoring: 1D noise-bank pixels | region of the 3D train/test noise windows
    (the same exclusion for 1D and 3D results)."""
    try:
        p = find_noise_bank(repo_root, bank_name)
    except FileNotFoundError:
        return None
    with np.load(p, allow_pickle=False) as z:
        bank_mask = np.asarray(z["bank_mask"], dtype=bool)
        far = bank_mask | np.asarray(z["eval_mask"], dtype=bool)
    used = nf.split_masks(far)["used"] if noise_mode == "field" else None
    return nf.exclude_mask_for_scoring({"bank_mask": bank_mask}, used)


def run_inference(
    weights: str | Path = "best",
    *,
    cube_path: str | Path = CELL_TIF,
    nrb_ref_path: str | Path = NRB_REF,
    out_dir: str | Path = OUTPUT_DIR,
    n_wl: int = train3d.N_WAVELENGTHS,
    tile: int = TILE,
    margin: int = MARGIN,
    batch_tiles: int = BATCH_TILES,
    divisor: float = 1.0,
    save_nrb: bool = True,
    score: bool = True,
    extra_tifs=EXTRA_TIFS_TO_SCORE,
    exclude_bank: bool = True,
    bank_name: str = train3d.NOISE_BANK_NAME,
    device: str | torch.device | None = None,
    use_amp: bool = False,
    cfg: dict | None = None,
) -> dict:
    # check the 1D API before the (slow) inference
    if score:
        from _paths import check_1d_api

        check_1d_api()
    device = resolve_device(device)
    wpath = resolve_weights(weights, cfg)
    model, info, payload = load_model(wpath, n_wl, device)
    print(f"weights {wpath.name}  {info}  device={device}", flush=True)
    cube = load_cube_syx(cube_path, n_wl=int(n_wl)).astype(np.float32)
    print(f"cube {cube.shape}  range [{cube.min():.4g}, {cube.max():.4g}]  mean {cube.mean():.4g}", flush=True)
    t0 = time.time()
    raman, nrb = predict_cube(model, cube, device, tile=tile, margin=margin, batch_tiles=batch_tiles, divisor=divisor,
                              use_amp=use_amp, want_nrb=save_nrb)
    print(f"inference done in {time.time() - t0:.0f}s  raman range [{raman.min():.4g}, {raman.max():.4g}]", flush=True)
    stem = output_stem(wpath)
    out_dir = Path(out_dir)
    meta = {"weight": Path(wpath).name, "source": Path(cube_path).name, "tile": tile, "margin": margin, "divisor": divisor}
    raman_tif = write_cube_tif(out_dir / f"cell_hyperspectral_raman_{stem}.tif", raman, "raman_physical", meta)
    nrb_tif = write_cube_tif(out_dir / f"cell_hyperspectral_nrb_{stem}.tif", nrb, "nrb_amplitude", meta) if nrb is not None else None
    result = {"weights": str(wpath), "raman_tif": str(raman_tif), "nrb_tif": None if nrb_tif is None else str(nrb_tif), "stem": stem}
    if score:
        ref_spec = load_ref(Path(nrb_ref_path))
        if ref_spec.size != cube.shape[0]:
            raise ValueError(f"nrb_ref length {ref_spec.size} != cube S {cube.shape[0]}")
        print("computing KK+PEC reference ...", flush=True)
        ref_cube = kk_pec_reference(cube, ref_spec)
        preds = {stem: raman}
        for p in extra_tifs or []:
            p = Path(p) if Path(p).is_absolute() else REPO / p
            if not p.is_file():
                print(f"  (skip missing extra tif: {p})")
                continue
            preds[p.stem.replace("cell_hyperspectral_raman_", "")] = load_cube_syx(p, n_wl=int(n_wl))
        excl = locate_exclude_mask(REPO, bank_name, (cfg or {}).get("noise_mode", "field")) if exclude_bank else None
        if excl is not None and excl.shape != cube.shape[1:]:
            print(f"  (exclude mask shape {excl.shape} != image {cube.shape[1:]}; not applied)")
            excl = None
        elif excl is not None:
            print(f"  pixels excluded from background statistics (1D bank ∪ 3D noise windows): {int(excl.sum())}")
        scores = score_predictions(cube, preds, ref_spec, ref=ref_cube, exclude_mask=excl)
        print_scorecard(scores)
        sj, sp = out_dir / f"score_{stem}.json", out_dir / f"score_{stem}.png"
        sj.write_text(json.dumps(to_jsonable(scores), indent=2, ensure_ascii=False), encoding="utf-8")
        try:
            save_figure(scores, ref_cube, preds, sp)
            print("wrote", sp)
        except Exception as e:  # a failed figure does not affect the result
            print(f"  (score figure skipped: {e})")
        print("wrote", sj)
        result["scores"] = scores
        result["score_json"] = str(sj)
    return result


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description="Tiled RamPINN3D inference on a real CARS cube + KK+PEC scoring.")
    ap.add_argument("--weights", default="best", help="'best' / 'latest' / 'infer' (default config) or a .pth path")
    ap.add_argument("--cube", default=str(CELL_TIF))
    ap.add_argument("--nrb-ref", default=str(NRB_REF))
    ap.add_argument("--out-dir", default=str(OUTPUT_DIR))
    ap.add_argument("--tile", type=int, default=TILE)
    ap.add_argument("--margin", type=int, default=MARGIN)
    ap.add_argument("--batch-tiles", type=int, default=BATCH_TILES)
    ap.add_argument("--divisor", type=float, default=1.0, help="global intensity divisor (other labs' raw counts); equivariant weights only change units")
    ap.add_argument("--no-nrb", action="store_true")
    ap.add_argument("--no-score", action="store_true")
    ap.add_argument("--extra-tif", action="append", default=None, help="extra Raman TIFs to score alongside (repeatable); default: the 1D outputs if present")
    ap.add_argument("--no-exclude-bank", action="store_true")
    ap.add_argument("--amp", action="store_true")
    ap.add_argument("--device", default=None, help="e.g. cuda, cuda:0, cpu (default: machine_config.DEVICE / automatic)")
    return ap.parse_args(argv)


if __name__ == "__main__":
    a = parse_args()
    run_inference(a.weights, cube_path=a.cube, nrb_ref_path=a.nrb_ref, out_dir=a.out_dir, tile=a.tile, margin=a.margin,
                  batch_tiles=a.batch_tiles, divisor=a.divisor, save_nrb=not a.no_nrb, score=not a.no_score,
                  extra_tifs=EXTRA_TIFS_TO_SCORE if a.extra_tif is None else a.extra_tif, exclude_bank=not a.no_exclude_bank,
                  device=a.device, use_amp=a.amp)
