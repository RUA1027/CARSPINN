# -*- coding: utf-8 -*-
"""RamPINN3D training. Same conventions as the 1D train.py (naming, best/latest/infer checkpoints, metrics.csv,
resume guard); data = seed-regenerated patches, model = RamPINN3D, loss = flattened physical_loss.

Usage (from the repo root or this folder)::

    python rampinn3d/train3d.py --smoke            # smoke test: 20 train patches, 1 epoch, 4 batches, no checkpoints
    python rampinn3d/train3d.py                    # full training (configuration below)
    python rampinn3d/train3d.py --epochs 60 --no-resume

train3d.ipynb wraps main() of this file.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import os
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

import _paths  # noqa: F401
from _paths import HERE, REPO, ensure_torch_internal_utils
import data_generation as dg
import physics3d as ph
from dataset3d import build_noise_sources, dataset_manifest, find_noise_bank, load_bank, make_datasets
from losses3d import physical_loss_3d
from metrics3d import evaluate_patches, format_eval, integral_maps
from machine_config import data_dirs, num_workers as _num_workers, resolve_device
from networks3d import RamPINN3D, count_parameters, estimate_activation_gb, suggest_memory_fix

# =============================================================================
# User configuration (mirrored in train3d.ipynb)
# =============================================================================
N_WAVELENGTHS = 200
PATCH = 32  # training patch size (px); inference tiles can be larger (fully convolutional network)
# 2000 patches of 32x32 = ~2M spectra with 2000 distinct envelopes; 250 steps/epoch at batch 8.
# Memory: training set without NRB GT, 2000 x 2 x 200x32x32 x 4 B ~ 3.3 GB.
N_TRAIN_PATCHES = 2000
N_TEST_PATCHES = 100
NOISE_BANK_NAME = "cells"  # noise name (in the tag: _nfield-cells / _nbank-cells)
NOISE_BANK_PATH = None  # None = auto (all real data/noise_bank_cells.npz or noise_bank.npz of a 1D dataset)
# "field" (default): contiguous windows of the real residual field (keeps the real spatial noise correlation);
# "rows": independent bank rows per pixel (spatially white, control only).
NOISE_MODE = "field"
CELL_CUBE_PATH = None  # None = <real data>/user_real_data/cell_data/cells.tif (needed by "field"; see machine_config.py)
TEST_NOISE_SEED = 100_301  # seed of the fixed test-noise realisation
TEST_NOISE_SCALE = 1.0  # test noise = test windows x 1.0 (real level)

BASE_CHANNELS = 32  # channel base (official 1D: 64); ~4.3M parameters
SCALE_EQUIVARIANT = True  # per-pixel sqrt(m) equivariant wrapper (weight name _eq)
KK_PAD_FACTOR = 4
KK_PAD_MODE = "taper"

BATCH_SIZE = 8  # 8 patches = 8192 spectra per step
LEARNING_RATE = 3e-4
NUM_EPOCHS = 60  # 250 steps/epoch x 60 = 15k steps
EVAL_EVERY = 3
NUM_WORKERS = _num_workers(2)  # DataLoader workers (noise drawing only); override in machine_config.py
USE_AMP = True  # mixed precision on CUDA (bf16 if supported, else fp16 + GradScaler); loss / eval in fp32; off on CPU
AUTO_RESUME = True  # resume from an existing _latest.pth (guarded: batch / lr / data size / architecture must match)

TRAIN_MODE = "supervised"  # "supervised" | "unsupervised" (mse weight set to 0)
LAMBDAS = {"mse": 10.0, "kk": 1.0, "nrb": 10.0}  # same as 1D

SAVE_DIR = HERE / "saved_models"
RUN_ROOT = HERE / "runs"
PRELOAD = True  # build all clean patches in memory up front; False = regenerate on access (~13 ms/patch)


def build_config(
    *,
    n_wl: int = N_WAVELENGTHS,
    patch: int = PATCH,
    n_train: int = N_TRAIN_PATCHES,
    n_test: int = N_TEST_PATCHES,
    bank_name: str = NOISE_BANK_NAME,
    bank_path: str | Path | None = NOISE_BANK_PATH,
    noise_mode: str = NOISE_MODE,
    cube_path: str | Path | None = CELL_CUBE_PATH,
    base_channels: int = BASE_CHANNELS,
    scale_equivariant: bool = SCALE_EQUIVARIANT,
    kk_pad_factor: int = KK_PAD_FACTOR,
    kk_pad_mode: str = KK_PAD_MODE,
    train_mode: str = TRAIN_MODE,
    save_dir: Path = SAVE_DIR,
    run_root: Path = RUN_ROOT,
    repo_root: Path = REPO,
    test_noise_seed: int = TEST_NOISE_SEED,
    test_noise_scale: float = TEST_NOISE_SCALE,
) -> dict:
    """Configuration -> tag, checkpoint / log paths, patch settings (pure function, no disk access).

    Checkpoint name: model_RamPINN3D_{tag}_{train_mode}{_nwl200}{_fwhm6-30ch}{_kkpad4}{_c32}{_eq}_fresh{_best|_latest}.pth
      tag = phys3d_eps0p002-0p03_pk1-6_nfield-cells_p32_tr2k (nfield = residual-field windows, nbank = bank rows)
    """
    if train_mode not in ("supervised", "unsupervised"):
        raise ValueError(f"TRAIN_MODE must be supervised / unsupervised, got {train_mode!r}")
    if int(kk_pad_factor) < 1 or kk_pad_mode not in ("taper", "edge", "zero"):
        raise ValueError(f"KK_PAD_FACTOR must be >= 1 and KK_PAD_MODE one of taper/edge/zero, got {kk_pad_factor!r}, {kk_pad_mode!r}")
    if noise_mode not in ("field", "rows"):
        raise ValueError(f"NOISE_MODE must be field / rows, got {noise_mode!r}")
    settings = ph.PatchSettings(patch=int(patch), n_wl=int(n_wl))
    tag = ph.dataset_tag(str(bank_name), int(n_train), settings, noise_mode=str(noise_mode))
    variant = dg.nwl_folder_suffix(int(n_wl)) + dg.linewidth_folder_suffix()
    kkpad = "" if int(kk_pad_factor) == 1 else f"_kkpad{int(kk_pad_factor)}" + ("" if kk_pad_mode == "taper" else kk_pad_mode)
    arch = f"_c{int(base_channels)}"
    v2 = ("_eq" if scale_equivariant else "") + "_fresh"
    stem = f"model_RamPINN3D_{tag}_{train_mode}{variant}{kkpad}{arch}{v2}"
    save_dir, run_root = Path(save_dir), Path(run_root)
    run_dir = run_root / stem.replace("model_RamPINN3D_", "")
    return {
        "pipeline": "physical3d",
        "tag": tag,
        "stem": stem,
        "train_mode": train_mode,
        "n_wl": int(n_wl),
        "patch": int(patch),
        "n_train": int(n_train),
        "n_test": int(n_test),
        "bank_name": str(bank_name),
        "bank_path": None if bank_path is None else str(bank_path),
        "noise_mode": str(noise_mode),
        "cube_path": str(data_dirs(repo_root)[0] / "user_real_data" / "cell_data" / "cells.tif"
                        if cube_path is None else cube_path),
        "base_channels": int(base_channels),
        "scale_equivariant": bool(scale_equivariant),
        "kk_pad_factor": int(kk_pad_factor),
        "kk_pad_mode": kk_pad_mode,
        "settings": settings,
        "repo_root": Path(repo_root),
        "test_noise_seed": int(test_noise_seed),
        "test_noise_scale": float(test_noise_scale),
        "variant_suffix": variant + kkpad + arch + v2,
        "ckpt_infer": save_dir / f"{stem}.pth",
        "ckpt_best": save_dir / f"{stem}_best.pth",
        "ckpt_latest": save_dir / f"{stem}_latest.pth",
        "run_dir": run_dir,
        "metrics_csv": run_dir / "metrics.csv",
        "fig_dir": run_dir / "figures",
    }


def build_model(cfg: dict) -> RamPINN3D:
    return RamPINN3D(cfg["n_wl"], base_channels=cfg["base_channels"], scale_equivariant=cfg["scale_equivariant"])


def load_splits(cfg: dict, *, preload: bool = PRELOAD, verbose: bool = True) -> dict:
    """Noise sources (residual field from cells.tif, ~3 s) + training / test PatchDataset + manifest."""
    bank_path = find_noise_bank(cfg["repo_root"], cfg["bank_name"], cfg["bank_path"])
    bank = load_bank(bank_path)
    if bank["meta"]["name"] != cfg["bank_name"]:
        raise ValueError(f"noise bank {bank_path} is named {bank['meta']['name']!r}, config says {cfg['bank_name']!r}")
    if bank["train"].shape[1] != cfg["n_wl"]:
        raise ValueError(f"noise bank has {bank['train'].shape[1]} channels, N_WAVELENGTHS={cfg['n_wl']}")
    sources = build_noise_sources(bank, mode=cfg["noise_mode"], cube_path=cfg["cube_path"], n_wl=cfg["n_wl"], verbose=verbose)
    train_ds, test_ds = make_datasets(cfg["n_train"], cfg["n_test"], sources=sources, settings=cfg["settings"],
                                      test_noise_seed=cfg["test_noise_seed"], test_noise_scale=cfg["test_noise_scale"],
                                      preload=preload, verbose=verbose)
    manifest = dataset_manifest(cfg["n_train"], cfg["n_test"], bank, bank_path, cfg["settings"],
                                test_noise_seed=cfg["test_noise_seed"], test_noise_scale=cfg["test_noise_scale"],
                                source_meta=sources["meta"])
    return {"train_dataset": train_ds, "test_dataset": test_ds, "bank": bank, "bank_path": bank_path,
            "sources": sources, "manifest": manifest}


def compute_loss(cfg: dict, model, y_raman, y_res, y_nrb, x_cars, loss_weights):
    return physical_loss_3d(
        y_raman, y_res, y_nrb, x_cars, loss_weights,
        resonant_unit=float(model.resonant_unit), nrb_unit=float(model.nrb_unit),
        kk_pad_factor=cfg["kk_pad_factor"], kk_pad_mode=cfg["kk_pad_mode"], return_components=True,
    )


# ---------------------------------------------------------------------------
# Checkpoints / resume
# ---------------------------------------------------------------------------
def save_weights(path: Path, payload) -> None:
    """Atomic save: write <name>.tmp, then rename (an interrupted save never leaves a truncated checkpoint)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    torch.save(payload, tmp)
    os.replace(tmp, path)
    print(f"  saved {path}", flush=True)


def _torch_load(path, map_location):
    try:
        return torch.load(path, map_location=map_location, weights_only=False)
    except TypeError:
        return torch.load(path, map_location=map_location)


def try_resume(cfg: dict, model, optimizer, device, *, batch_size: int, learning_rate: float, auto_resume: bool) -> tuple[int, float]:
    """Resume from an existing _latest.pth if auto_resume. Refuses when train_mode / batch_size / learning_rate /
    n_train / patch / noise_mode / base_channels / scale_equivariant differ (Adam would silently restore the old lr)."""
    path = Path(cfg["ckpt_latest"])
    if not (auto_resume and path.is_file()):
        return 0, float("inf")
    ck = _torch_load(path, device)
    checks = {
        "train_mode": (ck.get("train_mode"), cfg["train_mode"]),
        "pipeline": (ck.get("pipeline"), cfg["pipeline"]),
        "n_train": (ck.get("n_train"), cfg["n_train"]),
        "patch": (ck.get("patch"), cfg["patch"]),
        "noise_mode": (ck.get("noise_mode"), cfg["noise_mode"]),
        "base_channels": (ck.get("base_channels"), cfg["base_channels"]),
        "scale_equivariant": (bool(ck.get("scale_equivariant", False)), bool(cfg["scale_equivariant"])),
        "batch_size": (ck.get("batch_size"), int(batch_size)),
    }
    for k, (old, new) in checks.items():
        if old is None or old != new:
            raise RuntimeError(f"refusing to resume: {path.name} has {k}={old!r}, current {new!r}. Restore the saved value, or set AUTO_RESUME=False to start over (overwrites the same weight names)")
    if "learning_rate" not in ck or not math.isclose(float(ck["learning_rate"]), float(learning_rate), rel_tol=1e-9, abs_tol=0.0):
        raise RuntimeError(f"refusing to resume: {path.name} was saved with learning_rate={ck.get('learning_rate')!r}, current {learning_rate} (Adam would silently restore the saved lr)")
    model.load_state_dict(ck["model_state_dict"])
    optimizer.load_state_dict(ck["optimizer_state_dict"])
    start, best = int(ck.get("epoch", 0)), float(ck.get("best_score", float("inf")))
    print(f"resume from {path.name}: next_epoch={start + 1}  best_score={best:.6e}", flush=True)
    return start, best


def append_metrics_row(csv_path: Path, row: dict) -> None:
    csv_path = Path(csv_path)
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    new_file = not csv_path.is_file()
    fieldnames = list(row.keys())
    if not new_file:
        with csv_path.open("r", newline="", encoding="utf-8") as f:
            header = next(csv.reader(f), None)
        if header:
            fieldnames = header  # keep the existing header when resuming
    with csv_path.open("a", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
        if new_file:
            w.writeheader()
        w.writerow(row)


@torch.no_grad()
def make_eval_figure(model, test_ds, device, epoch, idx=(0, 1)):
    """Two fixed test patches: GT / predicted / residual integral maps and the centre-pixel spectrum."""
    import sys

    import matplotlib

    if "matplotlib.pyplot" not in sys.modules:  # headless backend for scripts; keep the notebook backend
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    was_training = model.training
    model.eval()
    xs = torch.stack([test_ds[i][0] for i in idx])
    ys = torch.stack([test_ds[i][1] for i in idx])
    pred, _ = model(xs.to(device))
    pred = pred.float().cpu()
    A_t, A_p = integral_maps(ys), integral_maps(pred)
    fig, ax = plt.subplots(len(idx), 4, figsize=(14, 3.3 * len(idx)), constrained_layout=True)
    ax = np.atleast_2d(ax)
    for r, i in enumerate(idx):
        vlo, vhi = float(A_t[r].min()), float(A_t[r].max())
        ax[r, 0].imshow(A_t[r], cmap="magma", vmin=vlo, vmax=vhi)
        ax[r, 0].set_title(f"test #{i} GT ∫r  ({test_ds.meta[i]['n_materials']} materials)")
        ax[r, 1].imshow(A_p[r], cmap="magma", vmin=vlo, vmax=vhi)
        ax[r, 1].set_title("pred ∫r̂ (same scale)")
        res = A_p[r] - A_t[r]
        lim = float(np.abs(res).max()) or 1.0
        ax[r, 2].imshow(res, cmap="coolwarm", vmin=-lim, vmax=lim)
        ax[r, 2].set_title(f"pred − GT  (max |·| {lim:.2e})")
        for a in ax[r, :3]:
            a.set_axis_off()
        c = test_ds.patch // 2
        ch = np.arange(test_ds.wave_length)
        xin = xs[r, :, c, c].numpy()
        ax[r, 3].plot(ch, (xin - xin.mean()) * (float(ys[r, :, c, c].max()) / max(float(np.ptp(xin)), 1e-9)), color="tab:blue", lw=0.8, alpha=0.6, label="input (shifted/scaled)")
        ax[r, 3].plot(ch, ys[r, :, c, c].numpy(), color="tab:orange", lw=1.3, label="GT")
        ax[r, 3].plot(ch, pred[r, :, c, c].numpy(), color="tab:brown", lw=1.1, label="pred")
        ax[r, 3].set_title(f"centre pixel spectrum  ε={float(test_ds.eps[i, c, c]):.4f}")
        ax[r, 3].legend(fontsize=7)
    fig.suptitle(f"epoch {epoch}", y=1.02)
    if was_training:
        model.train()
    return fig


# ---------------------------------------------------------------------------
# Training loop
# ---------------------------------------------------------------------------
def main(
    cfg: dict | None = None,
    *,
    num_epochs: int = NUM_EPOCHS,
    eval_every: int = EVAL_EVERY,
    max_train_batches: int | None = None,
    lambdas: dict | None = None,
    batch_size: int = BATCH_SIZE,
    learning_rate: float = LEARNING_RATE,
    num_workers: int = NUM_WORKERS,
    use_amp: bool = USE_AMP,
    auto_resume: bool = AUTO_RESUME,
    save_official: bool = True,
    preload: bool = PRELOAD,
    device: str | torch.device | None = None,
    splits: dict | None = None,
    make_figures: bool = True,
    seed: int = 42,
) -> dict:
    """Training loop. save_official=False (smoke test) writes no checkpoints / metrics.csv. Returns the last evaluation.
    device=None uses machine_config.DEVICE (automatic if empty)."""
    cfg = build_config() if cfg is None else cfg
    lambdas = dict(LAMBDAS if lambdas is None else lambdas)
    torch.manual_seed(int(seed))
    device = resolve_device(device)
    use_amp = bool(use_amp) and device.type == "cuda"
    amp_dtype = torch.bfloat16 if (use_amp and torch.cuda.is_bf16_supported()) else torch.float16
    if device.type == "cuda":
        torch.backends.cudnn.benchmark = True
        torch.cuda.empty_cache()

    splits = load_splits(cfg, preload=preload) if splits is None else splits
    train_ds, test_ds, manifest = splits["train_dataset"], splits["test_dataset"], splits["manifest"]
    print(f"PIPELINE={cfg['pipeline']}  tag={cfg['tag']}  train {len(train_ds)} / test {len(test_ds)} patches  P={cfg['patch']}  S={cfg['n_wl']}  device={device}"
          f"  amp={use_amp}{' (' + str(amp_dtype).replace('torch.', '') + ')' if use_amp else ''}", flush=True)
    print(f"noise: mode={cfg['noise_mode']}  bank={splits['bank_path']}", flush=True)

    gen = torch.Generator().manual_seed(int(seed))
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, generator=gen, num_workers=int(num_workers),
                              pin_memory=device.type == "cuda", persistent_workers=int(num_workers) > 0, drop_last=False)
    test_loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False, num_workers=0)

    model = build_model(cfg).to(device)
    ensure_torch_internal_utils()
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp and amp_dtype == torch.float16)
    start_epoch, best_score = (try_resume(cfg, model, optimizer, device, batch_size=batch_size, learning_rate=learning_rate,
                                          auto_resume=auto_resume) if save_official else (0, float("inf")))
    if start_epoch >= num_epochs:
        print(f"already finished ({start_epoch}/{num_epochs}), nothing to do")
        return {}

    loss_weights = dict(lambdas)
    if cfg["train_mode"] == "unsupervised":
        loss_weights["mse"] = 0.0
    print(f"model=RamPINN3D(base={cfg['base_channels']}) params={count_parameters(model):,}  TRAIN_MODE={cfg['train_mode']}  "
          f"loss_weights={loss_weights}  KK_PAD={cfg['kk_pad_factor']}/{cfg['kk_pad_mode']}  batch={batch_size} lr={learning_rate}", flush=True)
    # GPU memory budget, printed up front
    act_gb = estimate_activation_gb(batch_size, cfg["base_channels"], cfg["n_wl"], cfg["patch"], 2 if use_amp else 4)
    if device.type == "cuda":
        free_b, total_b = torch.cuda.mem_get_info()
        free_gb, total_gb = free_b / 1e9, total_b / 1e9
        print(f"VRAM: {free_gb:.1f} GB free / {total_gb:.1f} GB total; estimated activations for this config {act_gb:.1f} GB", flush=True)
        if free_gb < 0.85 * total_gb:
            print(f"  warning: about {total_gb - free_gb:.1f} GB are held by other processes "
                  "(check nvidia-smi; stop stale Python / notebook kernels before training).", flush=True)
        if act_gb > 0.8 * free_gb:
            print(f"  warning: estimated activations {act_gb:.1f} GB are close to / above the free memory {free_gb:.1f} GB. Try "
                  + suggest_memory_fix(batch_size, cfg["base_channels"], cfg["n_wl"], cfg["patch"], free_gb, 2 if use_amp else 4), flush=True)
    else:
        print(f"estimated activations for this config {act_gb:.1f} GB (GPU estimate, informational on CPU)", flush=True)
    print(f"ckpt best={cfg['ckpt_best'].name}\n     run_dir={cfg['run_dir']}", flush=True)
    if save_official:
        Path(cfg["run_dir"]).mkdir(parents=True, exist_ok=True)
        (Path(cfg["run_dir"]) / "manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False, default=str), encoding="utf-8")
    # smoke-test figures go to figures_smoke
    fig_dir = Path(cfg["fig_dir"]) if save_official else Path(cfg["run_dir"]) / "figures_smoke"
    if make_figures:
        fig_dir.mkdir(parents=True, exist_ok=True)

    epoch = start_epoch - 1
    status = "running"
    last_eval: dict = {}
    last_dumped = {"epoch": -1}

    def dump_checkpoint(tag: str, *, is_best: bool) -> None:
        if last_dumped["epoch"] == epoch + 1 and not is_best:
            return
        payload = {
            "epoch": epoch + 1,
            "tag": tag,
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "best_score": best_score,
            "lambdas": lambdas,
            "train_mode": cfg["train_mode"],
            "pipeline": cfg["pipeline"],
            "model_class": type(model).__name__,
            "n_wavelengths": cfg["n_wl"],
            "patch": cfg["patch"],
            "n_train": cfg["n_train"],
            "n_test": cfg["n_test"],
            "base_channels": cfg["base_channels"],
            "noise_mode": cfg["noise_mode"],
            "kk_pad_factor": cfg["kk_pad_factor"],
            "kk_pad_mode": cfg["kk_pad_mode"],
            "scale_equivariant": bool(cfg["scale_equivariant"]),
            "fresh_noise": True,
            "noise_model": manifest["noise_model"],
            "dataset_manifest": manifest,
            "last_eval": last_eval,
            "batch_size": int(batch_size),
            "learning_rate": float(learning_rate),
            "use_amp": bool(use_amp),
            "stem": cfg["stem"],
        }
        save_weights(cfg["ckpt_latest"], payload)
        save_weights(cfg["ckpt_infer"], model.state_dict())
        if is_best:
            save_weights(cfg["ckpt_best"], model.state_dict())
        last_dumped["epoch"] = epoch + 1

    model.train()
    t_block = time.time()
    try:
        for epoch in range(start_epoch, num_epochs):
            epoch_loss, comps, n_b = 0.0, {"mse": 0.0, "kk": 0.0, "nrb": 0.0}, 0
            for b_idx, (x, y) in enumerate(train_loader):
                if max_train_batches is not None and b_idx >= max_train_batches:
                    break
                x = x.to(device, non_blocking=True)
                y = y.to(device, non_blocking=True)
                optimizer.zero_grad(set_to_none=True)
                with torch.autocast(device_type="cuda", dtype=amp_dtype, enabled=use_amp):
                    y_res, y_nrb = model(x)
                # loss in fp32 (Hilbert transform and x/A are precision-sensitive)
                loss, c = compute_loss(cfg, model, y, y_res.float(), y_nrb.float(), x, loss_weights)
                if not torch.isfinite(loss):
                    raise RuntimeError(f"non-finite loss at epoch {epoch + 1} batch {b_idx}: {c}")
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()
                epoch_loss += float(loss.item())
                n_b += 1
                for k, v in c.items():
                    comps[k] += v
            n_den = max(n_b, 1)
            avg_loss = epoch_loss / n_den
            avg = {k: v / n_den for k, v in comps.items()}

            do_eval = ((epoch + 1) % eval_every == 0) or (epoch + 1 == num_epochs) or (epoch == start_epoch) or (max_train_batches is not None)
            if do_eval:
                last_eval = evaluate_patches(model, test_loader, device, test_ds)
                score = float(last_eval["mse"])
                is_best = score < best_score
                if is_best:
                    best_score = score
                elapsed = time.time() - t_block
                print(f"Epoch {epoch + 1}/{num_epochs}  train_loss={avg_loss:.5f} (mse={avg['mse']:.5f}, kk={avg['kk']:.5f}, nrb={avg['nrb']:.2e})  "
                      f"{format_eval(last_eval)}{'  [best]' if is_best else ''}  ({elapsed:.0f}s)", flush=True)
                if save_official:
                    append_metrics_row(cfg["metrics_csv"], {
                        "epoch": epoch + 1, "train_loss": f"{avg_loss:.8f}", "train_mse": f"{avg['mse']:.8f}", "train_kk": f"{avg['kk']:.8f}",
                        "train_nrb": f"{avg['nrb']:.8e}", "test_mse": f"{last_eval['mse']:.8e}", "test_pearson": f"{last_eval['pearson']:.6f}",
                        "test_amp_log2": f"{last_eval['amp_log2']:.6f}",
                        "test_eps_r2": f"{last_eval['eps_fit']['r2']:.6f}" if "eps_fit" in last_eval else "nan",
                        "test_nrb_rel": f"{last_eval['nrb_rel']:.6f}" if "nrb_rel" in last_eval else "nan",
                        "test_map_corr": f"{last_eval['map_corr']:.6f}", "test_map_noise_px": f"{last_eval['map_noise_px']:.6e}",
                        "test_map_rmse_rel": f"{last_eval['map_rmse_rel']:.6f}", "elapsed_sec": f"{elapsed:.1f}", "is_best": int(is_best),
                        "tag": "eval",
                    })
                if make_figures:
                    try:
                        import matplotlib.pyplot as plt

                        fig = make_eval_figure(model, test_ds, device, epoch + 1)
                        fig.savefig(fig_dir / f"epoch_{epoch + 1:04d}.png", dpi=110, bbox_inches="tight")
                        plt.close(fig)
                    except Exception as e:  # a failed figure never stops training
                        print(f"  (figure skipped: {e})", flush=True)
                if save_official:
                    dump_checkpoint("eval", is_best=is_best)
                t_block = time.time()
        status = "finished"
    except torch.cuda.OutOfMemoryError:
        status = "oom"
        free_gb = torch.cuda.mem_get_info()[0] / 1e9 if device.type == "cuda" else 0.0
        nl = chr(10)
        print(f"{nl}CUDA out of memory (epoch {epoch + 1}). Current config batch={batch_size}, base_channels={cfg['base_channels']}, "
              f"estimated activations {act_gb:.1f} GB.{nl}"
              "  1) If the error mentions another process holding several GB, it is a stale process from an earlier run: "
              f"stop it (nvidia-smi shows the PID) and rerun;{nl}"
              f"  2) If the GPU is otherwise free, reduce the config: {suggest_memory_fix(batch_size, cfg['base_channels'], cfg['n_wl'], cfg['patch'], max(free_gb, 1.0), 2 if use_amp else 4)};{nl}"
              f"     when halving the batch, halve NUM_EPOCHS too (same number of steps).{nl}"
              "  Already saved epochs are kept; rerunning after the change resumes from _latest.pth.", flush=True)
        raise
    except KeyboardInterrupt:
        status = "interrupted"
        print(f"\nKeyboardInterrupt at epoch {epoch + 1}/{num_epochs}; weights from the last evaluation are on disk.", flush=True)
    finally:
        if save_official and last_dumped["epoch"] != epoch + 1:
            try:
                dump_checkpoint(status, is_best=False)
            except (KeyboardInterrupt, OSError) as e:
                print(f"final save skipped: {e}", flush=True)
        if save_official:
            print(f"training {status}.  best={cfg['ckpt_best']}  latest={cfg['ckpt_latest']}  csv={cfg['metrics_csv']}", flush=True)
        else:
            print(f"training {status} (smoke: no checkpoint / metrics.csv written; figures in {fig_dir})", flush=True)
    return last_eval


def parse_args(argv=None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Train RamPINN3D on seed-regenerated synthetic patches.")
    ap.add_argument("--smoke", action="store_true", help="20 train / 8 test patches, 1 epoch, 4 batches, no official checkpoints")
    ap.add_argument("--epochs", type=int, default=NUM_EPOCHS)
    ap.add_argument("--eval-every", type=int, default=EVAL_EVERY)
    ap.add_argument("--batch", type=int, default=BATCH_SIZE)
    ap.add_argument("--lr", type=float, default=LEARNING_RATE)
    ap.add_argument("--n-train", type=int, default=N_TRAIN_PATCHES)
    ap.add_argument("--n-test", type=int, default=N_TEST_PATCHES)
    ap.add_argument("--patch", type=int, default=PATCH)
    ap.add_argument("--base-channels", type=int, default=BASE_CHANNELS)
    ap.add_argument("--workers", type=int, default=NUM_WORKERS)
    ap.add_argument("--noise-mode", choices=("field", "rows"), default=NOISE_MODE,
                    help="field: contiguous windows of the real residual field (default, keeps the real spatial correlation); rows: per-pixel shuffled bank rows (control)")
    ap.add_argument("--no-amp", action="store_true")
    ap.add_argument("--no-resume", action="store_true")
    ap.add_argument("--no-preload", action="store_true")
    ap.add_argument("--device", default=None, help="e.g. cuda, cuda:0, cpu (default: machine_config.DEVICE / automatic)")
    ap.add_argument("--noise-bank", default=NOISE_BANK_PATH)
    return ap.parse_args(argv)


if __name__ == "__main__":
    a = parse_args()
    if a.smoke:
        cfg = build_config(n_train=20, n_test=8, patch=a.patch, base_channels=a.base_channels, bank_path=a.noise_bank,
                           noise_mode=a.noise_mode)
        main(cfg, num_epochs=1, eval_every=1, max_train_batches=4, batch_size=min(a.batch, 2), learning_rate=a.lr,
             num_workers=0, use_amp=not a.no_amp, auto_resume=False, save_official=False, preload=True, device=a.device)
    else:
        cfg = build_config(n_train=a.n_train, n_test=a.n_test, patch=a.patch, base_channels=a.base_channels,
                           bank_path=a.noise_bank, noise_mode=a.noise_mode)
        main(cfg, num_epochs=a.epochs, eval_every=a.eval_every, batch_size=a.batch, learning_rate=a.lr, num_workers=a.workers,
             use_amp=not a.no_amp, auto_resume=not a.no_resume, preload=not a.no_preload, device=a.device)
