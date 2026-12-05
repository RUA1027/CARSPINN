# -*- coding: utf-8 -*-
"""Machine-specific settings (local GPU workstation, e.g. the BU RTX 4090 machine).

This is the only file that needs editing on a new machine; every script and notebook reads it.
Each setting can also be given as an environment variable. An empty value means "use the default".
"""
from __future__ import annotations

import os
from pathlib import Path

REPO = Path(__file__).resolve().parent

# ---------------------------------------------------------------------------
# Compute
# ---------------------------------------------------------------------------
# "" = automatic: "cuda" if a GPU is visible, else "cpu". Examples: "cuda", "cuda:0", "cuda:1", "cpu".
DEVICE = os.environ.get("RAMPINN_DEVICE", "")  # TODO(BU): set e.g. "cuda:1" if the RTX 4090 is not the first GPU

# DataLoader worker processes of the 3D training set ("" = default of rampinn3d/train3d.py, i.e. 2).
NUM_WORKERS = os.environ.get("RAMPINN_NUM_WORKERS", "")  # TODO(BU): CPU core count of the workstation unknown

# ---------------------------------------------------------------------------
# Data locations ("" = the folders inside this repository)
# ---------------------------------------------------------------------------
# Folder that contains the data_synthetic_* datasets (repository default: "all synthetic data").
SYNTHETIC_DATA_DIR = os.environ.get("RAMPINN_SYNTHETIC_DIR", "")  # TODO(BU): set if the datasets are stored elsewhere
# Folder that contains user_real_data/, cell_examples/, noise_bank_cells.npz (repository default: "all real data").
REAL_DATA_DIR = os.environ.get("RAMPINN_REAL_DIR", "")  # TODO(BU): set if the real data are stored elsewhere


def synthetic_root() -> Path:
    """Folder of the synthetic datasets."""
    return Path(SYNTHETIC_DATA_DIR) if SYNTHETIC_DATA_DIR else REPO / "all synthetic data"


def real_root() -> Path:
    """Folder of the real data."""
    return Path(REAL_DATA_DIR) if REAL_DATA_DIR else REPO / "all real data"


def data_dirs(root: str | Path | None = None) -> tuple[Path, Path]:
    """(real_root, synthetic_root) for a project root. Overrides apply to this repository only;
    any other root (e.g. a test fixture) uses its own "all real data" / "all synthetic data" folders."""
    if root is None or Path(root).resolve() == REPO:
        return real_root(), synthetic_root()
    root = Path(root)
    return root / "all real data", root / "all synthetic data"


def resolve_device(device=None):
    """torch.device from an explicit argument, else DEVICE, else automatic."""
    import torch

    spec = device if device not in (None, "") else DEVICE
    if spec in (None, ""):
        spec = "cuda" if torch.cuda.is_available() else "cpu"
    dev = torch.device(spec)
    if dev.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError(f"device {spec!r} requested but CUDA is not available (check the driver / PyTorch CUDA build)")
    return dev


def num_workers(default: int) -> int:
    """NUM_WORKERS if set, else `default`."""
    return int(NUM_WORKERS) if str(NUM_WORKERS).strip() else int(default)


def describe(device=None) -> str:
    """One-paragraph summary of the environment (printed at the top of every notebook)."""
    import torch

    dev = resolve_device(device)
    lines = [f"repository : {REPO}",
             f"torch      : {torch.__version__} (CUDA build {torch.version.cuda})",
             f"device     : {dev}"]
    if dev.type == "cuda":
        idx = dev.index if dev.index is not None else torch.cuda.current_device()
        free, total = torch.cuda.mem_get_info(idx)
        lines.append(f"GPU        : {torch.cuda.get_device_name(idx)}  {free / 1e9:.1f} / {total / 1e9:.1f} GB free"
                     f"  bf16={'yes' if torch.cuda.is_bf16_supported() else 'no'}")
    lines += [f"synthetic  : {synthetic_root()}", f"real data  : {real_root()}"]
    return "\n".join(lines)


if __name__ == "__main__":
    print(describe())
