# -*- coding: utf-8 -*-
"""rampinn3d: (2+1)D spatial-spectral version of RamPINN, built on top of the 1D code at the repository root.

    physics3d.py           synthetic patch physics (per-pixel physics identical to the 1D generator, plus spatial layout)
    noise_field3d.py       real noise: contiguous residual windows from the background of cells.tif
    dataset3d.py           Dataset that regenerates patches deterministically from seeds
    networks3d.py          RamPINN3D: the official U-Net lifted to (2+1)D, softplus heads, per-pixel sqrt(m) equivariance
    losses3d.py            flattens (B,S,H,W) to pixels and calls the 1D pi_losses.physical_loss
    train3d.py             training (config, naming, metrics.csv, best/latest checkpoints, resume guard)
    metrics3d.py           test-set metrics + known-truth epsilon ladder / noise diagnostics
    test3d.py              evaluate a checkpoint on the test set (script / notebook)
    infer3d.py             tiled inference on cells.tif -> TIF -> score_real_cube scoring
    generate_patches3d.py  preview / statistics / export of the fixed test set
    tests/                 pytest (run `pytest rampinn3d/tests` from the repository root)
    *.ipynb                train3d / test3d_models / infer3d_cell_hyperspectral

Imports: modules in this folder import each other by plain name (import physics3d); 1D modules by their own name
(import data_generation). Both folders are put on sys.path by _paths.ensure_paths().
"""
from pathlib import Path
import sys

_HERE = Path(__file__).resolve().parent
for _p in (str(_HERE.parent), str(_HERE)):
    if _p not in sys.path:
        sys.path.insert(0, _p)
