# -*- coding: utf-8 -*-
"""Evaluate RamPINN3D weights: (1) fixed test-set metrics, (2) known-truth epsilon ladder / noise diagnostic,
(3) optionally a 1D checkpoint on the same patches.

Usage (from the repo root)::

    python rampinn3d/test3d.py --weights best
    python rampinn3d/test3d.py --weights best --compare-1d "saved_models/model_RamPINN_phys_..._best.pth"
    python rampinn3d/test3d.py --weights best --no-ladder        # test set only

Writes rampinn3d/runs/{stem}/test_eval.json, ladder.json and test_panel.png.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

import _paths  # noqa: F401
from _paths import HERE, REPO
from estimate_real_stats import load_ref
from infer3d import load_model, output_stem, resolve_weights
from machine_config import real_root, resolve_device
from losses3d import flatten_pixels, unflatten_pixels
from metrics3d import LADDER_CENTER, LADDER_EPS, LADDER_FWHM, evaluate_patches, format_eval, integral_maps, ladder_diagnostic, print_ladder
import train3d

NRB_REF = real_root() / "cell_examples" / "nrb_ref.npy"  # data folders: machine_config.py


class Flat1DAdapter(nn.Module):
    """Wrap a 1D RamPINNPhysical with the (B,S,H,W) interface (pixels processed independently)."""

    def __init__(self, model_1d: nn.Module, chunk: int = 4096):
        super().__init__()
        self.m = model_1d
        self.chunk = int(chunk)

    def spatial_receptive_radius(self) -> int:
        return 0

    def forward(self, x: torch.Tensor):
        flat = flatten_pixels(x)
        rs, as_ = [], []
        for i in range(0, flat.shape[0], self.chunk):
            r, a = self.m(flat[i : i + self.chunk])
            rs.append(r)
            as_.append(a)
        return unflatten_pixels(torch.cat(rs), x.shape), unflatten_pixels(torch.cat(as_), x.shape)


def load_1d(path: str | Path, n_wl: int, device) -> Flat1DAdapter:
    from physical_model import model_from_state_dict as mfs_1d

    state = torch.load(Path(path), map_location="cpu", weights_only=False)
    if isinstance(state, dict) and "model_state_dict" in state:
        state = state["model_state_dict"]
    m, info = mfs_1d(state, int(n_wl))
    m.load_state_dict(state, strict=True)
    print(f"1D weights {Path(path).name}: {info}")
    return Flat1DAdapter(m.to(device).eval()).to(device).eval()


def run_test(
    weights: str | Path = "best",
    *,
    cfg: dict | None = None,
    n_test: int | None = None,
    ladder: bool = True,
    nrb_ref_path: str | Path = NRB_REF,
    compare_1d: str | Path | None = None,
    device: str | torch.device | None = None,
    batch_size: int = 8,
    out_dir: str | Path | None = None,
    make_figure: bool = True,
    eps_list=LADDER_EPS,
    fwhm_list=LADDER_FWHM,
    center_ch: int = LADDER_CENTER,
) -> dict:
    cfg = train3d.build_config() if cfg is None else cfg
    if n_test is not None:
        cfg = {**cfg, "n_test": int(n_test)}
    device = resolve_device(device)
    wpath = resolve_weights(weights, cfg)
    model, info, _ = load_model(wpath, cfg["n_wl"], device)
    print(f"weights {wpath.name}  {info}  device={device}")
    splits = train3d.load_splits(cfg)
    test_ds, noise_test = splits["test_dataset"], splits["sources"]["test"]
    loader = DataLoader(test_ds, batch_size=int(batch_size), shuffle=False)
    out_dir = Path(out_dir) if out_dir is not None else Path(cfg["run_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)
    result = {"weights": str(wpath), "n_test": len(test_ds)}

    ev = evaluate_patches(model, loader, device, test_ds)
    print("[test set] RamPINN3D:", format_eval(ev))
    result["test_eval"] = ev
    models = {"RamPINN3D": model}
    if compare_1d:
        m1 = load_1d(compare_1d, cfg["n_wl"], device)
        ev1 = evaluate_patches(m1, loader, device, test_ds)
        print("[test set] 1D       :", format_eval(ev1))
        result["test_eval_1d"] = ev1
        models["RamPINN-1D"] = m1
    (out_dir / "test_eval.json").write_text(json.dumps(result, indent=2, ensure_ascii=False, default=str), encoding="utf-8")

    if ladder:
        ref_spec = load_ref(Path(nrb_ref_path))
        if ref_spec.size != cfg["n_wl"]:
            raise ValueError(f"nrb_ref length {ref_spec.size} != N_WAVELENGTHS {cfg['n_wl']}")
        result["ladder"] = {}
        for name, m in models.items():
            rows = ladder_diagnostic(m, device, ref_spec, noise_test, patch=cfg["patch"], eps_list=eps_list, fwhm_list=fwhm_list,
                                     center_ch=int(center_ch), with_kk=(name == "RamPINN3D"))
            print(f"---- {name} ----")
            print_ladder(rows, name=name)
            result["ladder"][name] = rows
        (out_dir / "ladder.json").write_text(json.dumps(result["ladder"], indent=2, ensure_ascii=False), encoding="utf-8")

    if make_figure:
        try:
            fig_path = out_dir / "test_panel.png"
            _test_figure(model, test_ds, device, result, fig_path)
            print("wrote", fig_path)
            result["figure"] = str(fig_path)
        except Exception as e:
            print(f"(figure skipped: {e})")
    print("wrote", out_dir / "test_eval.json")
    return result


@torch.no_grad()
def _test_figure(model, test_ds, device, result: dict, path: Path, idx=(0, 1, 2, 3)):
    import sys

    import matplotlib

    if "matplotlib.pyplot" not in sys.modules:  # headless backend for scripts; keep the notebook backend
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    idx = [i for i in idx if i < len(test_ds)]
    xs = torch.stack([test_ds[i][0] for i in idx])
    ys = torch.stack([test_ds[i][1] for i in idx])
    pred, _ = model(xs.to(device))
    A_t, A_p = integral_maps(ys), integral_maps(pred.float().cpu())
    n_rows = len(idx) + (1 if "ladder" in result else 0)
    fig, ax = plt.subplots(n_rows, 3, figsize=(11, 3.2 * n_rows), constrained_layout=True)
    ax = np.atleast_2d(ax)
    for r, i in enumerate(idx):
        vlo, vhi = float(A_t[r].min()), float(A_t[r].max())
        ax[r, 0].imshow(A_t[r], cmap="magma", vmin=vlo, vmax=vhi)
        ax[r, 0].set_title(f"test #{i} GT ∫r")
        ax[r, 1].imshow(A_p[r], cmap="magma", vmin=vlo, vmax=vhi)
        ax[r, 1].set_title("pred ∫r̂")
        res = A_p[r] - A_t[r]
        lim = float(np.abs(res).max()) or 1.0
        ax[r, 2].imshow(res, cmap="coolwarm", vmin=-lim, vmax=lim)
        ax[r, 2].set_title(f"pred − GT (max |·| {lim:.1e})")
        for a in ax[r]:
            a.set_axis_off()
    if "ladder" in result:
        r = len(idx)
        for name, rows in result["ladder"].items():
            for f in sorted({row["fwhm"] for row in rows}):
                sub = [row for row in rows if row["fwhm"] == f and row["eps"] > 0]
                ax[r, 0].plot([s["eps"] for s in sub], [s["net_ratio"] for s in sub], marker="o", label=f"{name} FWHM {f:g}")
                if any("kk_ratio" in s for s in sub):
                    ax[r, 0].plot([s["eps"] for s in sub], [s["kk_ratio"] for s in sub], marker="x", ls="--", color="k", label=f"KK+PEC FWHM {f:g}")
                    ax[r, 1].plot([s["eps"] for s in rows if s["fwhm"] == f], [s["noise_ratio"] for s in rows if s["fwhm"] == f], marker="o", label=f"{name} FWHM {f:g}")
        ax[r, 0].axhline(1.0, color="grey", lw=0.8)
        ax[r, 0].set_title("band mean ÷ GT")
        ax[r, 0].set_xlabel("ε")
        ax[r, 0].legend(fontsize=7)
        ax[r, 1].axhline(1.0, color="grey", lw=0.8)
        ax[r, 1].set_title("pixel band noise ÷ KK+PEC")
        ax[r, 1].set_xlabel("ε")
        ax[r, 1].legend(fontsize=7)
        ax[r, 2].set_axis_off()
    fig.savefig(path, dpi=110, bbox_inches="tight")
    plt.close(fig)


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description="Evaluate RamPINN3D weights on the fixed test patches + GT ladder diagnostics.")
    ap.add_argument("--weights", default="best")
    ap.add_argument("--n-test", type=int, default=None)
    ap.add_argument("--no-ladder", action="store_true")
    ap.add_argument("--nrb-ref", default=str(NRB_REF))
    ap.add_argument("--compare-1d", default=None, help="1D RamPINNPhysical .pth to evaluate on the same patches")
    ap.add_argument("--device", default=None, help="e.g. cuda, cuda:0, cpu (default: machine_config.DEVICE / automatic)")
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--center-ch", type=int, default=LADDER_CENTER, help="ladder band centre channel (cells.tif main band: 87)")
    return ap.parse_args(argv)


if __name__ == "__main__":
    a = parse_args()
    run_test(a.weights, n_test=a.n_test, ladder=not a.no_ladder, nrb_ref_path=a.nrb_ref, compare_1d=a.compare_1d, device=a.device,
             batch_size=a.batch, center_ch=a.center_ch)
