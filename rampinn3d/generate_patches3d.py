# -*- coding: utf-8 -*-
"""Preview / statistics / export of synthetic patches (training itself does not need stored data).

Usage (from the repo root)::

    python rampinn3d/generate_patches3d.py                       # preview figure + statistics
    python rampinn3d/generate_patches3d.py --export-test 20      # also export the first 20 fixed test patches to npz

Output in rampinn3d/data_preview/: patches_preview.png, patch_stats.json, (optional) test_patches_{tag}.npz.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

import _paths  # noqa: F401
from _paths import HERE
import data_generation as dg
import physics3d as ph
from dataset3d import build_noise_sources, find_noise_bank, load_bank, make_datasets
import train3d

OUT_DIR = HERE / "data_preview"


def patch_stats(n: int = 300, settings: ph.PatchSettings | None = None) -> dict:
    st = settings or ph.PatchSettings()
    ps = [ph.synthesize_patch(i, st) for i in range(int(n))]
    interior = [q["_alpha"].max(axis=0) == 1 for q in ps]
    eps = np.concatenate([q["eps"][m].ravel() for q, m in zip(ps, interior)])
    lo, hi = np.log(dg.EPSILON_RANGE)
    u = (np.log(eps) - lo) / (hi - lo)
    scale = np.concatenate([q["scale"].ravel() for q in ps])
    return {
        "n_patches": int(n),
        "patch": int(st.patch),
        "n_wl": int(st.n_wl),
        "eps_range": [float(eps.min()), float(eps.max())],
        "eps_log_uniform_quantiles_10_30_50_70_90": [float(v) for v in np.quantile(u, [0.1, 0.3, 0.5, 0.7, 0.9])],
        "eps_within_patch_log_range_median": float(np.median([np.ptp(np.log(q["eps"])) / (hi - lo) for q in ps])),
        "scale_range": [float(scale.min()), float(scale.max())],
        "scale_quantiles_10_50_90": [float(v) for v in np.quantile(scale, [0.1, 0.5, 0.9])],
        "boundary_fraction_mean": float(np.mean([q["meta"]["boundary_fraction"] for q in ps])),
        "n_materials_hist": {str(k): int(v) for k, v in zip(*np.unique([q["meta"]["n_materials"] for q in ps], return_counts=True))},
        "envelope_families": {f: int(sum(q["meta"]["envelope_family"] == f for q in ps)) for f in dg.ENVELOPE_FAMILIES},
        "n_peaks_per_material_hist": {str(k): int(v) for k, v in zip(*np.unique(sum([q["meta"]["n_peaks"] for q in ps], []), return_counts=True))},
        "cars_clean_range": [float(min(q["cars_clean"].min() for q in ps)), float(max(q["cars_clean"].max() for q in ps))],
        "raman_peak_p5_p50_p95": [float(v) for v in np.quantile([q["raman"].max() for q in ps], [0.05, 0.5, 0.95])],
    }


def preview_figure(train_ds, test_ds, path: Path, n_show: int = 8) -> None:
    import sys

    import matplotlib

    if "matplotlib.pyplot" not in sys.modules:  # headless backend for scripts; keep the notebook backend
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    n = min(int(n_show), len(train_ds))
    fig, ax = plt.subplots(n, 5, figsize=(16, 3.0 * n), constrained_layout=True)
    ax = np.atleast_2d(ax)
    sl = slice(10, -10)
    for r in range(n):
        x = train_ds.noisy_input(r)
        clean, gt = train_ds.cars_clean[r], train_ds.raman[r]
        meta = train_ds.meta[r]
        ax[r, 0].imshow(train_ds.label[r], cmap="tab10", vmin=0, vmax=9, interpolation="nearest")
        ax[r, 0].set_title(f"#{r} materials={meta['n_materials']} env={meta['envelope_family']}", fontsize=9)
        ax[r, 1].imshow(np.log10(train_ds.eps[r]), cmap="viridis")
        ax[r, 1].set_title("log10 ε (per pixel)", fontsize=9)
        ax[r, 2].imshow(x[sl].mean(axis=0), cmap="gray")
        ax[r, 2].set_title("noisy CARS mean intensity", fontsize=9)
        ax[r, 3].imshow(gt[sl].sum(axis=0), cmap="magma")
        ax[r, 3].set_title("GT ∫r", fontsize=9)
        c = train_ds.patch // 2
        ch = np.arange(train_ds.wave_length)
        ax[r, 4].plot(ch, x[:, c, c], color="tab:blue", lw=0.8, label="noisy CARS")
        ax[r, 4].plot(ch, clean[:, c, c], color="tab:cyan", lw=0.8, label="clean CARS")
        ax2 = ax[r, 4].twinx()
        ax2.plot(ch, gt[:, c, c], color="tab:orange", lw=1.2, label="GT r")
        ax[r, 4].set_title(f"centre pixel  ε={float(train_ds.eps[r, c, c]):.4f}  s={float(train_ds.scale[r, c, c]):.3f}", fontsize=9)
        ax[r, 4].legend(fontsize=7, loc="upper left")
        ax2.legend(fontsize=7, loc="upper right")
        for a in ax[r, :4]:
            a.set_axis_off()
    fig.suptitle(f"rampinn3d training patches (fresh real-bank noise)  |  test set has {len(test_ds)} fixed patches", y=1.01)
    fig.savefig(path, dpi=100, bbox_inches="tight")
    plt.close(fig)


def main(argv=None):
    ap = argparse.ArgumentParser(description="Preview / stats / export of rampinn3d synthetic patches.")
    ap.add_argument("--n-show", type=int, default=8)
    ap.add_argument("--n-stats", type=int, default=300)
    ap.add_argument("--export-test", type=int, default=0, help="export the first N fixed test patches (noisy input + GT) to npz")
    ap.add_argument("--out-dir", default=str(OUT_DIR))
    ap.add_argument("--noise-bank", default=train3d.NOISE_BANK_PATH)
    ap.add_argument("--noise-mode", choices=("field", "rows"), default=train3d.NOISE_MODE)
    a = ap.parse_args(argv)
    out = Path(a.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    cfg = train3d.build_config(bank_path=a.noise_bank, noise_mode=a.noise_mode)
    st = cfg["settings"]
    stats = patch_stats(a.n_stats, st)
    stats["settings"] = st.as_dict()
    (out / "patch_stats.json").write_text(json.dumps(stats, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps({k: v for k, v in stats.items() if k != "settings"}, indent=2, ensure_ascii=False))
    bank = load_bank(find_noise_bank(cfg["repo_root"], cfg["bank_name"], cfg["bank_path"]))
    # same noise source as in training (default: residual-field windows)
    sources = build_noise_sources(bank, mode=cfg["noise_mode"], cube_path=cfg["cube_path"], n_wl=cfg["n_wl"])
    n_test = max(int(a.export_test), 4)
    train_ds, test_ds = make_datasets(max(a.n_show, 1), n_test, sources=sources, settings=st,
                                      test_noise_seed=cfg["test_noise_seed"], test_noise_scale=cfg["test_noise_scale"])
    preview_figure(train_ds, test_ds, out / "patches_preview.png", a.n_show)
    print("wrote", out / "patches_preview.png")
    if a.export_test > 0:
        xs = np.stack([test_ds.noisy_input(i) for i in range(int(a.export_test))])
        p = out / f"test_patches_{cfg['tag']}.npz"
        np.savez_compressed(p, cars=xs, cars_clean=test_ds.cars_clean[: a.export_test], raman=test_ds.raman[: a.export_test],
                            nrb_amp=test_ds.nrb_amp[: a.export_test], eps=test_ds.eps[: a.export_test], scale=test_ds.scale[: a.export_test],
                            label=test_ds.label[: a.export_test], seeds=test_ds.seeds[: a.export_test],
                            meta=np.array(json.dumps(test_ds.meta[: a.export_test], ensure_ascii=False)))
        print("wrote", p)


if __name__ == "__main__":
    main()
