# -*- coding: utf-8 -*-
"""Extract a grid of spatial points from all real data/user_real_data into small standalone example packs."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import tifffile

from machine_config import real_root

REPO = Path(__file__).resolve().parent
REAL_ROOT = real_root()  # configured in machine_config.py
USER_DATA = REAL_ROOT / "user_real_data"
N_EXAMPLES = 20
DMSO_SHAPE = (200, 200, 130)  # TXT layout: one line per Y, 130 blocks of length X=200
CELL_SHAPE = (200, 400, 400)


def _rel(path: Path) -> str:
    """Path relative to the repository if possible (the data folder may live elsewhere)."""
    try:
        return path.resolve().relative_to(REPO).as_posix()
    except ValueError:
        return path.as_posix()


def spatial_grid(height: int, width: int, n: int, first: tuple[int, int] | None = None) -> list[tuple[int, int]]:
    ny, nx = 5, 4
    assert ny * nx == n
    ys = np.linspace(0.1 * (height - 1), 0.9 * (height - 1), ny).astype(int)
    xs = np.linspace(0.1 * (width - 1), 0.9 * (width - 1), nx).astype(int)
    points = [(int(y), int(x)) for y in ys for x in xs]
    if first is not None:
        fy, fx = first
        points = [(fy, fx)] + [p for p in points if p != (fy, fx)]
    return points[:n]


def read_dmso_points(path: Path, points: list[tuple[int, int]], spectral_points: int, width: int) -> np.ndarray:
    needed: dict[int, list[tuple[int, int]]] = {}
    for i, (y, x) in enumerate(points):
        needed.setdefault(y, []).append((i, x))
    out = np.zeros((len(points), spectral_points), dtype=np.float32)
    last_y = max(needed)
    with path.open("r", encoding="utf-8") as handle:
        for row_index, line in enumerate(handle):
            if row_index in needed:
                row = np.fromstring(line, sep=" ", dtype=np.float32)
                if row.size != spectral_points * width:
                    raise ValueError(f"{path.name} row {row_index} has {row.size}, expected {spectral_points * width}")
                for i, x in needed[row_index]:
                    spec = row[x::width]
                    if spec.shape != (spectral_points,):
                        raise ValueError(f"DMSO ({row_index},{x}) shape {spec.shape}")
                    out[i] = spec
            if row_index >= last_y:
                break
    if not np.isfinite(out).all():
        raise ValueError(f"{path.name} spectra contain non-finite values")
    return out


def ensure_dynamic_range(cars: np.ndarray, points: list[tuple[int, int]], grab) -> tuple[np.ndarray, list[tuple[int, int]]]:
    points = list(points)
    for i, spec in enumerate(cars):
        if float(spec.max() - spec.min()) > 1e-8:
            continue
        y, x = points[i]
        found = False
        for dx in range(1, 12):
            cand = (y, min(x + dx, grab["width"] - 1))
            trial = grab["fn"](cand)
            if float(trial.max() - trial.min()) > 1e-8:
                cars[i] = trial
                points[i] = cand
                found = True
                break
        if not found:
            raise RuntimeError(f"could not find non-flat spectrum near {(y, x)}")
    return cars, points


def save_pack(folder: Path, cars: np.ndarray, axis: np.ndarray, coords: np.ndarray, nrb: np.ndarray | None, manifest: dict) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    np.save(folder / "CARS.npy", cars.astype(np.float32))
    np.save(folder / "axis.npy", axis.astype(np.float32))
    np.save(folder / "coords.npy", coords.astype(np.int32))
    if nrb is not None:
        np.save(folder / "nrb_ref.npy", nrb.astype(np.float32))
    (folder / "manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"wrote {folder.name}  CARS {cars.shape}  axis {axis[0]:.4g}–{axis[-1]:.4g}")


def build_dmso_pack(*, src: Path, out_name: str, first: tuple[int, int] | None, note: str) -> None:
    hy, wx, s_len = DMSO_SHAPE
    ref = np.loadtxt(USER_DATA / "DMSO_data" / "dmso_0p1_smoothed_nrb_reference.txt", comments="#", dtype=np.float32)
    if ref.shape[0] != s_len:
        raise ValueError(f"DMSO NRB/axis length {ref.shape[0]} != {s_len}")
    points = spatial_grid(hy, wx, N_EXAMPLES, first=first)
    cars = read_dmso_points(src, points, spectral_points=s_len, width=wx)
    cars, points = ensure_dynamic_range(
        cars,
        points,
        {"width": wx, "fn": lambda p, path=src: read_dmso_points(path, [p], s_len, wx)[0]},
    )
    save_pack(
        REAL_ROOT / out_name,
        cars,
        ref[:, 0].astype(np.float32),
        np.array(points, dtype=np.int32),
        ref[:, 1].astype(np.float32),
        {
            "name": out_name,
            "source_file": _rel(src),
            "n_examples": N_EXAMPLES,
            "native_len": int(s_len),
            "axis_unit": "cm^-1",
            "axis_kind": "wavenumber",
            "axis_source": "all real data/user_real_data/DMSO_data/dmso_0p1_smoothed_nrb_reference.txt (same 130-point instrument window)",
            "has_raman_gt": False,
            "layout": "TXT physical (Y,S,X); each saved row is one (y,x) spectrum of length 130",
            "coords_order": "y, x",
            "coords": [{"y": int(y), "x": int(x)} for y, x in points],
            "note": note,
        },
    )


def main() -> None:
    dmso_dilute = next((USER_DATA / "DMSO_data").glob("*0_1P*.txt"))
    # the neat DMSO file contains DMSOD6 but not 0_1P
    dmso_pure = next(
        p
        for p in (USER_DATA / "DMSO_data").glob("*.txt")
        if "0_1P" not in p.name and "nrb" not in p.name.lower()
    )

    build_dmso_pack(
        src=dmso_dilute,
        out_name="DMSO_examples",
        first=(176, 38),
        note="0.1% DMSO-d6 map. No paired Raman GT.",
    )
    build_dmso_pack(
        src=dmso_pure,
        out_name="DMSO_pure_examples",
        first=None,
        note="Neat/pure DMSO-d6 map (filename without 0_1P). No paired Raman GT. Wavenumber axis reused from the companion 130-point reference.",
    )

    cell_path = USER_DATA / "cell_data" / "cells.tif"
    cell_ref = np.loadtxt(USER_DATA / "cell_data" / "cells nrb ref.txt", dtype=np.float32)
    s_cell, h_cell, w_cell = CELL_SHAPE
    cube = tifffile.memmap(cell_path)
    if tuple(cube.shape) != CELL_SHAPE:
        raise ValueError(f"cells.tif shape {cube.shape}, expected {CELL_SHAPE}")
    points = spatial_grid(h_cell, w_cell, N_EXAMPLES, first=(245, 154))
    cars = np.stack([np.asarray(cube[:, y, x], dtype=np.float32) for y, x in points])
    cars, points = ensure_dynamic_range(
        cars,
        points,
        {"width": w_cell, "fn": lambda p: np.asarray(cube[:, p[0], p[1]], dtype=np.float32)},
    )
    save_pack(
        REAL_ROOT / "cell_examples",
        cars,
        np.arange(s_cell, dtype=np.float32),
        np.array(points, dtype=np.int32),
        cell_ref[:, 1].astype(np.float32) if cell_ref.shape[0] == s_cell else None,
        {
            "name": "cell_examples",
            "source_file": _rel(cell_path),
            "n_examples": N_EXAMPLES,
            "native_len": int(s_cell),
            "axis_unit": "spectral index",
            "axis_kind": "channel_index",
            "has_raman_gt": False,
            "layout": "TIFF (S,Y,X)=(200,400,400)",
            "coords_order": "y, x",
            "coords": [{"y": int(y), "x": int(x)} for y, x in points],
            "note": "No paired Raman GT and no physical wavenumber.",
        },
    )


if __name__ == "__main__":
    main()
