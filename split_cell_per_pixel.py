# -*- coding: utf-8 -*-
"""Sample pixels of cells.tif without replacement into CARS-only train/val/test packs (no Raman GT)."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import tifffile

from machine_config import real_root

# =============================================================================
# Settings
# =============================================================================
SEED = 42

# Expected layout of cells.tif: (S, Y, X). A different shape aborts (no silent transpose).
EXPECTED_CUBE_SHAPE = (200, 400, 400)  # (S, Y, X)

# Sample sizes (N_TRAIN + N_VAL + N_TEST == N_TOTAL), drawn from non-flat pixels only.
N_TOTAL = 50_000
N_TRAIN = 40_000
N_VAL = 5_000
N_TEST = 5_000

# Pixels whose spectrum has max - min below this value are treated as empty and skipped.
FLAT_THRESHOLD = 1e-8

REPO = Path(__file__).resolve().parent
REAL_ROOT = real_root()  # configured in machine_config.py
CELL_TIF = REAL_ROOT / "user_real_data" / "cell_data" / "cells.tif"
# Instrument NRB / axis reference; falls back to cell_examples/nrb_ref.npy if missing.
NRB_TXT = REAL_ROOT / "user_real_data" / "cell_data" / "cells nrb ref.txt"
NRB_NPY_FALLBACK = REAL_ROOT / "cell_examples" / "nrb_ref.npy"


def resolve_output_dir(repo: Path) -> Path:
    """Use an existing cell_per_pixel folder if found, else create one at the repo root."""
    candidates = (
        repo / "cell_per_pixel",
        REAL_ROOT / "cell_per_pixel",
        REAL_ROOT / "user_real_data" / "cell_per_pixel",
    )
    for path in candidates:
        if path.is_dir():
            return path
    out = repo / "cell_per_pixel"
    out.mkdir(parents=True, exist_ok=True)
    return out


def rel_posix(path: Path) -> str:
    try:
        return path.resolve().relative_to(REPO).as_posix()
    except ValueError:
        return str(path)


def open_cube(path: Path) -> np.memmap:
    if not path.is_file():
        raise FileNotFoundError(f"cells.tif not found: {path}")
    cube = tifffile.memmap(path)
    shape = tuple(int(x) for x in cube.shape)
    if shape != EXPECTED_CUBE_SHAPE:
        raise ValueError(
            f"cells.tif shape {shape} != expected {EXPECTED_CUBE_SHAPE}. "
            "Aborting without transpose or reshape."
        )
    return cube


def load_axis_and_nrb(s_len: int) -> tuple[np.ndarray, np.ndarray | None, dict]:
    """Axis defaults to 0..S-1; the NRB is written only if its length equals S."""
    axis = np.arange(s_len, dtype=np.float32)
    meta: dict = {
        "axis_kind": "channel_index",
        "axis_unit": "spectral index",
        "axis_source": "np.arange(S); cell cube has no physical wavenumber in this repo",
        "nrb_ref": None,
        "nrb_source": None,
        "nrb_txt_found": False,
    }

    nrb: np.ndarray | None = None
    if NRB_TXT.is_file():
        meta["nrb_txt_found"] = True
        ref = np.loadtxt(NRB_TXT, comments="#", dtype=np.float32)
        nrb, axis, extra = _parse_nrb_array(ref, s_len, axis, source=rel_posix(NRB_TXT))
        meta.update(extra)
    elif NRB_NPY_FALLBACK.is_file():
        # cell_examples/nrb_ref.npy is the same reference, already extracted.
        ref = np.load(NRB_NPY_FALLBACK)
        nrb, axis, extra = _parse_nrb_array(
            ref,
            s_len,
            axis,
            source=rel_posix(NRB_NPY_FALLBACK) + " (fallback; cells nrb ref.txt missing)",
        )
        meta.update(extra)
        if nrb is not None:
            print(
                f"warning: {rel_posix(NRB_TXT)} not found; "
                f"using {rel_posix(NRB_NPY_FALLBACK)} as nrb_ref"
            )
    else:
        print(f"warning: no NRB reference found (looked for {rel_posix(NRB_TXT)})")

    if nrb is not None:
        meta["nrb_ref"] = rel_posix(NRB_TXT) if NRB_TXT.is_file() else meta.get("nrb_source")
    return axis.astype(np.float32, copy=False), nrb, meta


def _parse_nrb_array(
    ref: np.ndarray,
    s_len: int,
    axis: np.ndarray,
    *,
    source: str,
) -> tuple[np.ndarray | None, np.ndarray, dict]:
    extra = {"nrb_source": None}
    arr = np.asarray(ref, dtype=np.float32)
    nrb: np.ndarray | None = None
    if arr.ndim == 1:
        if arr.shape[0] != s_len:
            print(f"warning: NRB {source} length {arr.shape[0]} != {s_len}; not copied")
            return None, axis, extra
        nrb = arr
    elif arr.ndim == 2 and arr.shape[0] == s_len:
        if arr.shape[1] >= 2:
            col0 = arr[:, 0]
            # a first column that is not 0..S-1 is treated as a physical axis
            if not np.allclose(col0, np.arange(s_len, dtype=np.float32)):
                axis = col0.astype(np.float32, copy=False)
                extra["axis_kind"] = "from_nrb_ref_col0"
                extra["axis_unit"] = "from_nrb_ref"
                extra["axis_source"] = source + " column 0"
            nrb = arr[:, 1]
        else:
            nrb = arr[:, 0]
    else:
        print(f"warning: NRB {source} shape {arr.shape} does not match length {s_len}; not copied")
        return None, axis, extra
    extra["nrb_source"] = source
    return nrb.astype(np.float32, copy=False), axis, extra


def nonflat_mask(cube: np.memmap, threshold: float) -> np.ndarray:
    """Row-wise scan of the memmap: (y, x) is valid if its spectral peak-to-peak >= threshold."""
    _s_len, height, width = (int(x) for x in cube.shape)
    mask = np.empty((height, width), dtype=bool)
    for y in range(height):
        # one row at a time: cube[:, y, :] -> (S, X)
        sl = np.asarray(cube[:, y, :], dtype=np.float32)
        mask[y] = (sl.max(axis=0) - sl.min(axis=0)) >= threshold
    return mask


def sample_coords(
    mask: np.ndarray,
    n_total: int,
    rng: np.random.Generator,
) -> np.ndarray:
    ys, xs = np.nonzero(mask)
    n_valid = int(ys.size)
    n_pixels = int(mask.size)
    if n_valid < n_total:
        raise RuntimeError(
            f"only {n_valid} non-flat pixels (max-min >= {FLAT_THRESHOLD}) "
            f"out of {n_pixels}; need N_TOTAL={n_total}"
        )
    pick = rng.choice(n_valid, size=n_total, replace=False)
    return np.stack([ys[pick], xs[pick]], axis=1).astype(np.int32, copy=False)


def extract_spectra(cube: np.memmap, coords: np.ndarray) -> np.ndarray:
    """Read spectra grouped by row: (N, 2) coords -> (N, S) float32."""
    s_len = int(cube.shape[0])
    n = int(coords.shape[0])
    out = np.empty((n, s_len), dtype=np.float32)
    order = np.argsort(coords[:, 0], kind="mergesort")
    ys = coords[order, 0]
    xs = coords[order, 1]
    start = 0
    while start < n:
        y = int(ys[start])
        end = start + 1
        while end < n and int(ys[end]) == y:
            end += 1
        sl = np.asarray(cube[:, y, :], dtype=np.float32)
        out[order[start:end]] = sl[:, xs[start:end]].T
        start = end
    return out


def _coord_set(coords: np.ndarray) -> set[tuple[int, int]]:
    return {(int(y), int(x)) for y, x in coords}


def verify_splits(
    packs: dict[str, tuple[np.ndarray, np.ndarray]],
    axis: np.ndarray,
    nrb: np.ndarray | None,
    s_len: int,
    height: int,
    width: int,
) -> None:
    expected = {"train": N_TRAIN, "val": N_VAL, "test": N_TEST}
    sets: dict[str, set[tuple[int, int]]] = {}
    for name, n_exp in expected.items():
        cars, coords = packs[name]
        if cars.shape != (n_exp, s_len):
            raise RuntimeError(f"{name} CARS shape {cars.shape} != {(n_exp, s_len)}")
        if coords.shape != (n_exp, 2):
            raise RuntimeError(f"{name} coords shape {coords.shape} != {(n_exp, 2)}")
        if cars.dtype != np.float32:
            raise RuntimeError(f"{name} CARS dtype {cars.dtype} != float32")
        if coords.dtype != np.int32:
            raise RuntimeError(f"{name} coords dtype {coords.dtype} != int32")
        if not np.isfinite(cars).all():
            raise RuntimeError(f"{name} CARS contains non-finite values")
        if np.any(coords[:, 0] < 0) or np.any(coords[:, 0] >= height):
            raise RuntimeError(f"{name} y out of range")
        if np.any(coords[:, 1] < 0) or np.any(coords[:, 1] >= width):
            raise RuntimeError(f"{name} x out of range")
        ptp = cars.max(axis=1) - cars.min(axis=1)
        if np.any(ptp < FLAT_THRESHOLD):
            raise RuntimeError(f"{name} still contains spatially flat spectra")
        keyset = _coord_set(coords)
        if len(keyset) != n_exp:
            raise RuntimeError(f"{name} has duplicate (y, x)")
        sets[name] = keyset
    if sets["train"] & sets["val"] or sets["train"] & sets["test"] or sets["val"] & sets["test"]:
        raise RuntimeError("coordinate overlap across train/val/test")
    if axis.shape != (s_len,) or not np.isfinite(axis).all():
        raise RuntimeError(f"axis invalid: shape {axis.shape}")
    if nrb is not None and (nrb.shape != (s_len,) or not np.isfinite(nrb).all()):
        raise RuntimeError(f"nrb_ref invalid: shape {None if nrb is None else nrb.shape}")


def save_pack(
    out_dir: Path,
    packs: dict[str, tuple[np.ndarray, np.ndarray]],
    axis: np.ndarray,
    nrb: np.ndarray | None,
    manifest: dict,
) -> list[str]:
    written: list[str] = []
    for split, (cars, coords) in packs.items():
        folder = out_dir / split
        folder.mkdir(parents=True, exist_ok=True)
        np.save(folder / "CARS.npy", cars.astype(np.float32, copy=False))
        np.save(folder / "coords.npy", coords.astype(np.int32, copy=False))
        written.extend([f"{split}/CARS.npy", f"{split}/coords.npy"])
    np.save(out_dir / "axis.npy", axis.astype(np.float32, copy=False))
    written.append("axis.npy")
    if nrb is not None:
        np.save(out_dir / "nrb_ref.npy", nrb.astype(np.float32, copy=False))
        written.append("nrb_ref.npy")
    (out_dir / "manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    written.append("manifest.json")
    return written


def verify_files_on_disk(out_dir: Path, written: list[str], packs: dict[str, tuple[np.ndarray, np.ndarray]]) -> None:
    missing = [name for name in written if not (out_dir / name).is_file()]
    if missing:
        raise RuntimeError(f"missing files on disk: {missing}")
    for split, (cars, coords) in packs.items():
        disk_cars = np.load(out_dir / split / "CARS.npy")
        disk_coords = np.load(out_dir / split / "coords.npy")
        if disk_cars.shape != cars.shape or disk_coords.shape != coords.shape:
            raise RuntimeError(f"on-disk shape mismatch in {split}")
        if not np.array_equal(disk_coords, coords):
            raise RuntimeError(f"on-disk coords mismatch in {split}")


def _range_str(arr: np.ndarray) -> str:
    return f"[{float(arr.min()):.6g}, {float(arr.max()):.6g}]"


def main() -> None:
    if N_TRAIN + N_VAL + N_TEST != N_TOTAL:
        raise AssertionError(
            f"N_TRAIN+N_VAL+N_TEST ({N_TRAIN + N_VAL + N_TEST}) != N_TOTAL ({N_TOTAL})"
        )

    out_dir = resolve_output_dir(REPO)
    print(f"output dir: {out_dir}")
    print(f"source: {CELL_TIF}")

    cube = open_cube(CELL_TIF)
    s_len, height, width = (int(x) for x in cube.shape)
    n_pixels = height * width
    if N_TOTAL > n_pixels:
        raise AssertionError(f"N_TOTAL={N_TOTAL} > n_pixels={n_pixels}")

    print(
        f"cube memmap shape={tuple(cube.shape)} dtype={cube.dtype} "
        f"n_pixels={n_pixels}"
    )

    print("scanning non-flat pixels ...")
    mask = nonflat_mask(cube, FLAT_THRESHOLD)
    n_valid = int(mask.sum())
    n_flat = n_pixels - n_valid
    print(f"valid pixels: {n_valid}  flat/skipped: {n_flat}")

    rng = np.random.default_rng(SEED)
    coords_all = sample_coords(mask, N_TOTAL, rng)
    coords_train = coords_all[:N_TRAIN]
    coords_val = coords_all[N_TRAIN : N_TRAIN + N_VAL]
    coords_test = coords_all[N_TRAIN + N_VAL :]

    print("extracting spectra ...")
    cars_train = extract_spectra(cube, coords_train)
    cars_val = extract_spectra(cube, coords_val)
    cars_test = extract_spectra(cube, coords_test)
    packs = {
        "train": (cars_train, coords_train),
        "val": (cars_val, coords_val),
        "test": (cars_test, coords_test),
    }

    axis, nrb, nrb_meta = load_axis_and_nrb(s_len)
    verify_splits(packs, axis, nrb, s_len, height, width)

    files_meta: dict[str, dict] = {
        "train/CARS.npy": {"shape": [N_TRAIN, s_len], "dtype": "float32"},
        "train/coords.npy": {"shape": [N_TRAIN, 2], "dtype": "int32", "columns": "y, x"},
        "val/CARS.npy": {"shape": [N_VAL, s_len], "dtype": "float32"},
        "val/coords.npy": {"shape": [N_VAL, 2], "dtype": "int32", "columns": "y, x"},
        "test/CARS.npy": {"shape": [N_TEST, s_len], "dtype": "float32"},
        "test/coords.npy": {"shape": [N_TEST, 2], "dtype": "int32", "columns": "y, x"},
        "axis.npy": {"shape": [s_len], "dtype": "float32"},
        "manifest.json": {"dtype": "json"},
    }
    if nrb is not None:
        files_meta["nrb_ref.npy"] = {"shape": [s_len], "dtype": "float32"}

    manifest = {
        "name": "cell_per_pixel",
        "source_path": rel_posix(CELL_TIF),
        "cube_shape": [s_len, height, width],
        "cube_dtype": str(cube.dtype),
        "layout": "TIFF (S,Y,X)=(200,400,400); each saved row is cube[:, y, x]",
        "coords_order": "y, x",
        "seed": SEED,
        "n_train": N_TRAIN,
        "n_val": N_VAL,
        "n_test": N_TEST,
        "n_total": N_TOTAL,
        "n_pixels": n_pixels,
        "n_valid_pixels": n_valid,
        "n_flat_skipped": n_flat,
        "flat_threshold": FLAT_THRESHOLD,
        "wave_length": s_len,
        "spectral_points": s_len,
        "has_raman_gt": False,
        "note": (
            "Real CARS-only cell map. No paired Raman ground truth was written. "
            "Do not feed this folder to dataset.get_dataset() (it expects CARS_synthetic.npy pairs)."
        ),
        "dtypes": {"CARS": "float32", "coords": "int32", "axis": "float32", "nrb_ref": "float32"},
        "files": files_meta,
        **nrb_meta,
    }

    written = save_pack(out_dir, packs, axis, nrb, manifest)
    verify_files_on_disk(out_dir, written, packs)

    print("--- verification passed ---")
    for split, (cars, coords) in packs.items():
        ptp = cars.max(axis=1) - cars.min(axis=1)
        print(
            f"{split:5s}  CARS {tuple(cars.shape)} {cars.dtype}  "
            f"value {_range_str(cars)}  per-spec ptp {_range_str(ptp)}  "
            f"coords {tuple(coords.shape)} {coords.dtype}  "
            f"y {_range_str(coords[:, 0])}  x {_range_str(coords[:, 1])}"
        )
    print(f"axis {tuple(axis.shape)} {_range_str(axis)}")
    if nrb is not None:
        print(f"nrb  {tuple(nrb.shape)} {_range_str(nrb)}")
    else:
        print("nrb  (not written)")
    print("files:")
    for name in written:
        path = out_dir / name
        print(f"  {name:22s}  {path.stat().st_size} bytes")


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        raise
