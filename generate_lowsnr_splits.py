# -*- coding: utf-8 -*-
"""Generate synthetic CARS / Raman datasets (train / test split + manifest.json).

Modes:
  physical + --noise-mode fresh (default)
      One folder, e.g. `all synthetic data/data_synthetic_phys_eps0p002-0p03_pk1-6_n0-0p002c_nwl200_fwhm6-30ch/`, with
      CARS_clean_*.npy (noise-free; noise is drawn fresh at training time from manifest["noise_model"]),
      CARS_*.npy (one fixed noisy realisation, used for the test split), Raman / NRB_amplitude / epsilon / scale /
      n_peaks / noise_std. Split policy "head_tail": train = first n_train, test = last n_test.
  + --n-train N          nested extension of the training set (`_tr10k`); base train/test spectra stay bit-identical.
  + --noise-bank BANK    empirical noise bank from real_noise_bank.py (`_nbank-{name}`); clean spectra identical to the
                         parametric-noise dataset, only the noise differs. The bank file is copied into the dataset folder.
  physical + --noise-mode baked   v1 behaviour: one folder per noise level, noise baked in.
  legacy                          original 4 eps x 4 noise grid, GT = Im(chi) shape only.

Example (the dataset used for the 1D results):
  python generate_lowsnr_splits.py --wave-points 200 --n-train 10000 --noise-bank "all real data/noise_bank_cells.npz"
"""
from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

import numpy as np

from data_generation import (
    NOISE_BANK_KIND,
    NOISE_BANK_SCALE_RANGE,
    WAVE_POINTS,
    amplitude_settings,
    generate_batch,
    generate_batch_physical,
    linewidth_folder_suffix,
    linewidth_settings,
    noise_model_settings,
    nwl_folder_suffix,
    physical_combo_folder,
    physical_v2_folder,
    sample_noise,
    set_amplitude,
    set_linewidth,
    set_noise_model,
    set_wave_points,
    train_size_token,
)
from machine_config import synthetic_root

REPO = Path(__file__).resolve().parent
SYNTHETIC_ROOT = synthetic_root()  # configured in machine_config.py
# legacy: 1000 train + 1000 test per folder
N_TRAIN = 1000
N_TEST = 1000
# physical: base dataset size
N_TRAIN_PHYSICAL = 4000
N_TEST_PHYSICAL = 1000
# Polynomial degree used by the original RamPINN generator
DEGREE = 7

# Noise levels (shared by legacy and physical-baked)
_NOI = ((0.000, "0p000"), (0.001, "0p001"), (0.002, "0p002"), (0.005, "0p005"))
# legacy: 4 eps x 4 noise grid
_EPS = ((0.01, "0p01"), (0.02, "0p02"), (0.05, "0p05"), (0.1, "0p1"))
COMBOS = [
    {
        "epsilon": ev,
        "noise_std": nv,
        "seed": 27 + i,
        "folder": f"data_synthetic_eps{et}_n{nt}",
    }
    for i, ((ev, et), (nv, nt)) in enumerate((e, n) for e in _EPS for n in _NOI)
]
# physical-baked: one dataset per noise level
PHYSICAL_COMBOS = [
    {"noise_std": nv, "noise_token": nt, "seed": 101 + i}
    for i, (nv, nt) in enumerate(_NOI)
]
# physical v2: clean spectra use SEED_V2; the fixed noise realisation uses an independent Generator(SEED_V2 + offset).
SEED_V2 = 201
NOISE_SEED_OFFSET = 100_000

# Manifest keys compared before overwriting an existing folder.
_GUARD_KEYS = ("amplitude", "linewidth", "noise_std", "degree", "seed", "n_train", "n_test", "wave_points",
               "noise_model", "noise_mode", "split_policy", "nested")
# Arrays compared bit-wise in the nested-extension check
_NESTED_CHECK_STEMS = ("CARS", "CARS_clean", "Raman", "NRB_amplitude", "epsilon", "scale", "n_peaks", "noise_std")


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Generate low-SNR synthetic CARS/Raman train/test splits."
    )
    parser.add_argument(
        "-n",
        "--wave-points",
        "--n-wl",
        dest="wave_points",
        type=int,
        default=None,
        help=(
            "spectral length (default: data_generation.WAVE_POINTS, currently 1000). "
            "Example: --wave-points 200 writes to *_nwl200/ and leaves 1000-point folders intact."
        ),
    )
    parser.add_argument(
        "--linewidth-mode",
        dest="linewidth_mode",
        choices=("channels", "legacy"),
        default=None,
        help=(
            "channels (default): Raman FWHM sampled in channels (data_generation.LINEWIDTH_FWHM_CH), "
            "folders get a _fwhm{lo}-{hi}ch suffix. legacy: old g~U(0.001,0.008) spikes, no suffix."
        ),
    )
    parser.add_argument(
        "--fwhm-ch",
        dest="fwhm_ch",
        nargs=2,
        type=float,
        metavar=("LO", "HI"),
        default=None,
        help="override LINEWIDTH_FWHM_CH, e.g. --fwhm-ch 6 30 (channels mode only).",
    )
    parser.add_argument(
        "--amplitude-mode",
        dest="amplitude_mode",
        choices=("physical", "legacy"),
        default=None,
        help="physical (default): per-spectrum eps/s, GT=sqrt(2sK)*eps*Im(chi), one folder per noise level. "
        "legacy: fixed eps per folder, GT=Im(chi) shape only (old 16-folder grid).",
    )
    parser.add_argument("--eps-range", dest="eps_range", nargs=2, type=float, metavar=("LO", "HI"), default=None,
                        help="physical: override EPSILON_RANGE (log-uniform), e.g. --eps-range 0.004 0.03")
    parser.add_argument("--scale-range", dest="scale_range", nargs=2, type=float, metavar=("LO", "HI"), default=None,
                        help="physical: override SCALE_RANGE (uniform), e.g. --scale-range 0.85 1.25")
    parser.add_argument("--intensity-scale", dest="intensity_scale", type=float, default=None,
                        help="physical: override INTENSITY_SCALE (global K aligning synthetic level to the lab's raw CARS)")
    parser.add_argument("--noise-mode", dest="noise_mode", choices=("fresh", "baked"), default=None,
                        help="physical only. fresh (default): one folder with noise-free CARS_clean_*.npy (noise drawn per sample "
                        "at training time) plus one fixed noisy realisation CARS_*.npy for evaluation. "
                        "baked: v1 behaviour, one folder per noise level with noise baked in.")
    parser.add_argument("--noise-std-range", dest="noise_std_range", nargs=2, type=float, metavar=("LO", "HI"), default=None,
                        help="fresh: total noise std ~ U(LO, HI) per draw (data_generation.NOISE_STD_RANGE, default 0 0.002)")
    parser.add_argument("--white-noise", dest="white_noise", action="store_true",
                        help="fresh: white noise only (disable the measured band-pass / low-frequency components; ablation)")
    parser.add_argument("--n-peaks", dest="n_peaks", nargs=2, type=int, metavar=("LO", "HI"), default=None,
                        help="channels linewidth mode: number of Lorentzians per spectrum ~ U{LO..HI} (default 1 6)")
    parser.add_argument("--noise-bank", dest="noise_bank", default=None,
                        help="physical fresh only: use an empirical noise bank (.npz from real_noise_bank.py) instead of the "
                        "parametric noise model; folder / tag get _nbank-{name}; the bank file is copied into the dataset folder")
    parser.add_argument("--bank-scale", dest="bank_scale", nargs=2, type=float, metavar=("LO", "HI"), default=None,
                        help="with --noise-bank: each training draw is a bank row times U(LO, HI) (default 0.5 1.5)")
    parser.add_argument("--n-train", dest="train_total", type=int, default=None,
                        help="physical fresh only: extend the training set to N spectra by nesting. The base dataset's "
                        "training spectra (first 4000) and test spectra (1000, incl. the fixed noise realisation) are kept "
                        "bit-identical; folder / tag get a _tr{N} token (10000 -> _tr10k).")
    parser.add_argument("--force", action="store_true",
                        help="overwrite an existing folder even if its manifest settings differ (default: refuse)")
    return parser.parse_args(argv)


def _split_arrays(arrays: dict[str, np.ndarray], n_train: int) -> dict[str, np.ndarray]:
    """{name: full} -> {name_synthetic, name_train, name_test} (train = [:n_train])."""
    out = {}
    for name, arr in arrays.items():
        out[f"{name}_synthetic"] = arr
        out[f"{name}_train"] = arr[:n_train]
        out[f"{name}_test"] = arr[n_train:]
    return out


def _check_overwrite(folder: Path, meta: dict, force: bool) -> None:
    """Refuse to overwrite a folder whose manifest has different key settings (unless force)."""
    mf = folder / "manifest.json"
    if force or not mf.is_file():
        return
    old = json.loads(mf.read_text(encoding="utf-8"))
    diffs = {k: (old.get(k), meta.get(k)) for k in _GUARD_KEYS if old.get(k) != meta.get(k)}
    if diffs:
        raise FileExistsError(
            f"{folder} already exists with different settings {diffs}. "
            "Change the settings back, pick a different folder (eps range is in the name), or pass --force."
        )


def save_split(folder: Path, arrays: dict[str, np.ndarray], meta: dict, *, force: bool = False) -> None:
    """Write `{name}_synthetic/_train/_test.npy` for every array plus manifest.json."""
    _check_overwrite(folder, meta, force)
    folder.mkdir(parents=True, exist_ok=True)
    files = {}
    for name, arr in _split_arrays(arrays, int(meta["n_train"])).items():
        np.save(folder / f"{name}.npy", arr)
        files[f"{name}.npy"] = list(arr.shape)
    meta = dict(meta)
    meta["files"] = files
    (folder / "manifest.json").write_text(
        json.dumps(meta, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )


def _common_meta(n_wl: int, suffix: str, n_train: int, n_test: int, noise_std: float, seed: int) -> dict:
    return {
        "noise_std": float(noise_std),
        "degree": DEGREE,
        "seed": int(seed),
        "n_train": int(n_train),
        "n_test": int(n_test),
        "n_total": int(n_train + n_test),
        "wave_points": int(n_wl),
        "folder_suffix": suffix,
        "linewidth": linewidth_settings(),
        "amplitude": amplitude_settings(),
        "split": (
            "*_synthetic.npy[:n_train] = train, [n_train:] = test "
            "(same as original RamPINN / test_models test slice; n_train is sample count, not n_wl)"
        ),
        "envelope": "random family among polynomial/gaussians/sinusoid/knots; ENVELOPE_FLOOR applied",
        "dtype": "float32",
    }


def _finite32(name: str, arr: np.ndarray, shape: tuple) -> np.ndarray:
    arr = arr.astype(np.float32)
    if arr.shape != shape:
        raise RuntimeError(f"{name}: unexpected shape {arr.shape}, expected {shape}")
    if not np.isfinite(arr).all():
        raise RuntimeError(f"{name}: non-finite values")
    return arr


def _check_nested_against_base(base_folder: Path, arrays: dict[str, np.ndarray], meta: dict, n_tr: int, n_te: int) -> str:
    """Nested dataset vs the base dataset on disk: first n_tr train and all n_te test spectra must be bit-identical.

    Skipped if the base is absent or was generated with different settings; raises if settings match but data differ.
    """
    mf = base_folder / "manifest.json"
    if not mf.is_file():
        return f"base dataset {base_folder.name} not on disk; nested check skipped"
    base = json.loads(mf.read_text(encoding="utf-8"))
    keys = ("amplitude", "linewidth", "noise_model", "degree", "seed", "wave_points", "noise_mode", "split_policy")
    # Round-trip through JSON so types match the manifest on disk (tuple -> list).
    cur = json.loads(json.dumps({k: meta.get(k) for k in keys}))
    diffs = [k for k in keys if base.get(k) != cur[k]]
    if diffs or int(base.get("n_train", -1)) != n_tr or int(base.get("n_test", -1)) != n_te:
        return f"base dataset {base_folder.name} has different settings ({diffs or 'n_train/n_test'}); nested check skipped"
    for stem in _NESTED_CHECK_STEMS:
        tr_base, te_base = np.load(base_folder / f"{stem}_train.npy"), np.load(base_folder / f"{stem}_test.npy")
        tr_new, te_new = arrays[stem][:n_tr], arrays[stem][-n_te:]
        if not (np.array_equal(tr_base, tr_new) and np.array_equal(te_base, te_new)):
            raise RuntimeError(
                f"nested check failed for {stem}: first {n_tr} training / {n_te} test spectra differ from {base_folder.name} "
                "although the generation settings match. The generator changed after the base dataset was written, so the "
                "two datasets are no longer comparable. Regenerate the base dataset first (same code), then extend."
            )
    return f"nested check vs {base_folder.name}: first {n_tr} train + {n_te} test spectra bit-identical ({len(_NESTED_CHECK_STEMS)} arrays)"


_CLEAN_STEMS = ("CARS_clean", "Raman", "NRB_amplitude", "epsilon", "scale", "n_peaks")


def _check_clean_against(other_folder: Path, arrays: dict[str, np.ndarray], meta: dict) -> str:
    """Noise-bank dataset vs the parametric-noise dataset of the same size: clean spectra / GT must be bit-identical."""
    mf = other_folder / "manifest.json"
    if not mf.is_file():
        return f"parametric-noise dataset {other_folder.name} not on disk; clean-spectra check skipped"
    other = json.loads(mf.read_text(encoding="utf-8"))
    keys = ("amplitude", "linewidth", "degree", "seed", "wave_points", "n_train", "n_test", "split_policy")
    cur = json.loads(json.dumps({k: meta.get(k) for k in keys}))
    diffs = [k for k in keys if other.get(k) != cur[k]]
    if diffs:
        return f"parametric-noise dataset {other_folder.name} has different settings ({diffs}); clean-spectra check skipped"
    for stem in _CLEAN_STEMS:
        if not np.array_equal(np.load(other_folder / f"{stem}_synthetic.npy"), arrays[stem]):
            raise RuntimeError(
                f"clean-spectra check failed for {stem}: differs from {other_folder.name} although the generation settings "
                "match. The noise-bank dataset would not be a 'same spectra, different noise' comparison; regenerate both with the same code."
            )
    return f"clean-spectra check vs {other_folder.name}: {len(_CLEAN_STEMS)} arrays bit-identical (only the noise differs)"


def main(
    wave_points: int | None = None,
    linewidth_mode: str | None = None,
    fwhm_ch: tuple[float, float] | None = None,
    amplitude_mode: str | None = None,
    eps_range: tuple[float, float] | None = None,
    scale_range: tuple[float, float] | None = None,
    intensity_scale: float | None = None,
    force: bool = False,
    root: Path | None = None,
    n_train: int | None = None,
    n_test: int | None = None,
    noise_mode: str | None = None,
    noise_std_range: tuple[float, float] | None = None,
    white_noise: bool = False,
    n_peaks: tuple[int, int] | None = None,
    train_total: int | None = None,
    noise_bank: str | Path | None = None,
    bank_scale: tuple[float, float] | None = None,
) -> list[Path]:
    """Generate the dataset(s); returns the written folders. root / n_train / n_test are for tests.

    train_total: nested training-set extension (physical fresh only). noise_bank: empirical noise bank .npz.
    """
    n_wl = int(WAVE_POINTS if wave_points is None else wave_points)
    set_wave_points(n_wl)
    lw = set_linewidth(mode=linewidth_mode, fwhm_ch=fwhm_ch, n_peaks=n_peaks)
    am = set_amplitude(mode=amplitude_mode, epsilon_range=eps_range, scale_range=scale_range,
                       intensity_scale=intensity_scale)
    out_root = SYNTHETIC_ROOT if root is None else Path(root)
    suffix = nwl_folder_suffix(n_wl) + linewidth_folder_suffix()
    print(f"linewidth settings: {lw}")
    print(f"amplitude settings: {am}")
    written: list[Path] = []

    mode = "fresh" if noise_mode is None else str(noise_mode)
    if mode not in ("fresh", "baked"):
        raise ValueError(f"noise_mode must be 'fresh' or 'baked', got {noise_mode!r}")
    if train_total is not None and not (am["amplitude_mode"] == "physical" and mode == "fresh"):
        raise ValueError("train_total / --n-train (nested training-set extension) is only supported for physical + --noise-mode fresh")
    if noise_bank is not None and not (am["amplitude_mode"] == "physical" and mode == "fresh"):
        raise ValueError("--noise-bank is only supported for physical + --noise-mode fresh")
    if noise_bank is not None and (noise_std_range is not None or white_noise):
        raise ValueError("--noise-bank replaces the parametric noise model; do not combine it with --noise-std-range / --white-noise")

    if am["amplitude_mode"] == "physical" and mode == "fresh":
        # ---- v2: clean CARS + one fixed noisy realisation, single folder ----
        bank = None
        if noise_bank is None:
            nm = set_noise_model(std_range=noise_std_range, colored=(False if white_noise else None))
        else:
            from real_noise_bank import load_noise_bank

            bank = load_noise_bank(noise_bank)
            if bank["train"].shape[1] != n_wl:
                raise ValueError(f"noise bank {noise_bank} has {bank['train'].shape[1]} channels, dataset has {n_wl}")
            lo_s, hi_s = (float(v) for v in (NOISE_BANK_SCALE_RANGE if bank_scale is None else bank_scale))
            if not (0.0 <= lo_s <= hi_s):
                raise ValueError(f"bank_scale must satisfy 0 <= lo <= hi, got {bank_scale}")
            nm = {
                "kind": NOISE_BANK_KIND,
                "bank_name": bank["meta"]["name"],
                "bank_file": "noise_bank.npz",
                "scale_range": [lo_s, hi_s],
                "test_scale": 1.0,
                "n_bank_train": int(bank["train"].shape[0]),
                "n_bank_test": int(bank["test"].shape[0]),
                "bank_meta": bank["meta"],
                "std_units": "raw CARS intensity (same units as the network input)",
            }
        n_tr = N_TRAIN_PHYSICAL if n_train is None else int(n_train)
        n_te = N_TEST_PHYSICAL if n_test is None else int(n_test)
        # Nested extension: generation order = base train -> base test -> extra train (same RNG stream),
        # stored order = [base train][extra train][base test], still head_tail.
        nested = train_total is not None and int(train_total) != n_tr
        if nested and int(train_total) < n_tr:
            raise ValueError(f"train_total={train_total} < base n_train={n_tr}: nested extension can only add training spectra")
        n_train_out = int(train_total) if nested else n_tr
        n_extra = n_train_out - n_tr
        n_gen = n_tr + n_te + n_extra
        print(f"noise model: { {k: v for k, v in nm.items() if k != 'bank_meta'} }")
        np.random.seed(SEED_V2)
        print(
            f"generating {n_gen} noise-free spectra  physical v2  eps~logU{tuple(am['epsilon_range'])}  "
            f"n_peaks~U{tuple(lw['n_peaks_range'])}  s~U{tuple(am['scale_range'])}  K={am['intensity_scale']}  "
            f"degree={DEGREE}  seed={SEED_V2}  n_wl={n_wl}"
            + (f"  nested: base {n_tr} train + {n_te} test, +{n_extra} train" if nested else "")
        )
        # noise_std=0.0 still consumes the white-noise random numbers (keeps the v1 RNG order).
        b = generate_batch_physical(size=n_gen, degree=DEGREE, noise_std=0.0, wave_points=n_wl)
        clean = b["cars"]
        rng = np.random.default_rng(SEED_V2 + NOISE_SEED_OFFSET)
        baked = np.empty_like(clean)
        sig = np.empty(n_gen)
        if bank is not None:
            # train rows: train bank x U(scale_range); test rows: held-out test bank x 1.0
            nm_train = {**nm, "_bank": bank["train"]}
            nm_test = {**nm, "_bank": bank["test"], "scale_range": [nm["test_scale"], nm["test_scale"]]}
        for i in range(n_gen):
            model_i = nm if bank is None else (nm_test if n_tr <= i < n_tr + n_te else nm_train)
            noise, sig[i] = sample_noise(n_wl, rng=rng, model=model_i, return_std=True)
            baked[i] = clean[i] + noise
        # generation order -> stored order (identity when not nested)
        order = np.concatenate([np.arange(n_tr), np.arange(n_tr + n_te, n_gen), np.arange(n_tr, n_tr + n_te)])
        n_total = n_gen
        arrays = {
            "CARS": _finite32("CARS", baked[order], (n_total, n_wl)),
            "CARS_clean": _finite32("CARS_clean", clean[order], (n_total, n_wl)),
            "Raman": _finite32("Raman", b["raman"][order], (n_total, n_wl)),
            "NRB_amplitude": _finite32("NRB_amplitude", b["nrb_amplitude"][order], (n_total, n_wl)),
            "epsilon": _finite32("epsilon", b["epsilon"][order], (n_total,)),
            "scale": _finite32("scale", b["scale"][order], (n_total,)),
            "n_peaks": _finite32("n_peaks", b["n_peaks"][order], (n_total,)),
            "noise_std": _finite32("noise_std", sig[order], (n_total,)),
        }
        folder = out_root / physical_v2_folder(n_wl, noise_model=nm, train_token=train_size_token(n_train_out) if nested else "")
        tag = folder.name[len("data_synthetic_"):-len(suffix)] if suffix else folder.name[len("data_synthetic_"):]
        meta = _common_meta(n_wl, suffix, n_train_out, n_te, 0.0, SEED_V2)
        meta["noise_std"] = None  # per-spectrum sigma in noise_std_*.npy
        meta["tag"] = tag
        meta["noise_mode"] = "fresh"
        meta["noise_model"] = nm
        meta["noise_seed_fixed_realisation"] = SEED_V2 + NOISE_SEED_OFFSET
        meta["split_policy"] = "head_tail"
        meta["split"] = (
            "head_tail: train = [:n_train], test = [n_train:] (train.py / train.ipynb / test_models all use exactly this). "
            "Training draws fresh noise from CARS_clean + noise_model on every sample; the test split uses the fixed "
            "realisation stored in CARS_*.npy."
        )
        noise_desc = (
            "n = a * (random row of the real noise bank, noise_bank.npz), a ~ U(scale_range); fixed test realisation uses the "
            "held-out test bank with a = test_scale" if bank is not None
            else "n ~ noise_model (total std ~ U(std_range), white + band-pass + low-frequency)"
        )
        meta["physics"] = (
            f"I = s*K*|E + eps*chi|^2/2 + n; {noise_desc}; "
            "Raman GT = sqrt(2*s*K)*eps*Im(chi); NRB_amplitude GT = sqrt(s*K/2)*E; chi = sum of n_peaks Lorentzians "
            "(max|chi|=1; n_peaks may be 0 -> chi = 0, GT = 0, eps recorded as 0), linewidth per manifest['linewidth']"
        )
        clean_msg = None
        if bank is not None:
            param_folder = out_root / physical_v2_folder(n_wl, noise_model=noise_model_settings(),
                                                         train_token=train_size_token(n_train_out) if nested else "")
            clean_msg = _check_clean_against(param_folder, arrays, meta)
        if nested:
            base_folder_name = physical_v2_folder(n_wl, noise_model=nm)
            meta["nested"] = {
                "base_tag": base_folder_name[len("data_synthetic_"):-len(suffix)] if suffix else base_folder_name[len("data_synthetic_"):],
                "base_n_train": int(n_tr),
                "base_n_test": int(n_te),
                "n_extra_train": int(n_extra),
                "generation_order": f"base train [0:{n_tr}] -> base test [{n_tr}:{n_tr + n_te}] -> extra train [{n_tr + n_te}:{n_gen}] "
                                    "(same seed / RNG stream for noise-free spectra and for the fixed noise realisation)",
                "stored_order": f"train = [base train {n_tr}][extra train {n_extra}], test = [base test {n_te}]",
                "guarantee": "training spectra [:base_n_train] and all test spectra are bit-identical to the base dataset",
            }
            # Check before writing, so no inconsistent "nested" folder is left behind.
            nested_msg = _check_nested_against_base(out_root / base_folder_name, arrays, meta, n_tr, n_te)
        save_split(folder, arrays, meta, force=force)
        if bank is not None:
            # The bank travels with the dataset folder; dataset.get_dataset reads it from there.
            shutil.copy2(noise_bank, folder / nm["bank_file"])
        written.append(folder)
        n_empty = int((arrays["n_peaks"] == 0).sum())
        print(
            f"  wrote {folder.name}\n  tag (TRAIN_SPLIT / DATA_SOURCE) = {tag}\n"
            f"  train/test = {n_train_out}/{n_te}  "
            f"CARS[{arrays['CARS'].min():.4g}, {arrays['CARS'].max():.4g}]  "
            f"Raman max p5–p95 [{np.percentile(arrays['Raman'].max(1), 5):.4g}, {np.percentile(arrays['Raman'].max(1), 95):.4g}]  "
            f"empty spectra {n_empty}/{n_total}  noise σ_n mean {arrays['noise_std'].mean():.5f}"
        )
        if nested:
            print("  " + nested_msg)
        if clean_msg:
            print("  " + clean_msg)
        return written

    if am["amplitude_mode"] == "physical":
        n_tr = N_TRAIN_PHYSICAL if n_train is None else int(n_train)
        n_te = N_TEST_PHYSICAL if n_test is None else int(n_test)
        n_total = n_tr + n_te
        for combo in PHYSICAL_COMBOS:
            np.random.seed(int(combo["seed"]))
            print(
                f"generating {n_total} spectra  physical  noise_std={combo['noise_std']}  "
                f"eps~logU{tuple(am['epsilon_range'])}  s~U{tuple(am['scale_range'])}  K={am['intensity_scale']}  "
                f"degree={DEGREE}  seed={combo['seed']}  n_wl={n_wl}"
            )
            b = generate_batch_physical(size=n_total, degree=DEGREE, noise_std=float(combo["noise_std"]), wave_points=n_wl)
            arrays = {
                "CARS": _finite32("CARS", b["cars"], (n_total, n_wl)),
                "Raman": _finite32("Raman", b["raman"], (n_total, n_wl)),
                "NRB_amplitude": _finite32("NRB_amplitude", b["nrb_amplitude"], (n_total, n_wl)),
                "epsilon": _finite32("epsilon", b["epsilon"], (n_total,)),
                "scale": _finite32("scale", b["scale"], (n_total,)),
            }
            folder = out_root / physical_combo_folder(combo["noise_token"], n_wl)  # name already has all suffixes
            meta = _common_meta(n_wl, suffix, n_tr, n_te, combo["noise_std"], combo["seed"])
            meta["physics"] = (
                "I = s*K*|E + eps*chi|^2/2 + N(0, noise_std^2); Raman GT = sqrt(2*s*K)*eps*Im(chi); "
                "NRB_amplitude GT = sqrt(s*K/2)*E; chi = sum of Lorentzians (max|chi|=1), linewidth per manifest['linewidth']"
            )
            save_split(folder, arrays, meta, force=force)
            written.append(folder)
            print(
                f"  wrote {folder.name}  CARS[{arrays['CARS'].min():.4g}, {arrays['CARS'].max():.4g}]  "
                f"Raman max[{np.percentile(arrays['Raman'].max(1), 5):.4g}, {np.percentile(arrays['Raman'].max(1), 95):.4g}] (p5–p95)  "
                f"eps[{arrays['epsilon'].min():.4g}, {arrays['epsilon'].max():.4g}]"
            )
        return written

    # ---- legacy ----
    n_tr = N_TRAIN if n_train is None else int(n_train)
    n_te = N_TEST if n_test is None else int(n_test)
    n_total = n_tr + n_te
    for combo in COMBOS:
        np.random.seed(int(combo["seed"]))
        print(
            f"generating {n_total} spectra  legacy  "
            f"epsilon={combo['epsilon']}  noise_std={combo['noise_std']}  "
            f"degree={DEGREE}  seed={combo['seed']}  n_wl={n_wl}  linewidth={lw['linewidth_mode']}"
        )
        cars, raman = generate_batch(
            size=n_total,
            degree=DEGREE,
            epsilon=float(combo["epsilon"]),
            noise_std=float(combo["noise_std"]),
            wave_points=n_wl,
        )
        arrays = {
            "CARS": _finite32("CARS", cars, (n_total, n_wl)),
            "Raman": _finite32("Raman", raman, (n_total, n_wl)),
        }
        folder = out_root / f"{combo['folder']}{suffix}"
        meta = _common_meta(n_wl, suffix, n_tr, n_te, combo["noise_std"], combo["seed"])
        meta["epsilon"] = combo["epsilon"]
        meta["physics"] = (
            "I = |E + eps * chi3|^2 / 2 + N(0, noise_std^2); GT = Im(chi3); "
            "chi3 = sum of Lorentzians, linewidth per manifest['linewidth']"
        )
        save_split(folder, arrays, meta, force=force)
        written.append(folder)
        print(
            f"  wrote {folder.name}  "
            f"CARS[{arrays['CARS'].min():.4g}, {arrays['CARS'].max():.4g}]  "
            f"Raman[{arrays['Raman'].min():.4g}, {arrays['Raman'].max():.4g}]"
        )
    return written


if __name__ == "__main__":
    _args = parse_args()
    main(
        wave_points=_args.wave_points,
        linewidth_mode=_args.linewidth_mode,
        fwhm_ch=None if _args.fwhm_ch is None else tuple(_args.fwhm_ch),
        amplitude_mode=_args.amplitude_mode,
        eps_range=None if _args.eps_range is None else tuple(_args.eps_range),
        scale_range=None if _args.scale_range is None else tuple(_args.scale_range),
        intensity_scale=_args.intensity_scale,
        force=_args.force,
        noise_mode=_args.noise_mode,
        noise_std_range=None if _args.noise_std_range is None else tuple(_args.noise_std_range),
        white_noise=_args.white_noise,
        n_peaks=None if _args.n_peaks is None else tuple(_args.n_peaks),
        train_total=_args.train_total,
        noise_bank=_args.noise_bank,
        bank_scale=None if _args.bank_scale is None else tuple(_args.bank_scale),
    )
