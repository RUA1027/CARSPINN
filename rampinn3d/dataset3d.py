# -*- coding: utf-8 -*-
"""Dataset that regenerates synthetic patches deterministically from seeds.

  * Clean patches are not stored on disk; they are rebuilt from (namespace, seed) by physics3d.synthesize_patch
    (~13 ms/patch) and kept in memory (preload=True). Noise is drawn in __getitem__.
  * Training set: fresh=True, noise from the training noise source, redrawn on every access.
  * Test set: fresh=False, noise from the held-out test source, fixed by (noise_seed, seed) -> comparable evaluations.
    Test seeds start at physics3d.TEST_SEED_OFFSET and never collide with training seeds.
  * Noise sources (noise_field3d): FieldWindowSource (default, keeps the real spatial correlation) or BankRowSource (control).

__getitem__ returns (x, y): noisy CARS (S,P,P) and Raman GT (S,P,P), float32 tensors. Per-pixel eps / scale / nrb_amp /
label stay as attributes for evaluation (the test loader must not shuffle).
"""
from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset

import _paths  # noqa: F401
import data_generation as dg
import noise_field3d as nf
from machine_config import data_dirs
import physics3d as ph
from real_noise_bank import load_noise_bank


class PatchDataset(Dataset):
    def __init__(
        self,
        seeds,
        *,
        settings: ph.PatchSettings | None = None,
        noise=None,
        bank: np.ndarray | None = None,
        fresh: bool = True,
        noise_seed: int | None = None,
        noise_scale_range: tuple[float, float] | None = None,
        noise_scale_mode: str | None = None,
        preload: bool = True,
        store_nrb: bool = True,
        verbose: bool = True,
    ):
        """
        seeds:             patch seeds (1-D integer array).
        settings:          physics3d.PatchSettings (patch size, spectral points, spatial settings).
        noise:             noise source with .draw(P, rng, scale_range, mode); None (and bank None) = no noise.
        bank:              convenience: an (N,S) array is wrapped as BankRowSource (control).
        fresh:             True = new noise on every access (training); False = fixed by (noise_seed, seed) (test).
        noise_scale_range: scale range, default data_generation.NOISE_BANK_SCALE_RANGE.
        noise_scale_mode:  "patch" (default) | "pixel" (BankRowSource only).
        preload:           generate all clean patches up front (else regenerate on access).
        store_nrb:         keep the NRB amplitude GT when preloading (only needed for test metrics).
        """
        self.seeds = np.asarray(seeds, dtype=np.int64).ravel()
        if self.seeds.size == 0:
            raise ValueError("PatchDataset needs at least one seed")
        if np.unique(self.seeds).size != self.seeds.size:
            raise ValueError("patch seeds must be unique")
        self.settings = settings or ph.PatchSettings()
        if noise is None and bank is not None:
            noise = nf.BankRowSource(bank, name="bank", split="rows")
        self.noise = noise
        if self.noise is not None and self.noise.n_wl != int(self.settings.n_wl):
            raise ValueError(f"noise source has {self.noise.n_wl} channels, patches have {self.settings.n_wl}")
        self.fresh = bool(fresh)
        self.noise_seed = None if noise_seed is None else int(noise_seed)
        if self.noise is not None and not self.fresh and self.noise_seed is None:
            raise ValueError("fixed noise (fresh=False) needs noise_seed")
        lo, hi = (float(v) for v in (dg.NOISE_BANK_SCALE_RANGE if noise_scale_range is None else noise_scale_range))
        self.noise_scale_range = (lo, hi)
        self.noise_scale_mode = str(noise_scale_mode or self.settings.noise_scale_mode)
        self.preload = bool(preload)
        self.store_nrb = bool(store_nrb)
        self._cache: dict[int, dict] = {}
        n, P, S = self.seeds.size, int(self.settings.patch), int(self.settings.n_wl)
        # small per-pixel arrays are always kept; large arrays only when preloading
        self.eps = np.empty((n, P, P), np.float32)
        self.scale = np.empty((n, P, P), np.float32)
        self.label = np.empty((n, P, P), np.int8)
        self.meta: list[dict] = []
        self.cars_clean = self.raman = self.nrb_amp = None
        if self.preload:
            self.cars_clean = np.empty((n, S, P, P), np.float32)
            self.raman = np.empty((n, S, P, P), np.float32)
            if self.store_nrb:
                self.nrb_amp = np.empty((n, S, P, P), np.float32)
        t0 = time.time()
        for i, sd in enumerate(self.seeds):
            p = ph.synthesize_patch(int(sd), self.settings)
            self.eps[i], self.scale[i], self.label[i] = p["eps"], p["scale"], p["label"]
            self.meta.append(p["meta"])
            if self.preload:
                self.cars_clean[i], self.raman[i] = p["cars_clean"], p["raman"]
                if self.store_nrb:
                    self.nrb_amp[i] = p["nrb_amp"]
            if verbose and (i + 1) % 200 == 0:
                print(f"  [PatchDataset] {i + 1}/{n} patches ({time.time() - t0:.1f}s)", flush=True)
        if verbose:
            gb = 0.0 if not self.preload else (3 if self.store_nrb else 2) * n * S * P * P * 4 / 1e9
            src = "none" if self.noise is None else f"{self.noise.kind}/{self.noise.split}"
            when = "fresh" if self.fresh else f"fixed(seed {self.noise_seed})"
            print(f"  [PatchDataset] {n} patches P={P} S={S}  preload={self.preload} ({gb:.2f} GB)  "
                  f"noise={src} {when}  scale {self.noise_scale_range} per {self.noise_scale_mode}  ({time.time() - t0:.1f}s)", flush=True)

    def __len__(self) -> int:
        return int(self.seeds.size)

    @property
    def patch(self) -> int:
        return int(self.settings.patch)

    @property
    def wave_length(self) -> int:
        return int(self.settings.n_wl)

    @property
    def fresh_noise(self) -> bool:
        return self.noise is not None and self.fresh

    def clean_patch(self, i: int) -> dict:
        """Clean arrays of patch i (sliced from memory when preloaded, else regenerated and cached)."""
        i = int(i)
        if self.preload:
            out = {"cars_clean": self.cars_clean[i], "raman": self.raman[i]}
            if self.store_nrb:
                out["nrb_amp"] = self.nrb_amp[i]
            return out
        if i not in self._cache:
            if len(self._cache) > 64:
                self._cache.clear()
            self._cache[i] = ph.synthesize_patch(int(self.seeds[i]), self.settings)
        p = self._cache[i]
        return {"cars_clean": p["cars_clean"], "raman": p["raman"], "nrb_amp": p["nrb_amp"]}

    def noise_rng(self, i: int) -> np.random.Generator:
        if self.fresh:
            # seeded from the torch global RNG (reproducible with torch.manual_seed, distinct per DataLoader worker)
            return np.random.default_rng(int(torch.randint(0, 2**62, (1,)).item()))
        return np.random.default_rng([self.noise_seed, int(self.seeds[i])])

    def noisy_input(self, i: int, return_info: bool = False):
        """Network input of patch i (clean + noise)."""
        clean = self.clean_patch(i)["cars_clean"]
        if self.noise is None:
            return (clean, {"rms": 0.0}) if return_info else clean
        noise = self.noise.draw(self.patch, self.noise_rng(i), self.noise_scale_range, self.noise_scale_mode)
        out = (clean + noise).astype(np.float32)
        if return_info:
            return out, {"rms": float(np.sqrt((noise.astype(np.float64) ** 2).mean()))}
        return out

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        i = int(idx)
        x = self.noisy_input(i)
        y = self.clean_patch(i)["raman"]
        return torch.from_numpy(np.ascontiguousarray(x, dtype=np.float32)), torch.from_numpy(np.ascontiguousarray(y, dtype=np.float32))


# ---------------------------------------------------------------------------
# Noise bank and splits
# ---------------------------------------------------------------------------
def find_noise_bank(root: Path, name: str = "cells", explicit: str | Path | None = None) -> Path:
    """Locate the noise-bank .npz: explicit path > `<real data>/noise_bank_{name}.npz` > noise_bank.npz of a 1D dataset.
    Data folders come from machine_config.data_dirs(root)."""
    root = Path(root)
    real_dir, syn_dir = data_dirs(root)
    cands: list[Path] = []
    if explicit:
        p = Path(explicit)
        cands.append(p if p.is_absolute() else root / p)
    cands.append(real_dir / f"noise_bank_{name}.npz")
    cands += sorted(syn_dir.glob(f"data_synthetic_phys_*_nbank-{name}*/noise_bank.npz"))
    for p in cands:
        if p.is_file():
            return p
    raise FileNotFoundError("noise bank .npz not found, tried:\n  " + "\n  ".join(str(p) for p in cands)
                            + "\nCopy `all real data/noise_bank_cells.npz` there (or a 1D dataset folder that contains noise_bank.npz).")


def load_bank(path: str | Path) -> dict:
    """Load a noise bank: {"train": (N1,S) float32, "test": (N2,S) float32, "bank_mask", "eval_mask", "meta"}."""
    b = load_noise_bank(path)
    b["train"] = np.asarray(b["train"], dtype=np.float32)
    b["test"] = np.asarray(b["test"], dtype=np.float32)
    return b


def train_seeds(n_train: int, base: int = 0) -> np.ndarray:
    """Training seeds base + [0, n_train): growing n_train keeps the earlier patches bit-identical."""
    return np.arange(int(base), int(base) + int(n_train), dtype=np.int64)


def test_seeds(n_test: int) -> np.ndarray:
    return np.arange(ph.TEST_SEED_OFFSET, ph.TEST_SEED_OFFSET + int(n_test), dtype=np.int64)


def build_noise_sources(bank: dict, *, mode: str = "field", cube_path: str | Path | None = None, n_wl: int = 200,
                        verbose: bool = True) -> dict:
    """Noise sources. mode="field" (default): residual-field windows from cells.tif; mode="rows": 1D bank rows (control).

    A missing cube raises instead of silently falling back to "rows" (different spatial statistics and weight names).
    """
    m = str(mode)
    if m == "rows":
        return {"train": nf.BankRowSource(bank["train"], name=bank["meta"]["name"], split="train"),
                "test": nf.BankRowSource(bank["test"], name=bank["meta"]["name"], split="test"),
                "meta": {"kind": "empirical_bank_rows", "name": bank["meta"]["name"],
                         "n_bank_train": int(bank["train"].shape[0]), "n_bank_test": int(bank["test"].shape[0]),
                         "note": "per-pixel independent rows: spatially white (real data has lag-1 0.67/0.48)"},
                "masks": None}
    if m != "field":
        raise ValueError(f"noise mode must be 'field' or 'rows', got {mode!r}")
    if cube_path is None or not Path(cube_path).is_file():
        raise FileNotFoundError(
            f"noise mode 'field' needs the real cube to recompute the residual field, not found: {cube_path}\n"
            "Put cells.tif in all real data/user_real_data/cell_data/ or set train3d.CELL_CUBE_PATH; "
            "with only the noise bank available use NOISE_MODE='rows' (spatially white noise, control only).")
    out = nf.build_field_sources(cube_path, bank, n_wl=int(n_wl), verbose=verbose)
    return {"train": out["train"], "test": out["test"], "meta": out["meta"], "masks": out["masks"]}


def make_datasets(
    n_train: int,
    n_test: int,
    bank: dict | None = None,
    *,
    sources: dict | None = None,
    settings: ph.PatchSettings | None = None,
    test_noise_seed: int = 100_301,
    test_noise_scale: float = 1.0,
    preload: bool = True,
    verbose: bool = True,
) -> tuple[PatchDataset, PatchDataset]:
    """Training set (train source, fresh noise, a ~ U(0.5, 1.5)) and test set (test source, fixed noise, a = test_noise_scale).

    `sources` comes from build_noise_sources; without it the bank rows are used (control).
    The training set does not keep the NRB amplitude GT (saves 1/3 memory).
    """
    st = settings or ph.PatchSettings()
    if sources is None:
        if bank is None:
            raise ValueError("make_datasets needs either sources= or bank=")
        sources = {"train": nf.BankRowSource(bank["train"], name=bank["meta"]["name"], split="train"),
                   "test": nf.BankRowSource(bank["test"], name=bank["meta"]["name"], split="test")}
    if verbose:
        print(f"[make_datasets] train {n_train} patches (fresh {sources['train'].kind}) / "
              f"test {n_test} patches (fixed noise, {sources['test'].kind}, split '{sources['test'].split}')")
    train_ds = PatchDataset(train_seeds(n_train), settings=st, noise=sources["train"], fresh=True, preload=preload,
                            store_nrb=False, verbose=verbose)
    test_ds = PatchDataset(test_seeds(n_test), settings=st, noise=sources["test"], fresh=False, noise_seed=test_noise_seed,
                           noise_scale_range=(test_noise_scale, test_noise_scale), preload=preload, verbose=verbose)
    return train_ds, test_ds


def dataset_manifest(n_train: int, n_test: int, bank: dict, bank_path: Path, settings: ph.PatchSettings | None = None,
                     test_noise_seed: int = 100_301, test_noise_scale: float = 1.0, source_meta: dict | None = None) -> dict:
    st = settings or ph.PatchSettings()
    noise_mode = "field" if (source_meta or {}).get("kind") == "empirical_field" else "rows"
    return {
        "kind": "rampinn3d synthetic patches (seed-regenerated, not stored)",
        "tag": ph.dataset_tag(bank["meta"]["name"], n_train, st, noise_mode=noise_mode),
        "n_train": int(n_train),
        "n_test": int(n_test),
        "train_seeds": f"[0, {int(n_train)})",
        "test_seeds": f"[{ph.TEST_SEED_OFFSET}, {ph.TEST_SEED_OFFSET + int(n_test)})",
        "seed_namespace": ph.SEED_NAMESPACE,
        "settings": st.as_dict(),
        "noise_model": {
            "kind": dg.NOISE_BANK_KIND,
            "noise_mode": noise_mode,
            "bank_name": bank["meta"]["name"],
            "bank_file": str(bank_path),
            "scale_range": [float(v) for v in dg.NOISE_BANK_SCALE_RANGE],
            "scale_mode": st.noise_scale_mode,
            "test_scale": float(test_noise_scale),
            "test_noise_seed": int(test_noise_seed),
            "source": source_meta,
            "bank_meta": bank["meta"],
        },
        "physics": "per pixel: I = s*K*|E + chi_eff|^2/2 + n, r = sqrt(2sK)*Im(chi_eff), A = sqrt(sK/2)*E, "
                   "chi_eff = sum_k alpha_k(y,x)*eps_k(y,x)*chi_k; alpha one-hot inside regions (identical to the 1D pipeline), "
                   "linear mixture on 1-2 px boundaries; eps marginal logU(EPSILON_RANGE), s marginal U(SCALE_RANGE)",
    }
