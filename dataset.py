__all__ = [
    "SpectraDataset",
    "get_dataset",
    "read_manifest",
    "get_cars_only_dataset",
    "nwl_folder_suffix",
    "resolve_synthetic_folder",
]

import json
import re
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset

from data_generation import DEFAULT_WAVE_POINTS, is_noise_bank_model, nwl_folder_suffix, sample_noise

# Linewidth folder suffix, matches data_generation.linewidth_folder_suffix(): f"_fwhm{lo:g}-{hi:g}ch".
_LINEWIDTH_SUFFIX_RE = re.compile(r"_fwhm[0-9.]+-[0-9.]+ch$")


class SpectraDataset(Dataset):
    def __init__(
        self,
        cars: np.ndarray,
        raman: np.ndarray,
        scale_type: str = "minmax",
        extras: dict[str, np.ndarray] | None = None,
        *,
        cars_clean: np.ndarray | None = None,
        noise_model: dict | None = None,
        noise_seed: int | None = None,
    ):
        """
        Args:
            cars (np.array): Array of CARS spectra, shape (N, s)
            raman (np.array): Array of Raman spectra, shape (N, s)
            scale_type (str): Scaling method ('minmax', 'standard', 'log', 'none').
                The physical pipeline must use 'none' (raw intensity in, physical-unit labels out).
            extras (dict, optional): per-spectrum arrays of a physical dataset ('epsilon', 'scale', 'nrb_amp', 'n_peaks').
                Stored as attributes, never rescaled; __getitem__ still returns (cars, raman).
            cars_clean / noise_model / noise_seed: fresh-noise mode. If noise_model is given, __getitem__ returns
                cars_clean[idx] + newly drawn noise (noise_seed=None: new noise every call; int: fixed per index).
                Only supported with scale_type='none'.
        """

        self.scale_type: str = scale_type

        # Convert to torch tensors first
        self.cars = torch.tensor(cars, dtype=torch.float32)
        self.raman = torch.tensor(raman, dtype=torch.float32)

        extras = extras or {}
        n = int(self.cars.shape[0])
        for key in ("epsilon", "scale", "nrb_amp", "n_peaks"):
            arr = extras.get(key)
            if arr is not None:
                arr = torch.tensor(np.asarray(arr), dtype=torch.float32)
                if arr.shape[0] != n:
                    raise ValueError(f"extras[{key!r}] has {arr.shape[0]} rows, expected {n}")
            setattr(self, key, arr)
        # Fresh-noise mode
        self.noise_model = None if noise_model is None else dict(noise_model)
        self.noise_seed = None if noise_seed is None else int(noise_seed)
        self.cars_clean = None
        if self.noise_model is not None:
            if cars_clean is None:
                raise ValueError("noise_model given but cars_clean is None: fresh noise needs the noise-free CARS")
            if scale_type != "none":
                raise ValueError(f"fresh noise only supports scale_type='none' (physical pipeline), got {scale_type!r}")
            self.cars_clean = torch.tensor(cars_clean, dtype=torch.float32)
            if tuple(self.cars_clean.shape) != tuple(self.cars.shape):
                raise ValueError(f"cars_clean shape {tuple(self.cars_clean.shape)} != cars shape {tuple(self.cars.shape)}")
        elif cars_clean is not None:
            # Kept for diagnostics only; __getitem__ still returns the fixed noisy cars[idx].
            self.cars_clean = torch.tensor(cars_clean, dtype=torch.float32)

        if extras and scale_type != "none":
            print(
                f"[SpectraDataset] note: scale_type={scale_type!r} on a physical dataset — "
                "cars/raman are rescaled per spectrum, extras (epsilon/scale/nrb_amp) are NOT; "
                "amplitude metrics are meaningless in this configuration."
            )

        # minmax / standard scale each spectrum independently (dim=1), consistent with utils.min_max_normalize.
        if scale_type == "minmax":
            self.cars = self.minmax_scale(self.cars)
            self.raman = self.minmax_scale(self.raman)
        elif scale_type == "standard":
            self.cars = self.standardize(self.cars)
            self.raman = self.standardize(self.raman)
        elif scale_type == "log":
            self.cars = self.log_transform(self.cars)
            self.raman = self.log_transform(self.raman)
        elif scale_type == "none":
            pass  # Already tensors
        else:
            raise ValueError("Invalid scale_type. Choose from ['minmax', 'standard', 'log', 'none']")

    def minmax_scale(self, data: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
        """Scale each spectrum to [0, 1] (along dim=1)."""
        min_val = torch.min(data, dim=1, keepdim=True).values
        max_val = torch.max(data, dim=1, keepdim=True).values
        return (data - min_val) / (max_val - min_val + eps)

    def standardize(self, data: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
        """Standardize each spectrum (along dim=1)."""
        mean = torch.mean(data, dim=1, keepdim=True)
        std = torch.std(data, dim=1, keepdim=True)
        return (data - mean) / (std + eps)

    def log_transform(self, data: torch.Tensor) -> torch.Tensor:
        return torch.log1p(data)

    def __len__(self) -> int:
        return self.cars.shape[0]

    @property
    def fresh_noise(self) -> bool:
        """True if __getitem__ returns clean spectrum + freshly drawn noise."""
        return self.noise_model is not None

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        if self.noise_model is None:
            return self.cars[idx], self.raman[idx]
        i = int(idx)
        if self.noise_seed is None:
            # Seed from the torch global RNG: reproducible via torch.manual_seed, distinct per DataLoader worker.
            rng = np.random.default_rng(int(torch.randint(0, 2**62, (1,)).item()))
        else:
            rng = np.random.default_rng([self.noise_seed, i])
        noise = sample_noise(int(self.cars_clean.shape[-1]), rng=rng, model=self.noise_model)
        return self.cars_clean[i] + torch.from_numpy(noise.astype(np.float32)), self.raman[i]

    @property
    def wave_length(self) -> int:
        """Number of spectral points (last dimension of CARS)."""
        return int(self.cars.shape[-1])


def resolve_synthetic_folder(
    data_folder: str | Path, n_wl: int | None = None, linewidth_suffix: str = ""
) -> Path:
    """Resolve a synthetic dataset folder name: `{folder}_nwl{N}{linewidth}`.

    n_wl=None or 1000 keeps the folder as given; other lengths append `_nwl{N}`.
    A linewidth suffix already present in the folder name is detected and kept; a conflicting
    explicit `linewidth_suffix` raises instead of silently switching datasets.
    """
    folder = Path(data_folder)
    lw = str(linewidth_suffix or "")
    name = folder.name
    m = _LINEWIDTH_SUFFIX_RE.search(name)
    existing_lw = m.group(0) if m else ""
    if existing_lw:
        if lw and lw != existing_lw:
            raise ValueError(
                f"linewidth_suffix={lw!r} conflicts with folder name {folder.name!r}, which already has {existing_lw!r}"
            )
        name = name[: -len(existing_lw)]
        lw = existing_lw
    if n_wl is not None:
        suffix = nwl_folder_suffix(int(n_wl), default=DEFAULT_WAVE_POINTS)
        if suffix and not name.endswith(suffix):
            name = f"{name}{suffix}"
    return folder.parent / f"{name}{lw}"


def _assert_spectral_length(cars: np.ndarray, n_wl: int | None, folder: Path) -> None:
    if cars.ndim != 2:
        raise ValueError(f"expected CARS shape (N, S), got {cars.shape} in {folder}")
    if n_wl is None:
        return
    got = int(cars.shape[1])
    if got != int(n_wl):
        raise ValueError(
            f"{folder} spectral length is {got}, expected n_wl={int(n_wl)}. "
            "Did you pass the unsuffixed 1000-point folder, or forget --wave-points when generating?"
        )


def read_manifest(folder: str | Path) -> dict | None:
    """Read manifest.json of a dataset folder (None if absent)."""
    p = Path(folder) / "manifest.json"
    return json.loads(p.read_text(encoding="utf-8")) if p.is_file() else None


def get_dataset(
    data_folder: str,
    scale_type: str = "minmax",
    degree: str | None = None,
    n_wl: int | None = None,
    linewidth_suffix: str = "",
    *,
    fresh_noise: bool = False,
    noise_seed: int | None = None,
) -> SpectraDataset:
    # fresh_noise=True loads CARS_clean_synthetic.npy + manifest["noise_model"] and redraws noise on every access.
    folder = resolve_synthetic_folder(data_folder, n_wl=n_wl, linewidth_suffix=linewidth_suffix)
    if folder.is_file():
        raise ValueError(f"data_folder should be a directory, got file: {data_folder}")
    if not folder.exists():
        raise ValueError(f"data_folder does not exist: {folder}")

    # Expected naming standard: CARS_synthetic_D{degree}.npy and Raman_synthetic_D{degree}.npy
    # special case: if degree is None, load CARS_synthetic.npy and Raman_synthetic.npy
    if degree is None:
        cars = np.load(folder / "CARS_synthetic.npy")
        raman = np.load(folder / "Raman_synthetic.npy")
    else:
        cars = np.load(folder / f"CARS_synthetic_D{degree:03d}.npy")
        raman = np.load(folder / f"Raman_synthetic_D{degree:03d}.npy")

    _assert_spectral_length(cars, n_wl, folder)

    # Optional per-spectrum arrays of physical datasets.
    extras = {}
    for key, fname in (("epsilon", "epsilon_synthetic.npy"), ("scale", "scale_synthetic.npy"),
                       ("nrb_amp", "NRB_amplitude_synthetic.npy"), ("n_peaks", "n_peaks_synthetic.npy")):
        p = folder / fname
        if p.is_file():
            extras[key] = np.load(p)

    clean_path = folder / "CARS_clean_synthetic.npy"
    cars_clean = np.load(clean_path) if (degree is None and clean_path.is_file()) else None
    noise_model = None
    if fresh_noise:
        manifest = read_manifest(folder) or {}
        noise_model = manifest.get("noise_model")
        if cars_clean is None or noise_model is None:
            raise ValueError(
                f"{folder} has no noise-free CARS_clean_synthetic.npy / manifest['noise_model'] "
                "(generated with --noise-mode baked, i.e. a v1 dataset). "
                "Set FRESH_NOISE=False for this folder, or regenerate with generate_lowsnr_splits.py (default --noise-mode fresh)."
            )
        if cars_clean.shape != cars.shape:
            raise ValueError(f"{clean_path} shape {cars_clean.shape} != CARS_synthetic.npy shape {cars.shape}")
        if is_noise_bank_model(noise_model):
            # Empirical noise bank: training draws from the train rows only (test rows are reserved for the test split).
            bank_path = folder / noise_model["bank_file"]
            if not bank_path.is_file():
                raise ValueError(f"{folder} uses a noise bank but {bank_path.name} is missing; copy the whole dataset folder")
            with np.load(bank_path, allow_pickle=False) as z:
                train_bank = np.asarray(z["train"], dtype=np.float32)
            if train_bank.shape[1] != cars.shape[1]:
                raise ValueError(f"{bank_path} has {train_bank.shape[1]} channels, dataset has {cars.shape[1]}")
            noise_model = {**noise_model, "_bank": train_bank}
    return SpectraDataset(cars, raman, scale_type, extras=extras, cars_clean=cars_clean,
                          noise_model=noise_model, noise_seed=noise_seed)


def get_cars_only_dataset(
    data_folder: str,
    scale_type: str = "minmax",
    split: str = "train",
    n_wl: int | None = None,
) -> SpectraDataset:
    """Load a CARS-only split package (e.g. `cell_per_pixel/`, no paired Raman).

    The Raman slot is filled with zeros only so the Dataset still returns (x, y); it is NOT ground truth.
    """
    folder = Path(data_folder)
    if folder.is_file():
        raise ValueError(f"data_folder should be a directory, got file: {data_folder}")
    if not folder.exists():
        raise ValueError(f"data_folder does not exist: {data_folder}")

    split_key = str(split).strip().lower()
    if split_key not in ("train", "val", "test"):
        raise ValueError(f"split must be train|val|test, got {split!r}")

    cars_path = folder / split_key / "CARS.npy"
    if not cars_path.is_file():
        raise FileNotFoundError(
            f"CARS-only dataset missing {cars_path}. "
            "Do not call get_dataset() on this folder."
        )

    cars = np.load(cars_path).astype(np.float32, copy=False)
    _assert_spectral_length(cars, n_wl, folder)
    raman = np.zeros_like(cars, dtype=np.float32)
    return SpectraDataset(cars, raman, scale_type)
