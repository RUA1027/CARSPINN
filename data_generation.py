"""Synthetic CARS / Raman spectrum generator (1D).

Physical model (AMPLITUDE_MODE="physical", default):
    I(w) = s*K*|E(w) + eps*chi(w)|^2 / 2 + n(w)
    Raman GT  r = sqrt(2sK) * eps * Im(chi)        NRB amplitude GT  A = sqrt(sK/2) * E
  chi: sum of Lorentzians normalized to max|chi| = 1; E: random slowly varying positive envelope in [ENVELOPE_FLOOR, 1];
  eps ~ logU(EPSILON_RANGE) and s ~ U(SCALE_RANGE) are drawn independently per spectrum; K = INTENSITY_SCALE.
"legacy" mode reproduces the original RamPINN generator (fixed eps, GT = Im(chi) shape only).

Linewidths are defined in channels (FWHM ~ logU(LINEWIDTH_FWHM_CH)), independent of the number of spectral points.
Noise is either a parametric colored-noise model or an empirical noise bank (see real_noise_bank.py).
"""
from pathlib import Path

import numpy as np

from machine_config import synthetic_root

# Output root for synthetic datasets (configured in machine_config.py).
REPO = Path(__file__).resolve().parent
SYNTHETIC_ROOT = synthetic_root()

MAX_FEATURES = 10
# Spectral length. Change it only through set_wave_points(); non-default lengths get a `_nwl{N}` folder suffix.
DEFAULT_WAVE_POINTS = 1000
WAVE_POINTS = DEFAULT_WAVE_POINTS
NU = np.linspace(0, 1, WAVE_POINTS)


def nwl_folder_suffix(n_wl: int, default: int = DEFAULT_WAVE_POINTS) -> str:
    """'' for the default length (1000), else `_nwl{N}`."""
    n = int(n_wl)
    if n < 8:
        raise ValueError(f"wave_points must be >= 8, got {n}")
    return "" if n == int(default) else f"_nwl{n}"


def synthetic_combo_folder(eps_token: str, noise_token: str, n_wl: int | None = None) -> str:
    """Legacy low-SNR folder name, e.g. `data_synthetic_eps0p02_n0p001[_nwl200]`."""
    n = WAVE_POINTS if n_wl is None else int(n_wl)
    return f"data_synthetic_eps{eps_token}_n{noise_token}{nwl_folder_suffix(n)}"


def synthetic_degree_dir(n_wl: int | None = None) -> Path:
    """Output folder of the polynomial-degree ablation (`data_synthetic[_nwl{N}]`)."""
    n = WAVE_POINTS if n_wl is None else int(n_wl)
    name = "data_synthetic" if n == DEFAULT_WAVE_POINTS else f"data_synthetic_nwl{n}"
    return SYNTHETIC_ROOT / name


def set_wave_points(n_wl: int) -> int:
    """Set the spectral length and refresh the normalized frequency axis NU in [0, 1]."""
    global WAVE_POINTS, NU
    n = int(n_wl)
    if n < 8:
        raise ValueError(f"wave_points must be >= 8, got {n}")
    WAVE_POINTS = n
    NU = np.linspace(0.0, 1.0, n)
    return WAVE_POINTS


def frequency_axis(n_wl: int | None = None) -> np.ndarray:
    """Normalized frequency axis of length n_wl."""
    n = WAVE_POINTS if n_wl is None else int(n_wl)
    if n < 8:
        raise ValueError(f"wave_points must be >= 8, got {n}")
    if n == WAVE_POINTS and NU.shape[0] == n:
        return NU
    return np.linspace(0.0, 1.0, n)

# ---------------------------------------------------------------------------
# Legacy-mode knobs
# ---------------------------------------------------------------------------
# eps: resonant modulation depth, CARS = |E + eps*chi|^2 / 2 + noise (legacy mode uses this fixed value).
EPSILON = 0.02

# The envelope is mapped to [ENVELOPE_FLOOR, 1] so it never approaches 0.
ENVELOPE_FLOOR = 0.25

# Legacy additive Gaussian noise std.
NOISE_STD = 0.001

# Random envelope families.
ENVELOPE_FAMILIES = ("polynomial", "gaussians", "sinusoid", "knots")


# ---------------------------------------------------------------------------
# Amplitude / concentration (physical mode)
# ---------------------------------------------------------------------------
# With a = sqrt(sK/2): NRB amplitude A = a*E, and z = x/A - A = 2a*eps*Re(chi) + O(eps^2),
# so H[z] = sqrt(2sK)*eps*Im(chi) equals the Raman GT (the KK target and the label are the same quantity).
# Ranges were calibrated on cells.tif with estimate_real_stats.py.
AMPLITUDE_MODE = "physical"  # "physical" (default) | "legacy"
EPSILON_RANGE = (0.002, 0.03)  # eps ~ log-uniform per spectrum
SCALE_RANGE = (0.85, 1.25)  # s ~ uniform per spectrum, independent of eps
INTENSITY_SCALE = 2.0  # global constant K (legacy: 1)


def _num_token(v: float) -> str:
    """0.004 -> '0p004' (folder-name token)."""
    return f"{float(v):g}".replace(".", "p").replace("-", "m")


def set_amplitude(
    mode: str | None = None,
    epsilon_range: tuple[float, float] | None = None,
    scale_range: tuple[float, float] | None = None,
    intensity_scale: float | None = None,
) -> dict:
    """Change amplitude mode / sampling ranges. Returns the current settings."""
    global AMPLITUDE_MODE, EPSILON_RANGE, SCALE_RANGE, INTENSITY_SCALE
    if mode is not None:
        m = str(mode).strip().lower()
        if m not in ("physical", "legacy"):
            raise ValueError(f"amplitude mode must be 'physical' or 'legacy', got {mode!r}")
        AMPLITUDE_MODE = m
    if epsilon_range is not None:
        lo, hi = (float(v) for v in epsilon_range)
        if not (0.0 < lo <= hi):
            raise ValueError(f"epsilon_range must satisfy 0 < lo <= hi, got {epsilon_range}")
        EPSILON_RANGE = (lo, hi)
    if scale_range is not None:
        lo, hi = (float(v) for v in scale_range)
        if not (0.0 < lo <= hi):
            raise ValueError(f"scale_range must satisfy 0 < lo <= hi, got {scale_range}")
        SCALE_RANGE = (lo, hi)
    if intensity_scale is not None:
        k = float(intensity_scale)
        if k <= 0.0:
            raise ValueError(f"intensity_scale must be > 0, got {intensity_scale}")
        INTENSITY_SCALE = k
    return amplitude_settings()


def amplitude_settings() -> dict:
    """Amplitude settings recorded in manifest.json / checkpoints."""
    if AMPLITUDE_MODE == "legacy":
        return {
            "amplitude_mode": "legacy",
            "epsilon_sampling": "fixed per dataset (EPSILON or combo)",
            "epsilon_range": None,
            "scale_range": None,
            "intensity_scale": 1.0,
            "cars": "I = |E + eps*chi|^2/2 + n",
            "raman_gt": "Im(chi), max|chi|=1 (shape only, no concentration)",
            "nrb_gt": None,
        }
    return {
        "amplitude_mode": "physical",
        "epsilon_sampling": "log-uniform per spectrum",
        "epsilon_range": [float(v) for v in EPSILON_RANGE],
        "scale_range": [float(v) for v in SCALE_RANGE],
        "intensity_scale": float(INTENSITY_SCALE),
        "cars": "I = s*K*|E + eps*chi|^2/2 + n   (K = intensity_scale, s ~ U(scale_range))",
        "raman_gt": "sqrt(2*s*K) * eps * Im(chi)   (= Hilbert pair of z = x/A - A, A = NRB amplitude)",
        "nrb_gt": "sqrt(s*K/2) * E   (NRB AMPLITUDE, not intensity)",
    }


def sample_epsilon() -> float:
    """eps ~ log-uniform(EPSILON_RANGE)."""
    lo, hi = EPSILON_RANGE
    return float(np.exp(np.random.uniform(np.log(lo), np.log(hi))))


def sample_scale() -> float:
    """s ~ uniform(SCALE_RANGE)."""
    lo, hi = SCALE_RANGE
    return float(np.random.uniform(lo, hi))


def physical_folder_prefix(epsilon_range: tuple[float, float] | None = None) -> str:
    """Physical dataset folder prefix containing the eps range (None = module EPSILON_RANGE)."""
    lo, hi = EPSILON_RANGE if epsilon_range is None else (float(epsilon_range[0]), float(epsilon_range[1]))
    return f"data_synthetic_phys_eps{_num_token(lo)}-{_num_token(hi)}"


def physical_combo_folder(
    noise_token: str, n_wl: int | None = None, epsilon_range: tuple[float, float] | None = None
) -> str:
    """v1 physical folder name, e.g. `data_synthetic_phys_eps0p004-0p03_n0p001_nwl200_fwhm6-30ch`."""
    n = WAVE_POINTS if n_wl is None else int(n_wl)
    return f"{physical_folder_prefix(epsilon_range)}_n{noise_token}{nwl_folder_suffix(n)}{linewidth_folder_suffix()}"


# ---------------------------------------------------------------------------
# Parametric noise model (fresh noise per sample)
# ---------------------------------------------------------------------------
# Additive noise with total std ~ U(NOISE_STD_RANGE), composed of white noise + a band-pass component + a
# low-frequency component; the shares were fitted to the noise ACF measured on cells.tif (estimate_real_stats.py [6]).
# The two colored shares are jittered by U(1-j, 1+j) per sample.
NOISE_STD_RANGE = (0.0, 0.002)
NOISE_COLORED = True  # False = white noise only (ablation)
NOISE_COLOR = {
    "band_fraction": 0.34,  # variance share of the band-pass component
    "band_center": 0.09,  # band center, cycles/channel
    "band_width": 0.07,  # band Gaussian width (std), cycles/channel
    "low_fraction": 0.05,  # variance share of the low-frequency component
    "low_width": 0.006,  # low-frequency Gaussian width, cycles/channel
    "fraction_jitter": 0.5,  # per-sample jitter of the two colored shares
}


def set_noise_model(
    std_range: tuple[float, float] | None = None, colored: bool | None = None, color: dict | None = None
) -> dict:
    """Change the parametric noise model. Returns the current settings."""
    global NOISE_STD_RANGE, NOISE_COLORED, NOISE_COLOR
    if std_range is not None:
        lo, hi = (float(v) for v in std_range)
        if not (0.0 <= lo <= hi):
            raise ValueError(f"noise std_range must satisfy 0 <= lo <= hi, got {std_range}")
        NOISE_STD_RANGE = (lo, hi)
    if colored is not None:
        NOISE_COLORED = bool(colored)
    if color is not None:
        unknown = set(color) - set(NOISE_COLOR)
        if unknown:
            raise ValueError(f"unknown noise color keys {sorted(unknown)}; allowed {sorted(NOISE_COLOR)}")
        merged = {**NOISE_COLOR, **{k: float(v) for k, v in color.items()}}
        if merged["band_fraction"] < 0 or merged["low_fraction"] < 0 or merged["band_fraction"] + merged["low_fraction"] >= 1:
            raise ValueError(f"noise fractions must be >= 0 and sum < 1, got {merged}")
        if merged["band_width"] <= 0 or merged["low_width"] <= 0 or not (0 <= merged["fraction_jitter"] < 1):
            raise ValueError(f"noise widths must be > 0 and 0 <= fraction_jitter < 1, got {merged}")
        NOISE_COLOR = merged
    return noise_model_settings()


def noise_model_settings() -> dict:
    """Noise model recorded in manifest.json; dataset.py reads it back to draw fresh noise."""
    return {
        "kind": "additive; total std ~ U(std_range); white + band-pass + low-frequency components" if NOISE_COLORED
        else "additive white Gaussian; total std ~ U(std_range)",
        "std_range": [float(v) for v in NOISE_STD_RANGE],
        "colored": bool(NOISE_COLORED),
        **({k: float(v) for k, v in NOISE_COLOR.items()} if NOISE_COLORED else {}),
        "frequency_units": "cycles per channel",
        "std_units": "raw CARS intensity (same units as the network input)",
    }


# ---------------------------------------------------------------------------
# Empirical noise bank (rows extracted from real background pixels by real_noise_bank.py)
# ---------------------------------------------------------------------------
# manifest["noise_model"] stores a JSON description only; dataset.get_dataset loads the array from the dataset's
# noise_bank.npz into model["_bank"] (underscore keys are never written to disk).
# Each draw: one random row * a, a ~ U(NOISE_BANK_SCALE_RANGE).
NOISE_BANK_KIND = "empirical_bank"
NOISE_BANK_SCALE_RANGE = (0.5, 1.5)


def is_noise_bank_model(model: dict | None) -> bool:
    return bool(model) and model.get("kind") == NOISE_BANK_KIND


def noise_folder_token(model: dict | None = None) -> str:
    """Noise token for folder names: `n0-0p002c` (parametric, c = colored) or `nbank-{name}` (noise bank)."""
    m = noise_model_settings() if model is None else model
    if is_noise_bank_model(m):
        return f"nbank-{m['bank_name']}"
    lo, hi = m["std_range"]
    return f"n{_num_token(lo)}-{_num_token(hi)}{'c' if m.get('colored') else ''}"


def _filtered_unit_noise(n: int, rng, center: float, width: float) -> np.ndarray:
    """Unit-variance colored Gaussian noise: white noise filtered by a Gaussian window in frequency.

    Generated on length 2n and center-cropped to avoid FFT wrap-around; variance normalized analytically.
    """
    L = 2 * int(n)
    f = np.fft.rfftfreq(L)
    H = np.exp(-0.5 * ((f - float(center)) / float(width)) ** 2)
    w = rng.standard_normal(L)
    y = np.fft.irfft(np.fft.rfft(w) * H, n=L)
    var = (H[0] ** 2 + 2.0 * np.sum(H[1:-1] ** 2) + H[-1] ** 2) / L
    start = (L - int(n)) // 2
    return y[start : start + int(n)] / np.sqrt(var)


def sample_noise(n_points: int, rng=None, model: dict | None = None, return_std: bool = False):
    """Draw one additive noise vector of length n_points.

    rng: None = numpy global RNG, or a np.random.Generator. model: None = module settings, or manifest["noise_model"].
    return_std=True returns (noise, sigma).
    """
    m = noise_model_settings() if model is None else model
    r = np.random if rng is None else rng
    n = int(n_points)
    if is_noise_bank_model(m):
        bank = m.get("_bank")
        if bank is None:
            raise ValueError("noise bank model without its array: load the dataset with dataset.get_dataset "
                             "(it reads noise_bank.npz into model['_bank'])")
        if bank.shape[1] != n:
            raise ValueError(f"noise bank spectra have {bank.shape[1]} channels, requested {n}")
        row = bank[int(r.integers(bank.shape[0])) if hasattr(r, "integers") else int(r.randint(bank.shape[0]))]
        lo, hi = (float(v) for v in m["scale_range"])
        out = np.asarray(row, dtype=np.float64) * float(r.uniform(lo, hi))
        return (out, float(np.sqrt((out ** 2).mean()))) if return_std else out
    lo, hi = (float(v) for v in m["std_range"])
    sigma = float(r.uniform(lo, hi))
    white = r.standard_normal(n)
    if not m.get("colored", False):
        out = sigma * white
    else:
        j = float(m["fraction_jitter"])
        fb = float(m["band_fraction"]) * float(r.uniform(1.0 - j, 1.0 + j))
        fl = float(m["low_fraction"]) * float(r.uniform(1.0 - j, 1.0 + j))
        if fb + fl > 0.95:  # keep some white-noise share after jitter
            k = 0.95 / (fb + fl)
            fb, fl = fb * k, fl * k
        band = _filtered_unit_noise(n, r, m["band_center"], m["band_width"])
        low = _filtered_unit_noise(n, r, 0.0, m["low_width"])
        out = sigma * (np.sqrt(1.0 - fb - fl) * white + np.sqrt(fb) * band + np.sqrt(fl) * low)
    return (out, sigma) if return_std else out


def train_size_token(n_train: int | None) -> str:
    """Training-set size token of a nested extension: 10000 -> `_tr10k`, 150 -> `_tr150`, None -> ''."""
    if n_train is None:
        return ""
    n = int(n_train)
    if n <= 0:
        raise ValueError(f"n_train must be positive, got {n_train}")
    return f"_tr{n // 1000}k" if n % 1000 == 0 else f"_tr{n}"


def physical_v2_folder(
    n_wl: int | None = None,
    epsilon_range: tuple[float, float] | None = None,
    n_peaks_range: tuple[int, int] | None = None,
    noise_model: dict | None = None,
    train_token: str = "",
) -> str:
    """v2 dataset folder name (clean CARS + fresh noise), e.g.
    `data_synthetic_phys_eps0p002-0p03_pk1-6_n0-0p002c[_tr10k]_nwl200_fwhm6-30ch`.

    Every sampling setting is part of the name, so changing one never overwrites another dataset.
    """
    n = WAVE_POINTS if n_wl is None else int(n_wl)
    lo_p, hi_p = N_PEAKS_RANGE if n_peaks_range is None else (int(n_peaks_range[0]), int(n_peaks_range[1]))
    return (
        f"{physical_folder_prefix(epsilon_range)}_pk{lo_p}-{hi_p}_{noise_folder_token(noise_model)}{train_token}"
        f"{nwl_folder_suffix(n)}{linewidth_folder_suffix()}"
    )


# ---------------------------------------------------------------------------
# Raman line shape / linewidth (defined in channels, independent of the number of points)
# ---------------------------------------------------------------------------
# gamma = (FWHM_ch / 2) / (n_points - 1)   (Lorentzian Im(chi) has FWHM = 2*gamma on the NU axis)
# Use fwhm_cm1_to_channels() once the instrument's cm^-1/channel calibration is known.
LINEWIDTH_MODE = "channels"  # "channels" (default) | "legacy" (original RamPINN gamma ~ U(0.001, 0.008))
LINEWIDTH_FWHM_CH = (6.0, 30.0)  # FWHM range in channels, log-uniform
PEAK_CENTER_RANGE = (-0.10, 1.10)  # peak centers may fall outside the window (truncated edge bands)
N_PEAKS_RANGE = (1, 6)  # peaks per spectrum (inclusive); set_linewidth(n_peaks=(0, 6)) enables peak-free spectra
INSTRUMENT_SIGMA_CH = 0.0  # Gaussian instrument broadening (channels); 0 = off
_LEGACY_GAMMA_NU = (0.001, 0.008)  # legacy gamma range (NU units), recorded in manifests only


def fwhm_cm1_to_channels(fwhm_cm1: float, cm1_per_channel: float) -> float:
    """Physical linewidth (cm^-1) -> number of channels."""
    step = float(cm1_per_channel)
    if step <= 0:
        raise ValueError(f"cm1_per_channel must be > 0, got {cm1_per_channel}")
    return float(fwhm_cm1) / step


def fwhm_channels_to_gamma(fwhm_ch, n_points: int) -> np.ndarray:
    """FWHM (channels) -> Lorentzian HWHM gamma on the NU in [0, 1] axis."""
    n = int(n_points)
    if n < 2:
        raise ValueError(f"n_points must be >= 2, got {n_points}")
    return 0.5 * np.asarray(fwhm_ch, dtype=float) / (n - 1)


def linewidth_settings() -> dict:
    """Linewidth settings recorded in manifest.json."""
    legacy = LINEWIDTH_MODE == "legacy"
    return {
        "linewidth_mode": LINEWIDTH_MODE,
        "fwhm_ch_range": None if legacy else [float(v) for v in LINEWIDTH_FWHM_CH],
        "legacy_gamma_nu_range": list(_LEGACY_GAMMA_NU) if legacy else None,
        "peak_center_range": [0.0, 1.0] if legacy else [float(v) for v in PEAK_CENTER_RANGE],
        "n_peaks_range": [1, MAX_FEATURES - 1] if legacy else [int(v) for v in N_PEAKS_RANGE],
        "amplitude": "area a~U(0,1)" if legacy else "peak height h~U(0,1), a = h*gamma",
        "instrument_sigma_ch": float(INSTRUMENT_SIGMA_CH),
    }


def linewidth_folder_suffix() -> str:
    """Folder suffix: '' for legacy, `_fwhm6-30ch` for channel-defined linewidths."""
    if LINEWIDTH_MODE == "legacy":
        return ""
    lo, hi = LINEWIDTH_FWHM_CH
    return f"_fwhm{lo:g}-{hi:g}ch"


def set_linewidth(
    mode: str | None = None, fwhm_ch: tuple[float, float] | None = None, n_peaks: tuple[int, int] | None = None
) -> dict:
    """Change linewidth mode / FWHM range / number-of-peaks range. Returns the current settings."""
    global LINEWIDTH_MODE, LINEWIDTH_FWHM_CH, N_PEAKS_RANGE
    if mode is not None:
        m = str(mode).strip().lower()
        if m not in ("channels", "legacy"):
            raise ValueError(f"linewidth mode must be 'channels' or 'legacy', got {mode!r}")
        LINEWIDTH_MODE = m
    if fwhm_ch is not None:
        lo, hi = (float(v) for v in fwhm_ch)
        if not (0.0 < lo <= hi):
            raise ValueError(f"fwhm_ch must satisfy 0 < lo <= hi, got {fwhm_ch}")
        LINEWIDTH_FWHM_CH = (lo, hi)
    if n_peaks is not None:
        lo_n, hi_n = (int(v) for v in n_peaks)
        if not (0 <= lo_n <= hi_n):
            raise ValueError(f"n_peaks must satisfy 0 <= lo <= hi, got {n_peaks}")
        N_PEAKS_RANGE = (lo_n, hi_n)
    return linewidth_settings()


def random_chi3(n_points: int | None = None) -> np.ndarray:
    """
    Generates a random spectrum without NRB.

    Parameters
    ----------
    n_points : int, optional
        Number of spectral points, used to convert FWHM (channels) to gamma. None = WAVE_POINTS.
        Ignored in legacy mode.

    Returns
    -------
    params : np.ndarray
        Matrix of parameters. Each row corresponds to the [amplitude, resonance, linewidth]
        of each generated feature, shape (n_lor, 3). The linewidth column is the HWHM gamma (NU units).
    """
    if LINEWIDTH_MODE == "legacy":
        # Original RamPINN sampling; RNG call order must not change (bitwise reproducibility of old datasets).
        n_lor = np.random.randint(1, MAX_FEATURES)
        a = np.random.uniform(0, 1, n_lor)
        w = np.random.uniform(0, 1, n_lor)
        g = np.random.uniform(_LEGACY_GAMMA_NU[0], _LEGACY_GAMMA_NU[1], n_lor)
        return np.c_[a, w, g]
    if LINEWIDTH_MODE != "channels":
        raise ValueError(f"unknown LINEWIDTH_MODE={LINEWIDTH_MODE!r}")

    n = WAVE_POINTS if n_points is None else int(n_points)
    lo_n, hi_n = (int(v) for v in N_PEAKS_RANGE)
    if not (0 <= lo_n <= hi_n):
        raise ValueError(f"N_PEAKS_RANGE must satisfy 0 <= lo <= hi, got {N_PEAKS_RANGE}")
    f_lo, f_hi = (float(v) for v in LINEWIDTH_FWHM_CH)
    if not (0.0 < f_lo <= f_hi):
        raise ValueError(f"LINEWIDTH_FWHM_CH must satisfy 0 < lo <= hi, got {LINEWIDTH_FWHM_CH}")

    n_lor = np.random.randint(lo_n, hi_n + 1)
    # Peak height h ~ U(0,1) with a = h*gamma, so broad and narrow peaks are equally likely to dominate.
    h = np.random.uniform(0, 1, n_lor)
    w = np.random.uniform(PEAK_CENTER_RANGE[0], PEAK_CENTER_RANGE[1], n_lor)
    fwhm_ch = np.exp(np.random.uniform(np.log(f_lo), np.log(f_hi), n_lor))
    g = fwhm_channels_to_gamma(fwhm_ch, n)
    a = h * g
    return np.c_[a, w, g]


def apply_instrument_response(chi3: np.ndarray, sigma_ch: float | None = None) -> np.ndarray:
    """Convolve complex chi with a Gaussian kernel (sigma in channels); the KK relation is preserved.

    Edge-padded, renormalized to max|chi| = 1. Returns chi3 unchanged if sigma <= 0 (default).
    """
    s = INSTRUMENT_SIGMA_CH if sigma_ch is None else float(sigma_ch)
    if s <= 0:
        return chi3
    radius = max(1, int(np.ceil(4.0 * s)))
    t = np.arange(-radius, radius + 1, dtype=float)
    kernel = np.exp(-0.5 * (t / s) ** 2)
    kernel /= kernel.sum()
    re = np.pad(np.real(chi3), radius, mode="edge")
    im = np.pad(np.imag(chi3), radius, mode="edge")
    out = np.convolve(re, kernel, mode="valid") + 1j * np.convolve(im, kernel, mode="valid")
    peak = np.max(np.abs(out))
    return out if peak < 1e-12 else out / peak


def build_chi3(params: np.ndarray, nu: np.ndarray | None = None) -> np.ndarray:
    """
    Builds the normalized chi3 complex vector.

    Parameters
    ----------
    params : np.ndarray
        Parameters array of shape (n_lor, 3), where each row is [amplitude, resonance, linewidth].
    nu : np.ndarray, optional
        Normalized frequency axis. None = module NU.

    Returns
    -------
    chi3 : np.ndarray
        Complex chi3 vector of shape (n_points,).
    """
    axis = NU if nu is None else np.asarray(nu, dtype=float)
    chi3 = np.sum(params[:, 0] / (-axis[:, np.newaxis] + params[:, 1] - 1j * params[:, 2]), axis=1)
    peak = np.max(np.abs(chi3))
    if peak < 1e-12:
        return chi3
    return chi3 / peak


def sigmoid(x: np.ndarray, c: float, b: float) -> np.ndarray:
    """
    Computes the sigmoid function.

    Parameters
    ----------
    x : np.ndarray
        Input array.
    c : float
        Center parameter.
    b : float
        Steepness parameter.

    Returns
    -------
    result : np.ndarray
        Sigmoid output array.
    """
    return 1 / (1 + np.exp(-(x - c) * b))


def _unit_positive(x: np.ndarray, floor: float | None = None) -> np.ndarray:
    """Min-max to [0, 1], then map linearly to [floor, 1] (strictly positive envelope)."""
    x = np.asarray(x, dtype=float)
    x = x - np.min(x)
    peak = np.max(x)
    x = np.ones_like(x) if peak < 1e-12 else x / peak
    floor = ENVELOPE_FLOOR if floor is None else float(floor)
    floor = float(np.clip(floor, 0.0, 0.95))
    return floor + (1.0 - floor) * x


def generate_nrb(degree: int = 5, nu: np.ndarray | None = None) -> np.ndarray:
    """
    Produces a strictly positive NRB using a random polynomial of a given degree.

    Parameters
    ----------
    degree : int, optional
        Degree of the polynomial (e.g., 1 = linear, 3 = cubic, etc.). Default is 5.
    nu : np.ndarray, optional
        Normalized frequency axis. None = module NU.

    Returns
    -------
    nrb : np.ndarray
        Positive NRB of shape (n_points,), values in [ENVELOPE_FLOOR, 1].
    """
    axis = NU if nu is None else np.asarray(nu, dtype=float)
    # Generate random coefficients: higher-degree terms less influential
    coeffs = []
    for i in range(degree + 1):
        if i == 0 or i == 1:  # constant and linear terms
            coeffs.append(np.random.uniform(-1, 1))
        else:  # higher-order terms non linear
            coeffs.append(np.random.randint(-10, 10))

    nrb = np.polyval(coeffs, axis)
    return _unit_positive(nrb)


def _envelope_gaussians(nu: np.ndarray | None = None) -> np.ndarray:
    """A few very broad Gaussians on a pedestal (slow instrument / laser envelope)."""
    axis = NU if nu is None else np.asarray(nu, dtype=float)
    env = np.full_like(axis, np.random.uniform(0.35, 0.8), dtype=float)
    for _ in range(np.random.randint(2, 5)):
        mu = np.random.uniform(0.05, 0.95)
        sigma = np.random.uniform(0.18, 0.55)
        amp = np.random.uniform(0.15, 0.7)
        env = env + amp * np.exp(-0.5 * ((axis - mu) / sigma) ** 2)
    return _unit_positive(env)


def _envelope_sinusoid(nu: np.ndarray | None = None) -> np.ndarray:
    """Low-frequency sinusoid (period much longer than Raman linewidths)."""
    axis = NU if nu is None else np.asarray(nu, dtype=float)
    env = np.full_like(axis, np.random.uniform(0.6, 1.0), dtype=float)
    n_harm = np.random.randint(1, 3)
    for k in range(1, n_harm + 1):
        amp = np.random.uniform(0.08, 0.28) / k
        phase = np.random.uniform(0.0, 2.0 * np.pi)
        env = env + amp * np.sin(np.pi * k * axis + phase)
    return _unit_positive(env)


def _envelope_knots(nu: np.ndarray | None = None) -> np.ndarray:
    """Random knots, linearly interpolated and smoothed with a wide kernel."""
    axis = NU if nu is None else np.asarray(nu, dtype=float)
    n_knots = np.random.randint(4, 8)
    xk = np.linspace(0.0, 1.0, n_knots)
    yk = np.random.uniform(0.2, 1.0, n_knots)
    env = np.interp(axis, xk, yk)
    # Kernel width scales with the spectral length (sigma ~ 30 channels at 1000 points).
    sigma = max(3.0, 30.0 * (axis.size / float(DEFAULT_WAVE_POINTS)))
    radius = max(1, int(3 * sigma))
    t = np.arange(-radius, radius + 1)
    kernel = np.exp(-0.5 * (t / sigma) ** 2)
    kernel /= kernel.sum()
    env = np.convolve(env, kernel, mode="same")
    return _unit_positive(env)


def random_envelope(degree: int = 5, family: str | None = None, nu: np.ndarray | None = None) -> np.ndarray:
    """Draw a random, slowly varying, strictly positive non-resonant envelope E(w)."""
    if family is None:
        family = ENVELOPE_FAMILIES[np.random.randint(0, len(ENVELOPE_FAMILIES))]
    if family == "polynomial":
        return generate_nrb(degree, nu=nu)
    if family == "gaussians":
        return _envelope_gaussians(nu=nu)
    if family == "sinusoid":
        return _envelope_sinusoid(nu=nu)
    if family == "knots":
        return _envelope_knots(nu=nu)
    raise ValueError(f"Unknown envelope family: {family}")


def get_spectrum(
    degree: int = 5,
    epsilon: float | None = None,
    noise_std: float | None = None,
    envelope_family: str | None = None,
    return_parts: bool = False,
    wave_points: int | None = None,
    scale: float | None = None,
) -> tuple:
    """
    Generate one (CARS, Raman GT) pair.

        legacy  : I = |E + eps*chi|^2 / 2 + n          GT = Im(chi)
        physical: I = s*K*|E + eps*chi|^2 / 2 + n      GT = sqrt(2sK) * eps * Im(chi)

    Parameters
    ----------
    degree : int, optional
        Degree of the polynomial envelope (other families ignore it). Default is 5.
    epsilon : float, optional
        legacy: overrides EPSILON. physical: None = sample per spectrum, else fixed.
    noise_std : float, optional
        Overrides NOISE_STD.
    envelope_family : str, optional
        Envelope family; None = uniform over ENVELOPE_FAMILIES.
    return_parts : bool, optional
        Also return a dict of intermediate quantities.
    wave_points : int, optional
        Number of spectral points; None = WAVE_POINTS (global state is not changed).
    scale : float, optional
        physical: per-spectrum scale s; None = sample from SCALE_RANGE. Not allowed in legacy mode.

    Returns
    -------
    cars : np.ndarray
        CARS intensity, shape (n_points,), not normalized.
    raman : np.ndarray
        Raman GT (see above).
    parts : dict, optional
        Only if return_parts=True: envelope, epsilon, family, chi3, linewidth / amplitude diagnostics, nrb_amplitude.
    """
    if AMPLITUDE_MODE not in ("physical", "legacy"):
        raise ValueError(f"unknown AMPLITUDE_MODE={AMPLITUDE_MODE!r}")
    physical = AMPLITUDE_MODE == "physical"
    if not physical and scale is not None:
        raise ValueError("scale is a physical-mode knob; legacy amplitude mode has no per-spectrum scale")
    sigma = float(NOISE_STD if noise_std is None else noise_std)
    # legacy eps is fixed here (no RNG use); physical eps / s are drawn last to keep the legacy RNG order unchanged.
    if not physical:
        eps = float(EPSILON if epsilon is None else epsilon)
        if eps < 0:
            raise ValueError(f"epsilon must be >= 0, got {eps}")

    nu = frequency_axis(wave_points)
    chi_params = random_chi3(nu.size)
    chi3 = build_chi3(chi_params, nu=nu)
    chi3 = apply_instrument_response(chi3)  # no-op when INSTRUMENT_SIGMA_CH = 0
    family = envelope_family
    if family is None:
        family = ENVELOPE_FAMILIES[np.random.randint(0, len(ENVELOPE_FAMILIES))]
    envelope = random_envelope(degree, family=family, nu=nu)

    noise = np.random.randn(nu.size) * sigma

    if not physical:
        # legacy: identical to the original generator
        cars = (np.abs(envelope + eps * chi3) ** 2) / 2 + noise
        raman = chi3.imag
        s_val = 1.0
        k_val = 1.0
        amp = 1.0 / np.sqrt(2.0)
        nrb_amplitude = amp * envelope
    else:
        # physical: per-spectrum eps / s, global K, concentration-carrying labels
        eps = sample_epsilon() if epsilon is None else float(epsilon)
        if eps < 0:
            raise ValueError(f"epsilon must be >= 0, got {eps}")
        if chi_params.shape[0] == 0:
            # Peak-free spectrum: eps is still drawn (RNG order) but recorded as 0.
            eps = 0.0
        s_val = sample_scale() if scale is None else float(scale)
        if s_val <= 0:
            raise ValueError(f"scale must be > 0, got {s_val}")
        k_val = float(INTENSITY_SCALE)
        amp = np.sqrt(s_val * k_val / 2.0)  # field amplitude factor a = sqrt(sK/2)
        cars = (np.abs(amp * (envelope + eps * chi3)) ** 2) + noise
        nrb_amplitude = amp * envelope
        raman = 2.0 * amp * eps * chi3.imag
    if not return_parts:
        return cars, raman

    parts = {
        "envelope": envelope,
        "envelope_intensity": (envelope**2) / 2,
        "epsilon": eps,
        "family": family,
        "chi3": chi3,
        "noise_std": sigma,
        "wave_points": int(nu.size),
        "linewidth_mode": LINEWIDTH_MODE,
        "n_peaks": int(chi_params.shape[0]),
        "fwhm_ch": 2.0 * chi_params[:, 2] * (nu.size - 1),
        "peak_centers_nu": chi_params[:, 1].copy(),
        "instrument_sigma_ch": float(INSTRUMENT_SIGMA_CH),
        "amplitude_mode": AMPLITUDE_MODE,
        "scale": float(s_val),
        "intensity_scale": float(k_val),
        "nrb_amplitude": nrb_amplitude,
        "raman_shape": chi3.imag,
    }
    return cars, raman, parts


def generate_batch_physical(
    size: int = 1,
    degree: int = 5,
    noise_std: float | None = None,
    wave_points: int | None = None,
) -> dict[str, np.ndarray]:
    """Generate a physical-mode batch with all arrays needed for training / evaluation.

    Returns
    -------
    dict with keys
        cars (size, n), raman (size, n), nrb_amplitude (size, n), epsilon (size,), scale (size,), n_peaks (size,)
    """
    if AMPLITUDE_MODE != "physical":
        raise RuntimeError("generate_batch_physical requires AMPLITUDE_MODE='physical' (call set_amplitude('physical'))")
    n = WAVE_POINTS if wave_points is None else int(wave_points)
    out = {
        "cars": np.empty((size, n)),
        "raman": np.empty((size, n)),
        "nrb_amplitude": np.empty((size, n)),
        "epsilon": np.empty(size),
        "scale": np.empty(size),
        "n_peaks": np.empty(size),
    }
    for i in range(size):
        cars, raman, parts = get_spectrum(degree, noise_std=noise_std, return_parts=True, wave_points=n)
        out["cars"][i] = cars
        out["raman"][i] = raman
        out["nrb_amplitude"][i] = parts["nrb_amplitude"]
        out["epsilon"][i] = parts["epsilon"]
        out["scale"][i] = parts["scale"]
        out["n_peaks"][i] = parts["n_peaks"]
    return out


def generate_batch(
    size: int = 1,
    degree: int = 5,
    epsilon: float | None = None,
    noise_std: float | None = None,
    wave_points: int | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Generates a batch of CARS spectra and corresponding Raman spectra.

    Parameters
    ----------
    size : int, optional
        Number of spectra to generate. Default is 1.
    degree : int, optional
        Degree of the polynomial for NRB. Default is 5.
    epsilon : float, optional
        Overrides EPSILON.
    noise_std : float, optional
        Overrides NOISE_STD.
    wave_points : int, optional
        Spectral length; None = WAVE_POINTS.

    Returns
    -------
    x : np.ndarray
        Array of CARS spectra, shape (size, n_points).
    y : np.ndarray
        Array of Raman spectra (imaginary part of chi3), shape (size, n_points).
    """
    n = WAVE_POINTS if wave_points is None else int(wave_points)
    x = np.empty((size, n))
    y = np.empty((size, n))

    for i in range(size):
        x[i, :], y[i, :] = get_spectrum(
            degree, epsilon=epsilon, noise_std=noise_std, wave_points=n
        )
    return x, y


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Generate degree-ablation synthetic CARS/Raman npy.")
    parser.add_argument(
        "-n",
        "--wave-points",
        "--n-wl",
        dest="wave_points",
        type=int,
        default=None,
        help="spectral length (default: module WAVE_POINTS). "
        "200/130 write to data_synthetic_nwl{N}/ and do not overwrite 1000-point data_synthetic/.",
    )
    args = parser.parse_args()
    n_wl = WAVE_POINTS if args.wave_points is None else int(args.wave_points)
    set_wave_points(n_wl)

    np.random.seed(42)

    # Note: 7 is the actual degree to model CARS
    degrees = [7]
    # Note: for generating data with different degrees of non-linearity as ablation robustness study
    degrees += [50, 75, 100]

    out_dir = synthetic_degree_dir(n_wl)
    out_dir.mkdir(parents=True, exist_ok=True)
    for degree in degrees:
        x, y = generate_batch(2000, degree=degree, wave_points=n_wl)
        np.save(out_dir / f"CARS_synthetic_D{degree:03d}.npy", x)
        np.save(out_dir / f"Raman_synethetic_D{degree:03d}.npy", y)
        print(f"Generated data with polynomial degree {degree}  n_wl={n_wl}  -> {out_dir}")
        print(f"x shape: {x.shape}, y shape: {y.shape}")
