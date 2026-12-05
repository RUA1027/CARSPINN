# -*- coding: utf-8 -*-
"""Synthetic patch physics for RamPINN3D.

Per-pixel physics is identical to the 1D generator: chi (Lorentzians, linewidths, centers), the envelope families,
eps ~ logU, s ~ U and K are all taken directly from data_generation.py. This module only adds the spatial layout:
  * one envelope E(w) per patch (the NRB shape is nearly constant across an image),
  * 1-3 "materials", each with its own chi_k; materials occupy smooth random regions (one-hot inside,
    linear mixture in a 1-2 px boundary band),
  * per-pixel concentration eps_k(y,x) and brightness s(y,x) as smooth random fields whose marginals are exactly
    logU(EPSILON_RANGE) and U(SCALE_RANGE) (see _uniform_from_field).
Per pixel: I = s*K*|E + chi_eff|^2/2 + n, r = sqrt(2sK)*Im(chi_eff), A = sqrt(sK/2)*E, chi_eff = sum_k alpha_k*eps_k*chi_k.

A patch is fully determined by (SEED_NAMESPACE, seed), so training patches are regenerated on the fly instead of
being stored. Noise is added separately (noise_field3d.FieldWindowSource by default, add_bank_noise as a control).
"""
from __future__ import annotations

import contextlib
from dataclasses import dataclass

import numpy as np

import _paths  # noqa: F401  (sys.path)
import data_generation as dg
from score_real_cube import gaussian_blur  # reflect-padded FFT Gaussian blur (numpy only)

SEED_NAMESPACE = 3_000_000  # namespace of all patch seeds: default_rng([SEED_NAMESPACE, seed])
TEST_SEED_OFFSET = 1_000_000  # test patch seeds start here, so a larger training set never collides with them

# ---- spatial-layout settings (recorded in the manifest) ----
DEFAULT_PATCH = 32
N_MATERIALS_RANGE = (1, 3)  # materials per patch (inclusive)
REGION_CORR_LEN = (3.0, 16.0)  # correlation length of the region fields (px, logU)
REGION_SOFTNESS = 0.7  # Gaussian sigma (px) smoothing the one-hot region map -> 1-2 px boundary band
REGION_BIAS_STD = 0.5  # per-material constant bias N(0, std): uneven area shares
CONC_CORR_LEN = (4.0, 24.0)  # long-scale concentration correlation length (px, logU)
CONC_SHORT_CORR_LEN = (2.0, 5.0)  # short-scale (granule-like) correlation length (px, U)
CONC_SHORT_FRACTION = (0.0, 0.5)  # variance share of the short-scale component (U)
CONC_PATCH_MIX = (0.3, 0.9)  # patch-level share a in Phi(a*mu + sqrt(1-a^2)*f)
SCALE_CORR_LEN = (6.0, 32.0)  # brightness-field correlation length (px, logU)
SCALE_PATCH_MIX = (0.5, 0.95)  # patch-level share of the brightness field
ENVELOPE_DEGREE = 7  # degree of the polynomial envelope family (same as generate_lowsnr_splits.DEGREE)
NOISE_SCALE_MODE = "patch"  # granularity of the noise-bank scale factor: "patch" (default) | "pixel"


@contextlib.contextmanager
def _seeded_global(seed: int):
    """Temporarily seed numpy's global RNG (used by the 1D generator functions); restored on exit."""
    state = np.random.get_state()
    np.random.seed(int(seed) % (2**32 - 1))
    try:
        yield
    finally:
        np.random.set_state(state)


def sample_material(seed: int, n_wl: int) -> dict:
    """One material = one chi (max|chi| = 1), drawn exactly as in the 1D get_spectrum."""
    nu = dg.frequency_axis(int(n_wl))
    with _seeded_global(seed):
        params = dg.random_chi3(nu.size)
        chi3 = dg.build_chi3(params, nu=nu)
        chi3 = dg.apply_instrument_response(chi3)
    return {
        "chi3": np.asarray(chi3, dtype=np.complex128),
        "n_peaks": int(params.shape[0]),
        "fwhm_ch": (2.0 * params[:, 2] * (nu.size - 1)).astype(np.float64),
        "peak_centers_nu": params[:, 1].astype(np.float64),
        "seed": int(seed),
    }


def sample_envelope(seed: int, n_wl: int, degree: int = ENVELOPE_DEGREE) -> tuple[np.ndarray, str]:
    """One envelope E(w) and its family name (family drawn uniformly, as in 1D)."""
    nu = dg.frequency_axis(int(n_wl))
    with _seeded_global(seed):
        family = dg.ENVELOPE_FAMILIES[np.random.randint(0, len(dg.ENVELOPE_FAMILIES))]
        env = dg.random_envelope(int(degree), family=family, nu=nu)
    return np.asarray(env, dtype=np.float64), str(family)


# ---------------------------------------------------------------------------
# Smooth random fields (numpy only)
# ---------------------------------------------------------------------------
def smooth_field(rng: np.random.Generator, shape: tuple[int, int], corr_len: float) -> np.ndarray:
    """Zero-mean, unit-variance Gaussian-correlated random field (correlation length corr_len px).

    Generated on a 2x domain and center-cropped (no FFT wrap-around); variance normalized analytically.
    """
    h, w = (int(v) for v in shape)
    H2, W2 = 2 * h, 2 * w
    fy = np.fft.fftfreq(H2)[:, None]
    fx = np.fft.fftfreq(W2)[None, :]
    sigma = float(corr_len)
    kernel = np.exp(-2.0 * (np.pi * sigma) ** 2 * (fy**2 + fx**2))
    white = rng.standard_normal((H2, W2))
    field = np.real(np.fft.ifft2(np.fft.fft2(white) * kernel))
    var = float(np.sum(kernel**2)) / (H2 * W2)  # Parseval: output variance = sum|K|^2 / N
    field = field / np.sqrt(var)
    y0, x0 = (H2 - h) // 2, (W2 - w) // 2
    return field[y0 : y0 + h, x0 : x0 + w]


def normal_cdf(x: np.ndarray) -> np.ndarray:
    """Standard normal CDF (Abramowitz-Stegun 7.1.26 erf approximation, abs. error < 1.5e-7; no scipy)."""
    z = np.asarray(x, dtype=np.float64) / np.sqrt(2.0)
    s = np.sign(z)
    a = np.abs(z)
    t = 1.0 / (1.0 + 0.3275911 * a)
    poly = t * (0.254829592 + t * (-0.284496736 + t * (1.421413741 + t * (-1.453152027 + t * 1.061405429))))
    erf = s * (1.0 - poly * np.exp(-a * a))
    return 0.5 * (1.0 + erf)


def _uniform_from_field(rng: np.random.Generator, shape: tuple[int, int], corr_len: float, mix: float,
                        short_len: float | None = None, short_frac: float = 0.0) -> np.ndarray:
    """Spatially smooth map u in (0,1) whose per-pixel marginal is exactly U(0,1):

        u = Phi(a*mu + sqrt(1-a^2)*f),  mu ~ N(0,1) per patch,  f unit-variance smooth field,  a = mix

    short_len / short_frac mix a short-correlation component into f.
    """
    a = float(np.clip(mix, 0.0, 1.0))
    mu = float(rng.standard_normal())
    f = smooth_field(rng, shape, corr_len)
    if short_len is not None and short_frac > 0:
        beta = float(np.clip(short_frac, 0.0, 1.0))
        f = np.sqrt(1.0 - beta) * f + np.sqrt(beta) * smooth_field(rng, shape, float(short_len))
    return normal_cdf(a * mu + np.sqrt(1.0 - a * a) * f)


def _log_uniform(rng: np.random.Generator, lo: float, hi: float) -> float:
    return float(np.exp(rng.uniform(np.log(lo), np.log(hi))))


def _softmax(g: np.ndarray, axis: int = 0) -> np.ndarray:
    g = g - g.max(axis=axis, keepdims=True)
    e = np.exp(g)
    return e / e.sum(axis=axis, keepdims=True)


@dataclass(frozen=True)
class PatchSettings:
    """All spatial-layout settings of the 3D dataset (per-pixel physics comes from data_generation)."""

    patch: int = DEFAULT_PATCH
    n_wl: int = 200
    n_materials_range: tuple[int, int] = N_MATERIALS_RANGE
    region_corr_len: tuple[float, float] = REGION_CORR_LEN
    region_softness: float = REGION_SOFTNESS
    region_bias_std: float = REGION_BIAS_STD
    conc_corr_len: tuple[float, float] = CONC_CORR_LEN
    conc_short_corr_len: tuple[float, float] = CONC_SHORT_CORR_LEN
    conc_short_fraction: tuple[float, float] = CONC_SHORT_FRACTION
    conc_patch_mix: tuple[float, float] = CONC_PATCH_MIX
    scale_corr_len: tuple[float, float] = SCALE_CORR_LEN
    scale_patch_mix: tuple[float, float] = SCALE_PATCH_MIX
    envelope_degree: int = ENVELOPE_DEGREE
    noise_scale_mode: str = NOISE_SCALE_MODE

    def as_dict(self) -> dict:
        d = {k: (list(v) if isinstance(v, tuple) else v) for k, v in self.__dict__.items()}
        # record the 1D per-pixel physics settings in effect
        d["pixel_physics_from_1d"] = {
            "amplitude": dg.amplitude_settings(),
            "linewidth": dg.linewidth_settings(),
            "envelope_families": list(dg.ENVELOPE_FAMILIES),
            "envelope_floor": float(dg.ENVELOPE_FLOOR),
            "noise_bank_scale_range": [float(v) for v in dg.NOISE_BANK_SCALE_RANGE],
        }
        return d


def synthesize_patch(seed: int, settings: PatchSettings | None = None) -> dict:
    """Deterministically generate one noise-free patch. Returns:

        cars_clean (S,P,P) float32   I = s*K*|E + chi_eff|^2/2
        raman      (S,P,P) float32   GT r = sqrt(2sK)*Im(chi_eff)
        nrb_amp    (S,P,P) float32   A_GT = sqrt(sK/2)*E
        eps        (P,P)   float32   effective concentration sum_k alpha_k*eps_k
        scale      (P,P)   float32   s
        label      (P,P)   int8      argmax material index
        meta       dict              seeds, envelope family, material peaks / widths, correlation lengths
    """
    st = settings or PatchSettings()
    P, S = int(st.patch), int(st.n_wl)
    if dg.AMPLITUDE_MODE != "physical":
        raise RuntimeError("rampinn3d only supports data_generation.AMPLITUDE_MODE='physical'")
    rng = np.random.default_rng([SEED_NAMESPACE, int(seed)])

    # ---- 1. envelope and materials (1D functions) ----
    n_mat = int(rng.integers(st.n_materials_range[0], st.n_materials_range[1] + 1))
    env_seed = int(rng.integers(0, 2**31 - 1))
    mat_seeds = [int(v) for v in rng.integers(0, 2**31 - 1, size=n_mat)]
    envelope, family = sample_envelope(env_seed, S, st.envelope_degree)
    materials = [sample_material(s, S) for s in mat_seeds]

    # ---- 2. material regions ----
    if n_mat == 1:
        alpha = np.ones((1, P, P))
        region_len = None
    else:
        region_len = _log_uniform(rng, *st.region_corr_len)
        g = np.stack([smooth_field(rng, (P, P), region_len) for _ in range(n_mat)])
        g = g + rng.normal(0.0, st.region_bias_std, size=(n_mat, 1, 1))
        # Hard argmax regions, then a small Gaussian blur of the one-hot maps -> narrow linear-mixing boundary band.
        onehot = np.stack([(g.argmax(axis=0) == k).astype(np.float64) for k in range(n_mat)])
        soft = np.stack([gaussian_blur(onehot[k], float(st.region_softness)) for k in range(n_mat)])
        soft = np.clip(soft, 0.0, None)
        alpha = soft / np.clip(soft.sum(axis=0, keepdims=True), 1e-12, None)
        # Pixels with a dominant share >= 0.99 snap back to exact one-hot (interior physics identical to 1D).
        dominant = alpha.max(axis=0, keepdims=True) >= 0.99
        alpha = np.where(dominant, (alpha == alpha.max(axis=0, keepdims=True)).astype(np.float64), alpha)
        alpha = alpha / alpha.sum(axis=0, keepdims=True)
    label = alpha.argmax(axis=0).astype(np.int8)

    # ---- 3. concentration fields, marginal exactly logU(EPSILON_RANGE) ----
    eps_lo, eps_hi = (float(v) for v in dg.EPSILON_RANGE)
    conc_len = _log_uniform(rng, *st.conc_corr_len)
    short_len = float(rng.uniform(*st.conc_short_corr_len))
    short_frac = float(rng.uniform(*st.conc_short_fraction))
    mix = float(rng.uniform(*st.conc_patch_mix))
    eps_k = np.stack([
        np.exp(np.log(eps_lo) + (np.log(eps_hi) - np.log(eps_lo))
               * _uniform_from_field(rng, (P, P), conc_len, mix, short_len=short_len, short_frac=short_frac))
        for _ in range(n_mat)
    ])

    # ---- 4. brightness field s, marginal exactly U(SCALE_RANGE) ----
    s_lo, s_hi = (float(v) for v in dg.SCALE_RANGE)
    scale_len = _log_uniform(rng, *st.scale_corr_len)
    scale = s_lo + (s_hi - s_lo) * _uniform_from_field(rng, (P, P), scale_len, float(rng.uniform(*st.scale_patch_mix)))

    # ---- 5. per-pixel physics (same formula as the 1D physical branch) ----
    K = float(dg.INTENSITY_SCALE)
    amp = np.sqrt(scale * K / 2.0)  # (P,P) field amplitude factor a = sqrt(sK/2)
    chi_eff = np.zeros((S, P, P), dtype=np.complex128)
    for k, m in enumerate(materials):
        chi_eff += (alpha[k] * eps_k[k])[None] * m["chi3"][:, None, None]
    field = amp[None] * (envelope[:, None, None] + chi_eff)
    cars_clean = np.abs(field) ** 2
    raman = 2.0 * amp[None] * chi_eff.imag
    nrb_amp = amp[None] * envelope[:, None, None]
    eps_eff = (alpha * eps_k).sum(axis=0)

    meta = {
        "seed": int(seed),
        "namespace": SEED_NAMESPACE,
        "envelope_family": family,
        "envelope_seed": env_seed,
        "n_materials": n_mat,
        "material_seeds": mat_seeds,
        "n_peaks": [m["n_peaks"] for m in materials],
        "fwhm_ch": [m["fwhm_ch"].tolist() for m in materials],
        "region_corr_len": region_len,
        "conc_corr_len": conc_len,
        "conc_short_corr_len": short_len,
        "conc_short_fraction": short_frac,
        "conc_patch_mix": mix,
        "scale_corr_len": scale_len,
        "boundary_fraction": float((alpha.max(axis=0) < 1.0).mean()),  # share of mixed (boundary) pixels
    }
    return {
        "cars_clean": cars_clean.astype(np.float32),
        "raman": raman.astype(np.float32),
        "nrb_amp": nrb_amp.astype(np.float32),
        "eps": eps_eff.astype(np.float32),
        "scale": scale.astype(np.float32),
        "label": label,
        "meta": meta,
        # diagnostics only (not stored)
        "_envelope": envelope,
        "_materials": materials,
        "_alpha": alpha,
        "_eps_k": eps_k,
    }


def add_bank_noise(clean: np.ndarray, bank: np.ndarray, rng: np.random.Generator,
                   scale_range: tuple[float, float] | None = None, mode: str = NOISE_SCALE_MODE,
                   return_info: bool = False):
    """Add noise-bank noise to a (S,P,P) clean patch: an independent bank row per pixel times a ~ U(scale_range).

    Same distribution as the 1D sample_noise (empirical_bank branch); a is drawn per patch or per pixel (mode).
    Returns clean + noise (float32), plus {"scale": a, "rms": noise rms} if return_info.
    """
    S, P, Q = clean.shape
    bank = np.asarray(bank)
    if bank.ndim != 2 or bank.shape[1] != S:
        raise ValueError(f"noise bank must be (N, S={S}), got {bank.shape}")
    lo, hi = (float(v) for v in (dg.NOISE_BANK_SCALE_RANGE if scale_range is None else scale_range))
    rows = rng.integers(0, bank.shape[0], size=P * Q)
    noise = bank[rows].astype(np.float32).T.reshape(S, P, Q)  # pixel i = y*Q + x gets row rows[i]
    if mode == "patch":
        a = np.float32(rng.uniform(lo, hi))
        noise = noise * a
    elif mode == "pixel":
        a = rng.uniform(lo, hi, size=(P, Q)).astype(np.float32)
        noise = noise * a[None]
    else:
        raise ValueError(f"noise scale mode must be 'patch' or 'pixel', got {mode!r}")
    out = clean.astype(np.float32) + noise
    if return_info:
        return out, {"scale": a, "rms": float(np.sqrt((noise.astype(np.float64) ** 2).mean()))}
    return out


def dataset_tag(bank_name: str, n_train: int, settings: PatchSettings | None = None, noise_mode: str = "field") -> str:
    """Tag used in dataset / weight names, e.g. `phys3d_eps0p002-0p03_pk1-6_nfield-cells_p32_tr2k`.

    Noise token: `nfield-{name}` = contiguous windows of the real residual field (default),
    `nbank-{name}` = independent bank rows per pixel (control).
    """
    st = settings or PatchSettings()
    lo, hi = dg.EPSILON_RANGE
    pk_lo, pk_hi = dg.N_PEAKS_RANGE
    tok = {"field": "nfield", "rows": "nbank"}.get(str(noise_mode))
    if tok is None:
        raise ValueError(f"noise_mode must be 'field' or 'rows', got {noise_mode!r}")
    return (f"phys3d_eps{dg._num_token(lo)}-{dg._num_token(hi)}_pk{pk_lo}-{pk_hi}_{tok}-{bank_name}"
            f"_p{int(st.patch)}{dg.train_size_token(int(n_train))}")
