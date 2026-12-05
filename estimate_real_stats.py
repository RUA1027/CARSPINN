# -*- coding: utf-8 -*-
"""Estimate generator settings (eps / linewidth / noise / scale ranges) from a real CARS cube + NRB reference (no GT needed).

Usage (from the repo root)::

    python estimate_real_stats.py --cube "all real data/user_real_data/cell_data/cells.tif" \
        --nrb-ref "all real data/cell_examples/nrb_ref.npy" [--out stats.json]

Works in the dimensionless ratio space of Camp (2016): I/I_ref = s * m(w) * |1 + rho*chi(w)|^2.
  [1] per-pixel scale s, [2] ripple amplitude -> rho = |chi_R/chi_NR| (eps = rho * E in the generator),
  [3] noise level, [4] Raman band position / FWHM from the padded-KK phase difference (cell - background),
  [5] suggested generator settings, [6] noise structure (std, intensity dependence, spectral ACF fit of the
      colored-noise model used by data_generation.sample_noise; needs a 3-D cube).
The cubic detrend absorbs part of very broad bands, so rho is a conservative (low) estimate.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np


def load_ref(path: Path) -> np.ndarray:
    path = Path(path)
    if path.suffix.lower() == ".npy":
        ref = np.load(path)
    else:
        ref = np.loadtxt(path)
        if ref.ndim == 2:  # two columns (axis, value): take the last one
            ref = ref[:, -1]
    ref = np.asarray(ref, dtype=np.float64).ravel()
    if np.any(ref <= 0):
        raise ValueError("NRB reference must be strictly positive (it is a divisor)")
    return ref


def load_cube_as_spectra(path: Path, n_wl: int) -> tuple[np.ndarray, tuple[int, ...]]:
    """Return the (N, S) spectra matrix and the original shape (spectral axis = the one of length n_wl)."""
    path = Path(path)
    if path.suffix.lower() in (".tif", ".tiff"):
        import tifffile

        arr = np.asarray(tifffile.imread(path))
    else:
        arr = np.load(path)
    arr = np.asarray(arr, dtype=np.float64)
    if arr.ndim == 2:
        if arr.shape[1] != n_wl:
            raise ValueError(f"2D input must be (N, S={n_wl}), got {arr.shape}")
        return arr, arr.shape
    if arr.ndim != 3:
        raise ValueError(f"expected 2D (N,S) or 3D cube, got {arr.shape}")
    axes = [i for i, n in enumerate(arr.shape) if n == n_wl]
    if len(axes) != 1:
        raise ValueError(f"cannot identify the spectral axis of length {n_wl} in shape {arr.shape}")
    spec = np.moveaxis(arr, axes[0], -1)  # (Y, X, S)
    return spec.reshape(-1, n_wl), arr.shape


def hilbert_fft(x: np.ndarray) -> np.ndarray:
    """Same FFT Hilbert transform as pi_losses.hilbert_transform (imaginary part of the analytic signal)."""
    n = x.shape[-1]
    X = np.fft.fft(x, axis=-1)
    h = np.zeros(n)
    if n % 2 == 0:
        h[0] = 1.0
        h[1 : n // 2] = 2.0
        h[n // 2] = 1.0
    else:
        h[0] = 1.0
        h[1 : (n + 1) // 2] = 2.0
    return np.fft.ifft(X * h, axis=-1).imag


def hilbert_fft_padded(x: np.ndarray, factor: int = 4) -> np.ndarray:
    """Edge-pad to `factor` x length, FFT Hilbert transform, crop the center (removes the periodic-wrap error)."""
    n = x.shape[-1]
    r = (factor - 1) * n // 2
    xp = np.pad(x, [(0, 0)] * (x.ndim - 1) + [(r, r)], mode="edge")
    return hilbert_fft(xp)[..., r : r + n]


def find_peaks_fwhm(y: np.ndarray, lo: int, hi: int, frac: float = 0.3) -> list[tuple[int, float, int]]:
    """Local maxima above frac*max in [lo, hi): (channel, height, FWHM), sorted by height."""
    out = []
    ymax = float(np.max(y[lo:hi]))
    if ymax <= 0:
        return out
    for k in range(lo + 1, hi - 1):
        if y[k] > y[k - 1] and y[k] >= y[k + 1] and y[k] > frac * ymax:
            out.append((int(k), float(y[k]), fwhm_at_half_max(y, k)))
    out.sort(key=lambda t: -t[1])
    return out


def detrend_cubic(m: np.ndarray) -> np.ndarray:
    """Subtract a least-squares cubic trend from every row."""
    s = m.shape[1]
    t = np.linspace(-1.0, 1.0, s)
    v = np.vander(t, 4)
    coef = np.linalg.lstsq(v, m.T, rcond=None)[0]
    return m - (v @ coef).T


def fwhm_at_half_max(y: np.ndarray, k: int) -> int:
    h = y[k] / 2.0
    lo = k
    while lo > 0 and y[lo] > h:
        lo -= 1
    hi = k
    while hi < len(y) - 1 and y[hi] > h:
        hi += 1
    return int(hi - lo)


def estimate_noise_structure(cube_yxs: np.ndarray, n_samples: int = 30000, n_sim: int = 1000, seed: int = 0) -> dict:
    """[6] Noise structure: total sigma, intensity dependence, spectral ACF and a fit of the colored-noise parameters.

    cube_yxs: (Y, X, S). Returns a dict; `suggest_color` can be passed to data_generation.set_noise_model(color=...).
    """
    rng = np.random.default_rng(seed)
    c = np.asarray(cube_yxs, dtype=np.float64)
    ny, nx, s = c.shape
    ys = rng.integers(1, ny - 1, n_samples)
    xs = rng.integers(1, nx - 1, n_samples)
    r_rows = (c[ys, xs] - 0.5 * (c[ys - 1, xs] + c[ys + 1, xs])) / np.sqrt(1.5)
    r_cols = (c[ys, xs] - 0.5 * (c[ys, xs - 1] + c[ys, xs + 1])) / np.sqrt(1.5)
    v_rows, v_cols = float(np.median(r_rows.var(axis=1))), float(np.median(r_cols.var(axis=1)))
    direction = "across rows (y)" if v_rows >= v_cols else "across columns (x)"
    r = r_rows if v_rows >= v_cols else r_cols
    level = c[ys, xs]

    # drop the 2% of pixels with the largest residual variance (cell edges)
    keep = r.var(axis=1) <= np.percentile(r.var(axis=1), 98)
    r, level = r[keep], level[keep]
    sigma_total = float(np.sqrt((r ** 2).mean()))

    # sigma(w) vs intensity: constant (additive) / sqrt(I) (shot) / I (multiplicative)
    sig_ch = r.std(axis=0)
    mean_i = level.mean(axis=0)
    fits = {}
    for name, x in (("constant", np.ones_like(mean_i)), ("sqrt_intensity", np.sqrt(mean_i)), ("intensity", mean_i)):
        k = float((x @ sig_ch) / (x @ x))
        fits[name] = float(1 - ((sig_ch - k * x) ** 2).sum() / ((sig_ch - sig_ch.mean()) ** 2).sum())

    def acf(z2d: np.ndarray, lags: int = 12) -> np.ndarray:
        z = z2d - z2d.mean(axis=1, keepdims=True)
        a0 = (z * z).mean()
        return np.array([(z[:, :-k] * z[:, k:]).mean() / a0 for k in range(1, lags + 1)])

    measured = acf(r)
    offset_share = float(r.mean(axis=1).var() / sigma_total ** 2)

    # same synthesis as data_generation._filtered_unit_noise (fixed random numbers for all candidates)
    L = 2 * s
    f = np.fft.rfftfreq(L)
    W1 = np.fft.rfft(rng.standard_normal((n_sim, L)), axis=1)
    W2 = np.fft.rfft(rng.standard_normal((n_sim, L)), axis=1)
    Wn = rng.standard_normal((n_sim, s))

    def unit(Fw, center, width):
        H = np.exp(-0.5 * ((f - center) / width) ** 2)
        y = np.fft.irfft(Fw * H, n=L, axis=1)
        var = (H[0] ** 2 + 2 * np.sum(H[1:-1] ** 2) + H[-1] ** 2) / L
        st = (L - s) // 2
        return y[:, st:st + s] / np.sqrt(var)

    low = unit(W2, 0.0, 0.006)
    best = None
    # grid search (~20 s): the band component depends only on (center, width)
    for center in np.arange(0.05, 0.151, 0.01):
        for width in np.arange(0.03, 0.121, 0.02):
            band = unit(W1, center, width)
            for fl in (0.0, 0.05, 0.10):
                for fb in np.arange(0.10, 0.61, 0.04):
                    if fb + fl >= 0.95:
                        continue
                    z = np.sqrt(1 - fb - fl) * Wn + np.sqrt(fb) * band + np.sqrt(fl) * low
                    a = acf(z)
                    off = float(z.mean(axis=1).var() / (z ** 2).mean())
                    err = float(np.sqrt(((a - measured) ** 2).mean())) + 0.5 * abs(off - offset_share)
                    if best is None or err < best[0]:
                        best = (err, fb, center, width, fl, a)
    err, fb, center, width, fl, a_fit = best
    return {
        "residual_direction": direction,
        "var_across_rows": v_rows,
        "var_across_cols": v_cols,
        "sigma_total": sigma_total,
        "sigma_vs_intensity_r2": fits,
        "acf_measured": [float(v) for v in measured],
        "acf_model": [float(v) for v in a_fit],
        "acf_rmse": float(np.sqrt(((a_fit - measured) ** 2).mean())),
        "offset_share": offset_share,
        "suggest_color": {"band_fraction": round(float(fb), 3), "band_center": round(float(center), 3),
                          "band_width": round(float(width), 3), "low_fraction": round(float(fl), 3), "low_width": 0.006,
                          "fraction_jitter": 0.5},
        # (0, 1.4 sigma): measured noise sits in the upper middle of the range; (0, 0.002) on cells.tif
        "suggest_std_range": [0.0, round(1.4 * sigma_total, 4)],
    }


def pct(a: np.ndarray, q=(5, 25, 50, 75, 95)) -> dict:
    return {f"p{int(x)}": float(v) for x, v in zip(q, np.percentile(a, q))}


def main() -> None:
    ap = argparse.ArgumentParser(description="Estimate epsilon / linewidth / noise / scale from a real CARS cube.")
    ap.add_argument("--cube", required=True, help="cells.tif (S,Y,X) or .npy (S,Y,X)/(N,S)")
    ap.add_argument("--nrb-ref", required=True, help="NRB reference spectrum (.npy or .txt), length S")
    ap.add_argument("--edge-frac", type=float, default=0.10, help="ignore this fraction of channels at both ends")
    ap.add_argument("--max-pixels", type=int, default=200_000, help="random subsample if the cube is larger")
    ap.add_argument("--out", default=None, help="optional JSON summary path")
    ap.add_argument("--plot", default=None, help="optional PNG path: phase-difference curve with detected bands")
    ap.add_argument("--skip-noise-structure", action="store_true", help="skip section [6] (noise spectrum fit, ~1 min)")
    args = ap.parse_args()

    ref = load_ref(Path(args.nrb_ref))
    s_len = int(ref.size)
    spectra, shape = load_cube_as_spectra(Path(args.cube), s_len)
    # [6] needs spatial neighbours: reshape to (Y, X, S) before subsampling (skipped for 2-D input)
    noise_struct = None
    if len(shape) == 3 and not args.skip_noise_structure:
        cube_yxs = spectra.reshape(tuple(n for n in shape if n != s_len) + (s_len,))
        noise_struct = estimate_noise_structure(cube_yxs)
    if spectra.shape[0] > args.max_pixels:
        rng = np.random.default_rng(0)
        spectra = spectra[rng.choice(spectra.shape[0], args.max_pixels, replace=False)]
    n_pix = spectra.shape[0]
    lo = int(round(args.edge_frac * s_len))
    hi = s_len - lo
    print(f"cube {shape} -> {n_pix} spectra x {s_len} channels; interior channels [{lo}, {hi})")

    # ---- 1) ratio space and per-pixel scale s ----
    ratio = spectra / ref[None, :]
    scale = np.median(ratio, axis=1)
    print("\n[1] per-pixel scale s = median(I/I_ref):", pct(scale))
    bg = scale <= np.percentile(scale, 30)
    cell = scale >= np.percentile(scale, 70)

    # ---- 2) detrended ripple -> rho = |chi_R/chi_NR| ----
    det = detrend_cubic(ratio)
    ptp = np.ptp(det[:, lo:hi], axis=1)
    rho = ptp / (2.0 * scale)
    print("[2] ripple ptp of detrended I/I_ref (interior):  BG", pct(ptp[bg]), "\n                                                 CELL", pct(ptp[cell]))
    print("    rho = |chi_R/chi_NR| ~ ptp/(2s):             BG", pct(rho[bg]), "\n                                                 CELL", pct(rho[cell]))

    # ---- 3) noise ----
    d2_raw = spectra[:, 2:] - 2 * spectra[:, 1:-1] + spectra[:, :-2]
    sigma_raw = d2_raw.std(axis=1) / np.sqrt(6.0)
    level = np.median(spectra, axis=1)
    sigma_rel = sigma_raw / level
    d2_ratio = ratio[:, 2:] - 2 * ratio[:, 1:-1] + ratio[:, :-2]
    sigma_ratio = d2_ratio.std(axis=1) / np.sqrt(6.0)
    print("[3] noise sigma (raw units, from 2nd differences):", pct(sigma_raw))
    print("    noise sigma / median intensity (relative):     ", pct(sigma_rel))
    print("    noise sigma in ratio units (I/I_ref):          ", pct(sigma_ratio))
    print(f"    modulation-to-noise ratio (cell, ratio units): {np.median(ptp[cell]) / np.median(sigma_ratio[cell]):.1f}")

    # ---- 4) band center / width: KK phase (cell - background), cubic detrend (minimal PEC) ----
    phi = hilbert_fft_padded(0.5 * np.log(ratio))
    dphi = detrend_cubic((phi[cell].mean(axis=0) - phi[bg].mean(axis=0))[None, :])[0]
    bands = find_peaks_fwhm(dphi, lo, hi, frac=0.3)
    print("[4] Raman bands from padded-KK phase difference (cell - background), cubic-detrended:")
    for k, h, w in bands:
        print(f"    band at ch{k}: height {h:+.4f} (~rho_cell - rho_bg), FWHM {w} channels")
    if not bands:
        print("    no band above 30% of the maximum found in the interior")
    # cross-check: the Re-like difference spectrum is dispersive; lobe separation = FWHM
    d = det[cell].mean(axis=0) - det[bg].mean(axis=0)
    k_min = int(lo + np.argmin(d[lo:hi]))
    k_max = int(lo + np.argmax(d[lo:k_min])) if k_min - lo > 2 else int(lo + np.argmax(d[lo:hi]))
    fwhm_lobes = int(abs(k_max - k_min))
    print(f"    cross-check (Re-like d = detrended I/I_ref, cell - bg): +lobe ch{k_max} ({d[k_max]:+.4f}), "
          f"-lobe ch{k_min} ({d[k_min]:+.4f}) -> lobe separation {fwhm_lobes} ch (= FWHM if a single Lorentzian; "
          "cubic detrend widens it)")
    if args.plot:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        fig, axs = plt.subplots(2, 1, figsize=(11, 7), constrained_layout=True)
        axs[0].plot(dphi, lw=1.2)
        for k, h, w in bands:
            axs[0].axvline(k, color="k", ls="--", lw=0.8)
            axs[0].text(k + 1, h, f"ch{k}, FWHM {w}", fontsize=8)
        axs[0].axvspan(0, lo, color="gray", alpha=0.15)
        axs[0].axvspan(hi, s_len, color="gray", alpha=0.15)
        axs[0].set_title("padded-KK phase, cell minus background, cubic detrended  (~ rho_cell - rho_bg, Im-like)")
        axs[1].plot(d, lw=1.2, color="tab:red")
        axs[1].axhline(0, color="k", lw=0.5)
        axs[1].set_title("detrended I/I_ref, cell minus background  (Re-like dispersive lineshape)")
        axs[1].set_xlabel("channel")
        fig.savefig(args.plot, dpi=90)
        print("wrote", args.plot)

    # ---- 5) generator settings ----
    rho_cell = float(np.median(rho[cell]))
    rho_bg = float(np.median(rho[bg]))
    rho_lo = float(np.percentile(rho[bg], 10))
    rho_hi = float(np.percentile(rho[cell], 90))
    fwhm_est = float(bands[0][2]) if bands else float(fwhm_lobes)
    print("\n[5] suggested generator settings (data_generation.py)")
    print(f"    rho (physical |chi_R/chi_NR|): background ~{rho_bg:.4f}, cell ~{rho_cell:.4f}; 10-90% span {rho_lo:.4f}..{rho_hi:.4f}")
    print(f"    EPSILON (generator, = rho*E with E~0.7..1.0 at the band): cell ~{0.7*rho_cell:.4f}..{rho_cell:.4f}; "
          f"if sampling, log-uniform over ~[{0.7*rho_lo:.4f}, {rho_hi:.4f}]")
    print(f"    LINEWIDTH_FWHM_CH ~ ({max(2.0, round(0.4*fwhm_est)):.0f}, {round(1.3*fwhm_est):.0f})   # main band FWHM ~{fwhm_est:.0f} ch; keep the low end small enough for the narrow shoulders")
    print(f"    NOISE_STD: relative noise {np.median(sigma_rel):.4f} of the intensity level; generator level E^2/2 ~ 0.3 "
          f"=> NOISE_STD ~ {0.3*np.median(sigma_rel):.4f} (current 0.001 is ~{0.001/(0.3*np.median(sigma_rel)):.1f}x noisier)")
    print(f"    per-pixel scale s span (for a ratio-space generator): [{np.percentile(scale,1):.3f}, {np.percentile(scale,99):.3f}]")

    # ---- 6) noise structure -> data_generation.NOISE_STD_RANGE / NOISE_COLOR ----
    if noise_struct is not None:
        ns = noise_struct
        print(f"\n[6] noise structure (residual {ns['residual_direction']}; var rows {ns['var_across_rows']:.3g} vs cols {ns['var_across_cols']:.3g})")
        print(f"    total sigma {ns['sigma_total']:.5f};  sigma(channel) vs intensity R^2: "
              + ", ".join(f"{k} {v:+.2f}" for k, v in ns["sigma_vs_intensity_r2"].items())
              + "   (highest R^2 = the noise law; 'constant' = additive, which is what the generator assumes)")
        print("    ACF measured lag1..12: " + " ".join(f"{v:+.3f}" for v in ns["acf_measured"]))
        print("    ACF model    lag1..12: " + " ".join(f"{v:+.3f}" for v in ns["acf_model"]) + f"   (rmse {ns['acf_rmse']:.4f})")
        print(f"    suggested NOISE_COLOR = {ns['suggest_color']}")
        print(f"    suggested NOISE_STD_RANGE = {tuple(ns['suggest_std_range'])}   "
              f"(generate_lowsnr_splits.py --noise-std-range {ns['suggest_std_range'][0]} {ns['suggest_std_range'][1]})")

    if args.out:
        summary = {
            "cube": str(args.cube), "nrb_ref": str(args.nrb_ref), "n_pixels": int(n_pix), "n_channels": s_len,
            "scale": pct(scale), "ptp_bg": pct(ptp[bg]), "ptp_cell": pct(ptp[cell]),
            "rho_bg": pct(rho[bg]), "rho_cell": pct(rho[cell]),
            "sigma_raw": pct(sigma_raw), "sigma_rel": pct(sigma_rel), "sigma_ratio": pct(sigma_ratio),
            "bands_padded_kk": [{"center_ch": k, "height": h, "fwhm_ch": w} for k, h, w in bands],
            "re_lobes_crosscheck": {"plus_lobe_ch": k_max, "minus_lobe_ch": k_min, "separation_ch": fwhm_lobes},
            "suggest": {"epsilon_cell": [0.7 * rho_cell, rho_cell], "epsilon_range": [0.7 * rho_lo, rho_hi],
                        "fwhm_ch_range": [max(2.0, round(0.4 * fwhm_est)), round(1.3 * fwhm_est)],
                        "noise_std_generator": 0.3 * float(np.median(sigma_rel))},
            "noise_structure": noise_struct,
        }
        Path(args.out).write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
        print("wrote", args.out)


if __name__ == "__main__":
    main()
