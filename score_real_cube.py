# -*- coding: utf-8 -*-
"""Score Raman-like cubes on a real CARS cube without ground truth.

Reference: Camp (2016)-style KK + PEC (per pixel, no SVD denoising):
    phi = H_pad[0.5 * ln(I / I_ref)], PEC = asymmetric polynomial baseline of phi, Im = sqrt(I/I_ref) * sin(phi - baseline).
The reference is not ground truth; it shows what a per-pixel linear method achieves.

Usage (from the repo root)::

    python score_real_cube.py --cube "all real data/user_real_data/cell_data/cells.tif" \\
        --nrb-ref "all real data/cell_examples/nrb_ref.npy" \\
        --pred outputs/cell_hyperspectral_raman_XXX.tif [--pred other.tif ...] \\
        [--band 77 98] [--out score.json] [--fig score.png]

Metrics (on the band-averaged map, 6-px border excluded):
    cnr_px            (cell mean - background mean) / per-pixel noise
    corr_ref_s2       Pearson correlation with the reference after Gaussian sigma=2 smoothing
    neff_band_bg      effective number of independent noise channels in the band (background)
    acf1_bg           lag-1 spectral autocorrelation of background noise
    stripe_ratio      row-mean std / column-mean std of the high-passed map (> 1 = horizontal stripes)
    bg_argmax_in_band fraction of background pixels whose maximum lies inside the band
    bg_spur_ratio     largest off-band background value / in-band cell mean (spurious peaks)
    amp_slope/_r2     pixel-wise linear fit of the method map against the reference map (sigma=3)
    psd_fc            spatial frequency where the power spectrum drops to 2x the noise floor
Only numpy is required (tifffile for TIF, matplotlib for figures); scipy is avoided on purpose
(OpenMP runtime conflict with torch on Windows).
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from estimate_real_stats import hilbert_fft_padded, load_ref

BORDER = 6


# ---------------------------------------------------------------------------
# I/O
# ---------------------------------------------------------------------------
def load_cube_syx(path: str | Path, n_wl: int | None = None) -> np.ndarray:
    """Load a cube (.tif/.tiff/.npy) as (S,Y,X); the spectral axis is the one of length n_wl (or the shortest)."""
    path = Path(path)
    if path.suffix.lower() in (".tif", ".tiff"):
        import tifffile

        arr = np.asarray(tifffile.imread(path))
    else:
        arr = np.load(path)
    if arr.ndim != 3:
        raise ValueError(f"{path}: expected a 3-D cube, got shape {arr.shape}")
    if n_wl is not None:
        axes = [i for i, n in enumerate(arr.shape) if n == int(n_wl)]
        if len(axes) != 1:
            raise ValueError(f"{path}: cannot identify the spectral axis of length {n_wl} in shape {arr.shape}")
        ax = axes[0]
    else:
        ax = int(np.argmin(arr.shape))
    return np.ascontiguousarray(np.moveaxis(arr, ax, 0), dtype=np.float32)


# ---------------------------------------------------------------------------
# Reference: KK + PEC
# ---------------------------------------------------------------------------
def asym_poly_baseline(y: np.ndarray, deg: int = 4, p: float = 0.05, iters: int = 15) -> np.ndarray:
    """Row-wise asymmetrically weighted polynomial baseline (weight p above, 1-p below). y: (N, S)."""
    n, s = y.shape
    t = np.linspace(-1.0, 1.0, s)
    P = np.stack([t**k for k in range(deg + 1)], axis=1)  # (S, d+1)
    w = np.ones_like(y)
    base = np.zeros_like(y)
    for _ in range(iters):
        PW = P[None, :, :] * w[:, :, None]  # (N, S, d+1)
        A = np.einsum("nsk,sj->nkj", PW, P)
        b = np.einsum("nsk,ns->nk", PW, y)
        c = np.linalg.solve(A, b[:, :, None])[:, :, 0]
        base = c @ P.T
        w = np.where(y > base, p, 1.0 - p)
    return base


def kk_pec_reference(cube_syx: np.ndarray, nrb_ref: np.ndarray, pad: int = 4, deg: int = 4, p: float = 0.05,
                     iters: int = 15, batch: int = 20000) -> np.ndarray:
    """KK (edge padding) + polynomial PEC; returns the Im cube (S,Y,X) float32 (ratio space, dimensionless)."""
    s, h, w = cube_syx.shape
    ref = np.asarray(nrb_ref, dtype=np.float64).ravel()
    if ref.size != s:
        raise ValueError(f"nrb_ref length {ref.size} != cube spectral length {s}")
    spec = cube_syx.reshape(s, -1).T
    out = np.empty(spec.shape, dtype=np.float32)
    for i in range(0, spec.shape[0], batch):
        r = np.clip(spec[i:i + batch].astype(np.float64) / ref[None, :], 1e-6, None)
        phi = hilbert_fft_padded(0.5 * np.log(r), factor=pad)
        dphi = phi - asym_poly_baseline(phi, deg=deg, p=p, iters=iters)
        out[i:i + batch] = (np.sqrt(r) * np.sin(dphi)).astype(np.float32)
    return out.T.reshape(s, h, w)


def detect_band(ref_cube: np.ndarray, edge_frac: float = 0.05) -> dict:
    """Highest peak of the mean reference spectrum and its FWHM -> band [lo, hi) (peak +- FWHM/2, at least +-3)."""
    m = ref_cube.reshape(ref_cube.shape[0], -1).mean(axis=1)
    s = m.size
    e = max(1, int(round(edge_frac * s)))
    k = int(e + np.argmax(m[e:s - e]))
    half = m[k] / 2.0
    lo = k
    while lo > 0 and m[lo] > half:
        lo -= 1
    hi = k
    while hi < s - 1 and m[hi] > half:
        hi += 1
    fwhm = int(hi - lo)
    hw = max(3, int(round(fwhm / 2)))
    return {"lo": max(0, k - hw), "hi": min(s, k + hw + 1), "peak": k, "fwhm": fwhm}


# ---------------------------------------------------------------------------
# Image helpers (numpy only)
# ---------------------------------------------------------------------------
def gaussian_blur(img: np.ndarray, sigma: float) -> np.ndarray:
    """Reflect padding + FFT Gaussian low-pass. sigma <= 0 returns the input."""
    if sigma <= 0:
        return img.astype(np.float64)
    r = int(np.ceil(4 * sigma))
    a = np.pad(img.astype(np.float64), r, mode="reflect")
    fy = np.fft.fftfreq(a.shape[0])[:, None]
    fx = np.fft.fftfreq(a.shape[1])[None, :]
    H = np.exp(-2.0 * (np.pi * sigma) ** 2 * (fy**2 + fx**2))
    return np.real(np.fft.ifft2(np.fft.fft2(a) * H))[r:-r, r:-r]


def erode(mask: np.ndarray, iterations: int) -> np.ndarray:
    m = mask.copy()
    for _ in range(int(iterations)):
        p = np.pad(m, 1, mode="constant", constant_values=False)
        m = p[1:-1, 1:-1] & p[:-2, 1:-1] & p[2:, 1:-1] & p[1:-1, :-2] & p[1:-1, 2:]
    return m


def otsu_threshold(v: np.ndarray) -> float:
    h, e = np.histogram(v, 256)
    c = (e[:-1] + e[1:]) / 2
    w0 = np.cumsum(h)
    w1 = w0[-1] - w0
    m0 = np.cumsum(h * c)
    between = (m0[-1] * w0 - m0 * w0[-1]) ** 2 / (w0 * w1 * w0[-1] + 1e-12)
    return float(c[np.nanargmax(between)])


def short_name(name: str, width: int = 40) -> str:
    """Shorten long names for display (head~tail); JSON keeps the full name."""
    name = str(name)
    if len(name) <= width:
        return name
    k = (width - 1) // 2
    return name[:k] + "~" + name[-(width - 1 - k):]


def _crop(a: np.ndarray, c: int = BORDER) -> np.ndarray:
    return a[..., c:-c, c:-c]


def cell_background_masks(ref_band_map: np.ndarray, smooth: float = 4.0, erosion: int = 6) -> tuple[np.ndarray, np.ndarray]:
    """Reference band map -> smooth -> Otsu -> erode each class -> drop border. Returns (cell, bg) boolean maps."""
    s = gaussian_blur(ref_band_map, smooth)
    thr = otsu_threshold(_crop(s).ravel())
    cell = s > thr
    border = np.zeros_like(cell)
    border[BORDER:-BORDER, BORDER:-BORDER] = True
    return erode(cell, erosion) & border, erode(~cell, erosion) & border


def _robust_sigma(z: np.ndarray, axis=None) -> np.ndarray:
    return 1.4826 * np.median(np.abs(z - np.median(z, axis=axis, keepdims=True)), axis=axis)


def _psd_cutoff(img: np.ndarray) -> float:
    a = _crop(img).astype(np.float64)
    a = a - a.mean()
    n = min(a.shape)
    a = a[:n, :n]
    w = np.hanning(n)[:, None] * np.hanning(n)[None, :]
    F = np.abs(np.fft.fftshift(np.fft.fft2(a * w))) ** 2
    yy, xx = np.indices(F.shape)
    r = np.hypot(yy - n // 2, xx - n // 2).astype(int)
    rad = np.bincount(r.ravel(), F.ravel()) / np.maximum(np.bincount(r.ravel()), 1)
    f = np.arange(rad.size) / n
    floor = np.median(rad[(f > 0.35) & (f < 0.5)])
    below = np.where(rad[1:n // 2] < 2 * floor)[0]
    return float(f[1:n // 2][below[0]]) if below.size else 0.5


# ---------------------------------------------------------------------------
# Scoring
# ---------------------------------------------------------------------------
def score_map(cube: np.ndarray, band: dict, cell: np.ndarray, bg: np.ndarray, ref_band_map: np.ndarray | None = None,
              max_noise_pixels: int = 20000, seed: int = 0, exclude: np.ndarray | None = None) -> dict:
    """All metrics of one method (cube: (S,Y,X), same size as the reference).

    exclude: optional (Y,X) mask of pixels left out of the per-pixel noise statistics (e.g. noise-bank pixels).
    """
    lo, hi = band["lo"], band["hi"]
    s = cube.shape[0]
    bm = cube[lo:hi].mean(axis=0).astype(np.float64)
    c = _crop(bm)
    d = c[1:-1, 1:-1] - 0.25 * (c[:-2, 1:-1] + c[2:, 1:-1] + c[1:-1, :-2] + c[1:-1, 2:])
    if exclude is not None:
        d = d[~_crop(np.asarray(exclude, dtype=bool))[1:-1, 1:-1]]
    noise_px = float(_robust_sigma(d) / np.sqrt(1.25))
    cell_mean, bg_mean = float(bm[cell].mean()), float(bm[bg].mean())
    out = {
        "noise_px": noise_px,
        "cell_mean": cell_mean,
        "bg_mean": bg_mean,
        "cell_minus_bg": cell_mean - bg_mean,
        "cnr_px": (cell_mean - bg_mean) / noise_px if noise_px > 0 else float("nan"),
    }
    if ref_band_map is not None:
        a = _crop(gaussian_blur(bm, 2)).ravel()
        b = _crop(gaussian_blur(ref_band_map, 2)).ravel()
        out["corr_ref_s2"] = float(np.corrcoef(a, b)[0, 1])
        x3 = _crop(gaussian_blur(ref_band_map, 3)).ravel()
        y3 = _crop(gaussian_blur(bm, 3)).ravel()
        slope, intercept = np.polyfit(x3, y3, 1)
        resid = y3 - (slope * x3 + intercept)
        out["amp_slope"], out["amp_intercept"] = float(slope), float(intercept)
        out["amp_r2"] = float(1 - (resid**2).sum() / ((y3 - y3.mean()) ** 2).sum())

    # Background noise structure: per-channel 4-neighbour residuals, spectral correlation on background pixels
    ys, xs = np.nonzero(bg)
    keep = (ys > 0) & (ys < bg.shape[0] - 1) & (xs > 0) & (xs < bg.shape[1] - 1)
    ys, xs = ys[keep], xs[keep]
    if ys.size > max_noise_pixels:
        sel = np.random.default_rng(seed).choice(ys.size, max_noise_pixels, replace=False)
        ys, xs = ys[sel], xs[sel]
    cub = cube.astype(np.float64)
    r = (cub[:, ys, xs] - 0.25 * (cub[:, ys - 1, xs] + cub[:, ys + 1, xs] + cub[:, ys, xs - 1] + cub[:, ys, xs + 1])) / np.sqrt(1.25)
    s_ch = float(_robust_sigma(r[lo:hi], axis=1).mean())
    s_band = float(_robust_sigma(r[lo:hi].mean(axis=0)))
    out["neff_band_bg"] = (s_ch / s_band) ** 2 if s_band > 0 else float("nan")
    z = r - r.mean(axis=1, keepdims=True)
    out["acf1_bg"] = float((z[:-1] * z[1:]).mean() / (z * z).mean())

    hp = bm - gaussian_blur(bm, 8)
    rows, cols = _crop(hp).mean(axis=1), _crop(hp).mean(axis=0)
    out["stripe_ratio"] = float(rows.std() / cols.std())

    am = np.argmax(cube[:, bg], axis=0)
    out["bg_argmax_in_band"] = float(np.mean((am >= lo) & (am < hi)))
    bg_spec = cube[:, bg].mean(axis=1)
    cell_spec = cube[:, cell].mean(axis=1)
    e = max(1, int(round(0.05 * s)))
    off = np.ones(s, dtype=bool)
    off[:e] = False
    off[s - e:] = False
    off[max(0, lo - band["fwhm"]):min(s, hi + band["fwhm"])] = False
    denom = float(cell_spec[lo:hi].mean())
    out["bg_spur_ratio"] = float(bg_spec[off].max() / denom) if off.any() and denom > 0 else float("nan")
    out["psd_fc"] = _psd_cutoff(bm)
    return out


def score_predictions(cube_in: np.ndarray, preds: dict[str, np.ndarray], nrb_ref: np.ndarray,
                      band: tuple[int, int] | None = None, ref: np.ndarray | None = None,
                      exclude_mask: np.ndarray | None = None) -> dict:
    """Score the KK+PEC reference and each prediction. cube_in / preds are (S,Y,X); pass `ref` to reuse a KK+PEC cube.

    exclude_mask: optional (Y,X) mask removed from the background mask and noise statistics (for all methods alike);
    pass the noise bank's bank_mask when the model was trained with that bank.
    """
    if ref is None:
        ref = kk_pec_reference(cube_in, nrb_ref)
    b = detect_band(ref)
    if band is not None:
        b = {"lo": int(band[0]), "hi": int(band[1]), "peak": int((band[0] + band[1]) // 2), "fwhm": int(band[1] - band[0])}
    ref_bm = ref[b["lo"]:b["hi"]].mean(axis=0)
    cell, bg = cell_background_masks(ref_bm)
    excl = None
    if exclude_mask is not None:
        excl = np.asarray(exclude_mask, dtype=bool)
        if excl.shape != bg.shape:
            raise ValueError(f"exclude_mask shape {excl.shape} != image shape {bg.shape}")
        bg = bg & ~excl
    ref_nrb = np.asarray(nrb_ref, dtype=np.float64).ravel()
    result = {
        "band": b,
        "mask_fraction": {"cell": float(cell.mean()), "bg": float(bg.mean())},
        "excluded_pixels": 0 if excl is None else int(excl.sum()),
        "amp_slope_expected_physical": float(2.0 * np.sqrt(ref_nrb[b["lo"]:b["hi"]].mean())),
        "methods": {"KK+PEC (reference)": score_map(ref, b, cell, bg, ref_band_map=ref_bm, exclude=excl)},
        "gates": {},
    }
    r0 = result["methods"]["KK+PEC (reference)"]
    for name, cube in preds.items():
        if cube.shape != ref.shape:
            raise ValueError(f"{name}: shape {cube.shape} != reference {ref.shape}")
        m = score_map(cube, b, cell, bg, ref_band_map=ref_bm, exclude=excl)
        result["methods"][name] = m
        result["gates"][name] = {
            "cnr_px >= reference": bool(m["cnr_px"] >= r0["cnr_px"]),
            "neff_band_bg >= 5": bool(m["neff_band_bg"] >= 5.0),
            "bg_spur_ratio <= reference": bool(m["bg_spur_ratio"] <= r0["bg_spur_ratio"]),
            "stripe_ratio <= 1.2 x reference": bool(m["stripe_ratio"] <= 1.2 * r0["stripe_ratio"]),
        }
    return result


def print_scorecard(result: dict) -> None:
    b = result["band"]
    print(f"band ch{b['lo']}-{b['hi'] - 1} (peak ch{b['peak']}, FWHM {b['fwhm']} ch)   "
          f"masks: cell {result['mask_fraction']['cell']:.2f}, bg {result['mask_fraction']['bg']:.2f}"
          + (f"   (noise-bank pixels excluded: {result['excluded_pixels']})" if result.get("excluded_pixels") else ""))
    keys = [("cnr_px", "{:.2f}"), ("corr_ref_s2", "{:.3f}"), ("neff_band_bg", "{:.1f}"), ("acf1_bg", "{:+.2f}"),
            ("stripe_ratio", "{:.2f}"), ("bg_argmax_in_band", "{:.2f}"), ("bg_spur_ratio", "{:.2f}"),
            ("amp_slope", "{:.3f}"), ("amp_intercept", "{:.4f}"), ("psd_fc", "{:.3f}"), ("noise_px", "{:.3g}")]
    names = list(result["methods"])
    w = max(len(short_name(n)) for n in names) + 2
    print("method".ljust(w) + "".join(k.rjust(max(len(k), 8) + 2) for k, _ in keys))
    for n in names:
        m = result["methods"][n]
        cells = []
        for k, fmt in keys:
            v = m.get(k)
            s = "-" if v is None or (isinstance(v, float) and not np.isfinite(v)) else fmt.format(v)
            cells.append(s.rjust(max(len(k), 8) + 2))
        print(short_name(n).ljust(w) + "".join(cells))
    print(f"(amp_slope expected for physical-unit outputs vs this reference: {result['amp_slope_expected_physical']:.2f})")
    for n, g in result["gates"].items():
        print(f"gates [{short_name(n)}]: " + "  ".join(f"{k}: {'PASS' if ok else 'FAIL'}" for k, ok in g.items()))


def save_figure(result: dict, ref: np.ndarray, preds: dict[str, np.ndarray], path: str | Path) -> None:
    import sys

    import matplotlib

    if "matplotlib.pyplot" not in sys.modules:  # headless backend on the command line; keep the notebook backend
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    b = result["band"]
    cubes = {"KK+PEC (reference)": ref, **preds}
    n = len(cubes)
    fig, ax = plt.subplots(3, n, figsize=(4.2 * n, 11), constrained_layout=True, squeeze=False)
    bm_ref = ref[b["lo"]:b["hi"]].mean(axis=0)
    cell, bg = cell_background_masks(bm_ref)
    for j, (name, cube) in enumerate(cubes.items()):
        bm = cube[b["lo"]:b["hi"]].mean(axis=0)
        for i, sig in enumerate((0, 2)):
            v = gaussian_blur(bm, sig) if sig else bm
            lo_v, hi_v = np.percentile(_crop(v), [1, 99.5])
            ax[i, j].imshow(v, cmap="magma", vmin=lo_v, vmax=hi_v)
            ax[i, j].set_title(f"{short_name(name, 34)}\nband ch{b['lo']}-{b['hi'] - 1}" + (f", gauss σ={sig}" if sig else ", raw"), fontsize=9)
            ax[i, j].set_axis_off()
        ch = np.arange(cube.shape[0])
        ax[2, j].plot(ch, cube[:, cell].mean(axis=1), label="cell mean")
        ax[2, j].plot(ch, cube[:, bg].mean(axis=1), ls="--", label="background mean")
        ax[2, j].axvspan(b["lo"], b["hi"] - 1, color="grey", alpha=0.15)
        m = result["methods"][name]
        ax[2, j].set_title(f"CNR/px {m['cnr_px']:.1f}  N_eff {m['neff_band_bg']:.1f}  spur {m['bg_spur_ratio']:.2f}", fontsize=9)
        ax[2, j].set_xlabel("channel")
        ax[2, j].legend(fontsize=8)
    fig.savefig(path, dpi=90)
    plt.close(fig)


def to_jsonable(obj):
    if isinstance(obj, dict):
        return {k: to_jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (np.floating, float)):
        return float(obj) if np.isfinite(obj) else None
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.bool_,)):
        return bool(obj)
    return obj


def main(argv: list[str] | None = None) -> dict:
    ap = argparse.ArgumentParser(description="Score Raman-like cubes on a real CARS cube without ground truth (KK+PEC reference).")
    ap.add_argument("--cube", required=True, help="input CARS cube (.tif/.npy), spectral axis of length len(nrb_ref)")
    ap.add_argument("--nrb-ref", required=True, help="NRB reference spectrum (.npy/.txt)")
    ap.add_argument("--pred", action="append", default=[], help="Raman-like cube to score (repeatable)")
    ap.add_argument("--band", nargs=2, type=int, metavar=("LO", "HI"), default=None, help="override band [LO, HI) in channels")
    ap.add_argument("--out", default=None, help="JSON output path")
    ap.add_argument("--fig", default=None, help="PNG output path")
    ap.add_argument("--exclude-bank", default=None,
                    help="noise bank .npz (real_noise_bank.py): exclude its bank_mask pixels from background noise statistics")
    args = ap.parse_args(argv)

    ref_spec = load_ref(Path(args.nrb_ref))
    cube = load_cube_syx(args.cube, n_wl=ref_spec.size)
    preds = {Path(p).stem: load_cube_syx(p, n_wl=ref_spec.size) for p in args.pred}
    excl = None
    if args.exclude_bank:
        with np.load(args.exclude_bank, allow_pickle=False) as z:
            excl = np.asarray(z["bank_mask"], dtype=bool)
        print(f"excluding {int(excl.sum())} noise-bank pixels from background statistics")
    print(f"cube {cube.shape}; computing KK+PEC reference ...")
    ref = kk_pec_reference(cube, ref_spec)
    result = score_predictions(cube, preds, ref_spec, band=None if args.band is None else tuple(args.band), ref=ref,
                               exclude_mask=excl)
    print_scorecard(result)
    if args.out:
        Path(args.out).write_text(json.dumps(to_jsonable(result), indent=2, ensure_ascii=False), encoding="utf-8")
        print("wrote", args.out)
    if args.fig:
        save_figure(result, ref, preds, args.fig)
        print("wrote", args.fig)
    return result


if __name__ == "__main__":
    main()
