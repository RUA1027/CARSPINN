# -*- coding: utf-8 -*-
"""3D evaluation metrics and known-truth diagnostics.

1. evaluate_patches (test set): pixel metrics reuse the 1D utils on flattened (N*P*P, S) pixels (mse selects the best
   checkpoint), plus map metrics on the per-pixel integral map A = int r:
       map_corr      Pearson(A_pred, A_gt)
       map_rmse_rel  sqrt(mean((A_pred - A_gt)^2)) / std(A_gt)
       map_noise_px  robust 4-neighbour high-pass sigma of the residual map (same definition as score_real_cube.noise_px)
2. ladder_diagnostic (known truth): real NRB reference shape x one Lorentzian band (ch87, FWHM 19 or 10) x uniform
   concentration eps, plus real test noise. Reports band mean / GT (amplitude calibration) and pixel band noise / KK+PEC.
   KK+PEC is not used as an amplitude ruler.
"""
from __future__ import annotations

import numpy as np
import torch

import _paths  # noqa: F401
import data_generation as dg
from losses3d import flatten_pixels
from score_real_cube import _robust_sigma, kk_pec_reference
from utils import _edge_crop, amplitude_log2_ratio, integral_physical, linearity_fit, mse_physical, pearson_physical

# Mean background intensity of cells.tif (0.795 on the noise-bank pixels): brightness of the ladder patches.
LADDER_LEVEL = 0.8
LADDER_EPS = (0.0, 0.005, 0.01, 0.02, 0.03)
LADDER_FWHM = (19.0, 10.0)
LADDER_CENTER = 87


def integral_maps(cube: np.ndarray | torch.Tensor) -> np.ndarray:
    """(N,S,P,Q) -> (N,P,Q): per-pixel edge-cropped integral (same cropping as utils.integral_physical)."""
    a = cube.detach().cpu().numpy() if hasattr(cube, "detach") else np.asarray(cube)
    sl = _edge_crop(a.shape[1])
    return a[:, sl].sum(axis=1).astype(np.float64)


def highpass_noise_px(maps: np.ndarray) -> float:
    """Robust sigma / sqrt(1.25) of the 4-neighbour residual of (N,P,Q) maps (interior pixels only)."""
    m = np.asarray(maps, dtype=np.float64)
    r = (m[:, 1:-1, 1:-1] - 0.25 * (m[:, :-2, 1:-1] + m[:, 2:, 1:-1] + m[:, 1:-1, :-2] + m[:, 1:-1, 2:])) / np.sqrt(1.25)
    return float(_robust_sigma(r.ravel()))


def _forward_batches(model, loader, device):
    preds, trues, nrbs = [], [], []
    for x, y in loader:
        r, a = model(x.to(device))
        preds.append(r.float().cpu())
        nrbs.append(a.float().cpu())
        trues.append(y)
    return torch.cat(preds), torch.cat(trues), torch.cat(nrbs)


@torch.no_grad()
def evaluate_patches(model, loader, device, test_ds=None) -> dict:
    """The loader must not shuffle; with test_ds its eps / nrb_amp give the concentration linearity and NRB error."""
    was_training = model.training
    model.eval()
    pred, true, nrb = _forward_batches(model, loader, device)
    if was_training:
        model.train()
    pf, tf = flatten_pixels(pred), flatten_pixels(true)
    out = {
        "mse": float(mse_physical(pf, tf)),
        "pearson": float(pearson_physical(pf, tf)),
        "amp_log2": float(amplitude_log2_ratio(pf, tf)),
        "amp_fit": linearity_fit(integral_physical(tf), integral_physical(pf)),
        "n_patches": int(pred.shape[0]),
        "n_pixels": int(pf.shape[0]),
    }
    if test_ds is not None and getattr(test_ds, "eps", None) is not None:
        eps = np.asarray(test_ds.eps[: pred.shape[0]], dtype=np.float64).reshape(-1)
        out["eps_fit"] = linearity_fit(eps, integral_physical(pf))
        out["eps_fit_gt"] = linearity_fit(eps, integral_physical(tf))
    if test_ds is not None and getattr(test_ds, "nrb_amp", None) is not None:
        gt_nrb = torch.from_numpy(np.asarray(test_ds.nrb_amp[: pred.shape[0]], dtype=np.float32))
        out["nrb_rel"] = float(torch.mean(torch.abs(nrb - gt_nrb) / gt_nrb.clamp_min(1e-6)))
    # ---- map metrics ----
    A_p, A_t = integral_maps(pred), integral_maps(true)
    R = A_p - A_t
    std_t = float(A_t.std())
    out["map_corr"] = float(np.corrcoef(A_p.ravel(), A_t.ravel())[0, 1]) if std_t > 0 else float("nan")
    out["map_rmse_rel"] = float(np.sqrt((R**2).mean()) / std_t) if std_t > 0 else float("nan")
    out["map_noise_px"] = highpass_noise_px(R)
    out["map_noise_gt_px"] = highpass_noise_px(A_t)  # pixel-scale structure of the GT map itself (reference)
    return out


def format_eval(m: dict) -> str:
    s = f"mse={m['mse']:.3e} pearson={m['pearson']:.3f} amp_log2={m['amp_log2']:.3f} amp_fit(slope={m['amp_fit']['slope']:.3f},r2={m['amp_fit']['r2']:.3f})"
    if "eps_fit" in m:
        s += f" eps_r2={m['eps_fit']['r2']:.3f}(gt {m['eps_fit_gt']['r2']:.3f})"
    if "nrb_rel" in m:
        s += f" nrb_rel={m['nrb_rel']:.3f}"
    s += f" | map corr={m['map_corr']:.3f} rmse_rel={m['map_rmse_rel']:.3f} noise_px={m['map_noise_px']:.2e}(gt {m['map_noise_gt_px']:.1e})"
    return s


# ---------------------------------------------------------------------------
# Known-truth ladder diagnostic
# ---------------------------------------------------------------------------
def band_from_fwhm(center: int, fwhm: float, n_wl: int) -> tuple[int, int]:
    """Same as score_real_cube.detect_band: peak +- FWHM/2 (at least +-3) -> [lo, hi)."""
    hw = max(3, int(round(float(fwhm) / 2)))
    return max(0, int(center) - hw), min(int(n_wl), int(center) + hw + 1)


def ladder_patch(nrb_ref: np.ndarray, eps: float, *, fwhm_ch: float, center_ch: int, patch: int, level: float = LADDER_LEVEL) -> dict:
    """Noise-free patch (all pixels identical): real NRB shape + one band + uniform concentration eps.

    A = sqrt(I_ref) (I_ref = reference scaled to mean `level`), amp = mean(A), E = A/amp:
    I = |amp*(E + eps*chi)|^2, GT r = 2*amp*eps*Im(chi), A_GT = amp*E (same formula as physics3d / 1D).
    """
    ref = np.asarray(nrb_ref, dtype=np.float64).ravel()
    S = ref.size
    I_ref = ref * (float(level) / ref.mean())
    A = np.sqrt(I_ref)
    amp = float(A.mean())
    E = A / amp
    nu = dg.frequency_axis(S)
    chi = dg.build_chi3(np.array([[1.0, nu[int(center_ch)], float(fwhm_ch) / (2.0 * (S - 1))]]), nu=nu)
    I = np.abs(amp * (E + float(eps) * chi)) ** 2
    r = 2.0 * amp * float(eps) * chi.imag
    P = int(patch)
    tile = lambda v: np.broadcast_to(v[:, None, None], (S, P, P)).astype(np.float32).copy()
    return {"cars_clean": tile(I), "raman": tile(r), "nrb_amp": tile(A), "I_ref": I_ref, "band": band_from_fwhm(center_ch, fwhm_ch, S)}


def kk_pec_physical(x: np.ndarray, I_ref: np.ndarray) -> np.ndarray:
    """KK+PEC reference converted to physical units: Im_phys = KK_ratio * 2*sqrt(I_ref)."""
    kk = kk_pec_reference(np.asarray(x, dtype=np.float32), np.asarray(I_ref, dtype=np.float64))
    return kk.astype(np.float64) * (2.0 * np.sqrt(np.asarray(I_ref, dtype=np.float64)))[:, None, None]


@torch.no_grad()
def ladder_diagnostic(model, device, nrb_ref: np.ndarray, noise_source, *, patch: int = 32, n_rep: int = 4,
                      eps_list=LADDER_EPS, fwhm_list=LADDER_FWHM, center_ch: int = LADDER_CENTER, level: float = LADDER_LEVEL,
                      noise_seed: int = 7, noise_scale: float = 1.0, with_kk: bool = True) -> list[dict]:
    """n_rep patches (different noise) per (fwhm, eps); returns rows with

        net_ratio / kk_ratio     band mean / GT band mean (nan at eps = 0)
        net_noise / kk_noise     robust high-pass sigma of the pixel band map; noise_ratio = net_noise / kk_noise

    noise_source: a noise_field3d source (test split); an (N,S) array is treated as independent bank rows.
    """
    import noise_field3d as nf

    src = noise_source
    if isinstance(src, np.ndarray):
        src = nf.BankRowSource(src, name="bank", split="test")
    was_training = model.training
    model.eval()
    rows = []
    for fwhm in fwhm_list:
        for eps in eps_list:
            base = ladder_patch(nrb_ref, float(eps), fwhm_ch=float(fwhm), center_ch=int(center_ch), patch=int(patch), level=level)
            lo, hi = base["band"]
            rng = np.random.default_rng([noise_seed, int(round(fwhm * 100)), int(round(eps * 1e6))])
            xs = np.stack([(base["cars_clean"] + src.draw(int(patch), rng, (noise_scale, noise_scale), "patch")).astype(np.float32)
                           for _ in range(int(n_rep))])
            r, _ = model(torch.from_numpy(xs).to(device))
            r = r.float().cpu().numpy().astype(np.float64)
            gt_band = float(base["raman"][lo:hi].mean())
            net_maps = r[:, lo:hi].mean(axis=1)
            row = {"fwhm": float(fwhm), "eps": float(eps), "band": [int(lo), int(hi)], "gt_band_mean": gt_band,
                   "net_band_mean": float(net_maps.mean()), "net_noise": highpass_noise_px(net_maps),
                   "net_ratio": float(net_maps.mean() / gt_band) if gt_band > 0 else float("nan")}
            if with_kk:
                kk_maps = np.stack([kk_pec_physical(xs[i], base["I_ref"])[lo:hi].mean(axis=0) for i in range(xs.shape[0])])
                row["kk_band_mean"] = float(kk_maps.mean())
                row["kk_noise"] = highpass_noise_px(kk_maps)
                row["kk_ratio"] = float(kk_maps.mean() / gt_band) if gt_band > 0 else float("nan")
                row["noise_ratio"] = float(row["net_noise"] / row["kk_noise"]) if row["kk_noise"] > 0 else float("nan")
            rows.append(row)
    if was_training:
        model.train()
    return rows


def print_ladder(rows: list[dict], name: str = "RamPINN3D") -> None:
    fwhms = sorted({r["fwhm"] for r in rows})
    for f in fwhms:
        sub = [r for r in rows if r["fwhm"] == f]
        lo, hi = sub[0]["band"]
        print(f"[ladder] FWHM {f:g} ch, band ch{lo}-{hi - 1}: band mean ÷ GT (1.00 = exact)   |   pixel band noise ÷ KK+PEC")
        print(f"  {'ε':>7} | {'KK+PEC':>7} {name:>10} | {'noise ' + name:>18} {'noise KK':>10} {'ratio':>7}")
        for r in sub:
            kkr = f"{r['kk_ratio']:7.2f}" if "kk_ratio" in r and np.isfinite(r["kk_ratio"]) else f"{'—':>7}"
            nr = f"{r['net_ratio']:10.2f}" if np.isfinite(r["net_ratio"]) else f"{'—':>10}"
            kkn = f"{r['kk_noise']:10.2e}" if "kk_noise" in r else f"{'—':>10}"
            rat = f"{r['noise_ratio']:7.2f}" if "noise_ratio" in r and np.isfinite(r["noise_ratio"]) else f"{'—':>7}"
            print(f"  {r['eps']:7.3f} | {kkr} {nr} | {r['net_noise']:18.2e} {kkn} {rat}")
