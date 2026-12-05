import numpy as np
import torch


def min_max_normalize(spectra: torch.Tensor, eps: float = 1e-8):
    """
    Normalize each sample in the spectra tensor independently to the range [0, 1].

    Args:
        spectra (torch.Tensor): Input tensor of shape (batch, s).
        eps (float): Small constant to avoid division by zero.

    Returns:
        torch.Tensor: Normalized tensor of shape (batch, s).
    """
    # Compute min and max along each row (i.e. for each sample)
    min_val, _ = spectra.min(dim=1, keepdim=True)
    max_val, _ = spectra.max(dim=1, keepdim=True)
    mean_val = spectra.mean(dim=1, keepdim=True)
    normalized = (spectra - min_val) / (max_val - min_val + eps)
    return normalized


def _edge_crop(n: int) -> slice:
    """Crop 5% at each end (the paper crops 50 of 1000 points); scales with length: 1000->50, 200->10, 130->7."""
    n = int(n)
    margin = max(1, int(round(n * 50 / 1000)))
    if 2 * margin >= n:
        margin = max(1, n // 10)
    return slice(margin, n - margin)


def mse_metric(pred, true):
    """Mean Squared Error on min-max normalized spectra, edges cropped."""
    pred_n = min_max_normalize(pred)
    true_n = min_max_normalize(true)
    sl = _edge_crop(pred_n.shape[-1])
    return torch.mean((pred_n[:, sl] - true_n[:, sl]) ** 2)


def rmse_metric(pred, true):
    """Root Mean Squared Error."""
    return torch.sqrt(mse_metric(pred, true))


def psnr_metric(pred, true) -> torch.Tensor:
    """Peak Signal-to-Noise Ratio."""
    pred_n = min_max_normalize(pred)
    true_n = min_max_normalize(true)
    mse = mse_metric(pred, true)
    if mse == 0:
        return torch.tensor(float("inf"))
    max_val = torch.max(true_n)
    return 20 * torch.log10(max_val) - 10 * torch.log10(mse)


def spectral_angle_mapper(pred, true):
    """
    Spectral Angle Mapper (SAM):
    Computes the average angle (in radians) between spectral vectors at each pixel.
    A smaller SAM indicates closer spectral alignment.
    """
    # Compute dot products along the spectral dimension
    pred_n = min_max_normalize(pred)
    true_n = min_max_normalize(true)
    dot = torch.sum(pred_n * true_n, axis=-1)
    # Compute the norm of each spectral vector
    norm_pred = torch.linalg.norm(pred_n, axis=-1)
    norm_true = torch.linalg.norm(true_n, axis=-1)
    # Compute cosine similarity; add epsilon to avoid division by zero
    eps = 1e-8
    cos_angle = dot / (norm_pred * norm_true + eps)
    # Clamp values to the valid range [-1, 1] to avoid NaNs due to floating point errors
    cos_angle = torch.clip(cos_angle, -1, 1)
    angles = torch.arccos(cos_angle)
    return torch.mean(angles)


def min_max_normalize_np(spectra: np.ndarray, eps: float = 1e-8) -> np.ndarray:
    """
    Normalize each sample in the spectra array independently to the range [0, 1].

    Args:
        spectra (np.ndarray): Input array of shape (batch, s).
        eps (float): Small constant to avoid division by zero.

    Returns:
        np.ndarray: Normalized array of shape (batch, s).
    """
    # Compute min and max along each row (i.e. for each sample)
    min_val = spectra.min(axis=1, keepdims=True)
    max_val = spectra.max(axis=1, keepdims=True)
    # exactly the same normalization as in the PyTorch version
    return (spectra - min_val) / (max_val - min_val + eps)


def mse_metric_np(pred: np.ndarray, true: np.ndarray) -> float:
    """
    Mean Squared Error between normalized pred and true.
    """
    pred_n = min_max_normalize_np(pred)
    true_n = min_max_normalize_np(true)
    return np.mean((pred_n - true_n) ** 2)


def psnr_metric_np(pred: np.ndarray, true: np.ndarray) -> float:
    """
    Peak Signal-to-Noise Ratio.
    """
    # replicate the normalization calls even though mse_metric also normalizes
    pred_n = min_max_normalize_np(pred)
    true_n = min_max_normalize_np(true)

    mse = mse_metric_np(pred, true)
    if mse == 0:
        return float("inf")
    # max over all entries of the normalized true array
    max_val = np.max(true_n)
    # same formula: 20*log10(MAX) - 10*log10(MSE)
    return 20 * np.log10(max_val) - 10 * np.log10(mse)


# ---------------------------------------------------------------------------
# Physical-amplitude metrics: no min-max normalization (absolute scale is what the physical pipeline preserves).
# ---------------------------------------------------------------------------
def _crop(a, b):
    sl = _edge_crop(a.shape[-1])
    return a[..., sl], b[..., sl]


def mse_physical(pred, true):
    """MSE in physical units, edges cropped, no normalization."""
    p, t = _crop(pred, true)
    return torch.mean((p - t) ** 2)


# A spectrum whose GT energy / integral is below these thresholds is treated as peak-free (no Raman).
EMPTY_GT_ENERGY = 1e-12
EMPTY_GT_INTEGRAL = 1e-6


def pearson_physical(pred, true, eps: float = 1e-12):
    """Mean per-spectrum Pearson correlation (shape only). Peak-free spectra are excluded; nan if all are peak-free."""
    p, t = _crop(pred, true)
    p = p - p.mean(dim=-1, keepdim=True)
    t = t - t.mean(dim=-1, keepdim=True)
    num = (p * t).sum(dim=-1)
    den = torch.sqrt((p * p).sum(dim=-1) * (t * t).sum(dim=-1)) + eps
    valid = (t * t).sum(dim=-1) > EMPTY_GT_ENERGY
    if not bool(valid.any()):
        return torch.tensor(float("nan"))
    return torch.mean((num / den)[valid])


def integral_physical(x):
    """Per-spectrum integral after edge cropping (proxy for concentration), shape [batch]."""
    sl = _edge_crop(x.shape[-1])
    return x[..., sl].sum(dim=-1)


def amplitude_log2_ratio(pred, true, eps: float = 1e-12):
    """mean |log2(int pred / int true)|: 0 = exact amplitude, 1 = off by 2x on average. Peak-free spectra excluded."""
    ip = integral_physical(pred).clamp_min(eps)
    it_raw = integral_physical(true)
    valid = it_raw > EMPTY_GT_INTEGRAL
    if not bool(valid.any()):
        return torch.tensor(float("nan"))
    it = it_raw.clamp_min(eps)
    return torch.mean(torch.abs(torch.log2(ip / it))[valid])


def linearity_fit(x, y) -> dict:
    """Least-squares fit y = slope*x + intercept and R^2 (numpy or torch, 1-D).

    Used for int r_hat vs int r_GT (amplitude fidelity, ideal slope 1 / R^2 1) and int r_hat vs epsilon (linearity).
    """
    x = np.asarray(x.detach().cpu().numpy() if hasattr(x, "detach") else x, dtype=np.float64).ravel()
    y = np.asarray(y.detach().cpu().numpy() if hasattr(y, "detach") else y, dtype=np.float64).ravel()
    if x.size != y.size or x.size < 2:
        raise ValueError(f"need >=2 paired samples, got {x.size} and {y.size}")
    slope, intercept = np.polyfit(x, y, 1)
    resid = y - (slope * x + intercept)
    ss_res = float((resid ** 2).sum())
    ss_tot = float(((y - y.mean()) ** 2).sum())
    r2 = 1.0 - ss_res / ss_tot if ss_tot > 0 else float("nan")
    return {"slope": float(slope), "intercept": float(intercept), "r2": float(r2), "n": int(x.size)}
