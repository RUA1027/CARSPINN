import torch
import torch.nn.functional as F
import torch.fft


def hilbert_transform(x: torch.Tensor) -> torch.Tensor:
    """
    Compute the Hilbert transform along the last dimension of a real-valued tensor.

    The Hilbert transform produces the analytic signal from a real-valued input,
    where the output is the imaginary part of the analytic signal. This is achieved
    by performing a Fast Fourier Transform (FFT), applying a filter to retain only
    positive frequencies (with appropriate scaling), and then taking the inverse FFT.

    Important: this implementation is done fully in PyTorch and supports GPU acceleration
    and backpropagation.

    Parameters
    ----------
    x : torch.Tensor
        Input tensor of shape (batch, s), where 'batch' can be any leading dimensions
        and 's' is the size of the last dimension. The tensor must be real-valued.

    Returns
    -------
    torch.Tensor
        The imaginary part of the analytic signal, with the same shape as the input (batch, s).
        This represents the Hilbert transform of the input.

    Notes
    -----
    - The implementation uses PyTorch's FFT functions for efficiency.
    - For even-length signals, the Nyquist frequency is handled appropriately.
    - For odd-length signals, the filter is adjusted accordingly.
    - The function assumes the input is real-valued; complex inputs may produce unexpected results.

    Examples
    --------
    >>> import torch
    >>> x = torch.randn(2, 10)  # Batch of 2, length 10
    >>> ht = hilbert_transform(x)
    >>> ht.shape
    torch.Size([2, 10])
    """
    X = torch.fft.fft(x, dim=-1)
    n = x.shape[-1]
    h = torch.zeros(n, device=x.device, dtype=X.dtype)
    if n % 2 == 0:
        h[0] = 1.0
        h[1 : n // 2] = 2.0
        h[n // 2] = 1.0
    else:
        h[0] = 1.0
        h[1 : (n + 1) // 2] = 2.0
    X = X * h
    x_analytic = torch.fft.ifft(X, dim=-1)
    return x_analytic.imag


# ---------------------------------------------------------------------------
# Padded Hilbert transform (added; hilbert_transform above is the official version).
# The FFT treats a finite window as periodic, so the slowly decaying Lorentzian tails create a false step at
# the window seam. Padding before the transform removes most of this error (median KK-target error on the
# synthetic set: no padding 0.56, taper 0.32, edge 0.33, zero 0.45).
# ---------------------------------------------------------------------------
KK_PAD_MODES = ("taper", "edge", "zero")


def hilbert_transform_padded(x: torch.Tensor, pad_factor: int = 4, pad_mode: str = "taper") -> torch.Tensor:
    """
    Pad along the last dimension, apply the FFT Hilbert transform, crop back to the original length.

    Parameters
    ----------
    x : torch.Tensor
        Real tensor of shape (..., s).
    pad_factor : int
        Padded length ~ pad_factor * s. 1 = no padding (identical to hilbert_transform).
    pad_mode : {"taper", "edge", "zero"}
        "taper" (default): decay smoothly from the edge values to 0 with a half-cosine window.
        "edge": replicate the edge values (as in CRIKit).
        "zero": zero padding (reference only).

    Returns
    -------
    torch.Tensor
        Hilbert transform with the same shape as x (differentiable, GPU-compatible).
    """
    factor = int(pad_factor)
    if factor < 1:
        raise ValueError(f"pad_factor must be >= 1, got {pad_factor}")
    if factor == 1:
        return hilbert_transform(x)
    if pad_mode not in KK_PAD_MODES:
        raise ValueError(f"pad_mode must be one of {KK_PAD_MODES}, got {pad_mode!r}")

    n = x.shape[-1]
    r = (factor - 1) * n // 2
    if r == 0:  # nothing to pad for n=1
        return hilbert_transform(x)
    lead_shape = x.shape[:-1]
    # F.pad replicate mode needs a 3-D (N, 1, n) input.
    x3 = x.reshape(-1, 1, n)
    if pad_mode == "edge":
        xp = F.pad(x3, (r, r), mode="replicate")
    elif pad_mode == "zero":
        xp = F.pad(x3, (r, r), mode="constant", value=0.0)
    else:
        # taper: half-cosine window w goes 1 -> 0, continuous at the seam and at the periodic wrap-around.
        k = torch.arange(1, r + 1, device=x.device, dtype=x.dtype)
        w = 0.5 * (1.0 + torch.cos(torch.pi * k / r))
        left = x3[..., :1] * w.flip(-1)
        right = x3[..., -1:] * w
        xp = torch.cat([left, x3, right], dim=-1)
    hp = hilbert_transform(xp)
    return hp[..., r : r + n].reshape(*lead_shape, n)


def composite_loss(
    y_raman: torch.Tensor,
    y_res: torch.Tensor,
    y_nrb: torch.Tensor,
    x_cars: torch.Tensor,
    lambdas: dict[str, float],
    return_components: bool = False,
    kk_pad_factor: int = 1,
    kk_pad_mode: str = "taper",
):
    """
    Computes a composite loss function for training a physics-informed neural network (PINN)
    in the context of coherent anti-Stokes Raman spectroscopy (CARS) and Raman spectrum estimation.
    The loss combines three components:
    - MSE loss: Measures fidelity between the predicted resonant component and ground truth Raman spectrum.
    - KK loss: Enforces the Kramers-Kronig relation by comparing the predicted resonant component
        to the Hilbert transform of the estimated resonant part (CARS minus non-resonant background).
    - NRB loss: Penalizes high-frequency variations in the predicted non-resonant background
        using first and second derivative terms for smoothness.
    Args:
            y_raman (torch.Tensor): Ground truth Raman spectrum of shape [batch, s].
            y_res (torch.Tensor): Predicted resonant component of shape [batch, s].
            y_nrb (torch.Tensor): Predicted non-resonant background of shape [batch, s].
            x_cars (torch.Tensor): Input raw CARS spectrum of shape [batch, s].
            lambdas (dict[str, float]): Dictionary containing loss weights for 'mse', 'kk', and 'nrb'.
                    If a key is missing, its weight defaults to 1.
            return_components (bool, optional): If True, returns a tuple (total_loss, components_dict)
                    where components_dict contains individual loss values. Defaults to False.
            kk_pad_factor (int, optional): padding factor of the Hilbert transform in the KK term
                    (see hilbert_transform_padded). Default 1 = no padding, identical to official RamPINN.
            kk_pad_mode (str, optional): "taper" (default), "edge" or "zero". Ignored if kk_pad_factor=1.

    Returns:
            torch.Tensor or tuple: The total composite loss as a scalar tensor. If return_components
            is True, returns a tuple (total_loss, components_dict) where components_dict is a dict
            with keys 'mse', 'kk', 'nrb' and their respective scalar values.

    """
    # Fidelity Loss: Mean Squared Error between predicted Raman and ground truth.
    mse_loss = torch.mean((y_res - y_raman) ** 2)

    # KK Loss: enforce that the resonant part matches the Hilbert transform of (CARS - NRB).
    resonant_estimate = x_cars - y_nrb
    expected_raman = hilbert_transform_padded(resonant_estimate, pad_factor=kk_pad_factor, pad_mode=kk_pad_mode)
    kk_loss_val = torch.mean((y_res - expected_raman) ** 2)

    # NRB Smoothness Loss: penalize high-frequency changes in the NRB estimate.
    nrb_loss = torch.mean((y_nrb[:, 1:] - y_nrb[:, :-1]) ** 2)
    second_deriv = torch.mean((y_nrb[:, 2:] - 2 * y_nrb[:, 1:-1] + y_nrb[:, :-2]) ** 2)

    total_loss = lambdas.get("mse", 1.0) * mse_loss + lambdas.get("kk", 1.0) * kk_loss_val + lambdas.get("nrb", 1.0) * (second_deriv + nrb_loss)

    if return_components:
        components = {"mse": mse_loss.item(), "kk": kk_loss_val.item(), "nrb": nrb_loss.item() + second_deriv.item()}
        return total_loss, components

    return total_loss


def loss_like_vector(
    _: torch.Tensor,
    y_res: torch.Tensor,
    y_nrb: torch.Tensor,
    x_cars: torch.Tensor,
    lambdas: dict[str, float],
) -> torch.Tensor:
    """
    Computes a composite loss function for training a physics-informed neural network (PINN) model,
    combining mean squared error (MSE), Kramers-Kronig (KK) relation enforcement, and non-resonant
    background (NRB) smoothness penalties.
    This loss function is designed for signal decomposition tasks, such as separating resonant and
    non-resonant components in coherent anti-Stokes Raman scattering (CARS) spectroscopy. It enforces
    physical constraints like the KK relation between resonant and non-resonant parts, while promoting
    smoothness in the NRB estimate.
    Parameters
    ----------
    _ : torch.Tensor
        Placeholder tensor (unused in the current implementation). Typically represents predicted
        resonant output, but set to a constant MSE loss here.
    y_res : torch.Tensor
        Predicted resonant component of the signal. Shape should match the expected output dimensions.
    y_nrb : torch.Tensor
        Predicted non-resonant background (NRB) component of the signal. Used for smoothness penalties
        and KK relation computation.
    x_cars : torch.Tensor
        Input CARS signal data. Used in the KK loss to estimate the resonant part.
    lambdas : dict[str, float]
        Dictionary of weighting coefficients for different loss components. Expected keys:
        - "mse": Weight for the MSE loss (currently fixed to 1.0).
        - "kk": Weight for the Kramers-Kronig loss.
        - "nrb": Weight for the NRB smoothness loss (combines first and second derivative penalties).
    Returns
    -------
    torch.Tensor
        The total composite loss value, a scalar tensor, computed as a weighted sum of:
        - MSE loss (fixed to 1.0).
        - KK loss: Enforces that the resonant part matches the Hilbert transform of (x_cars - y_nrb).
        - NRB smoothness loss: Penalizes high-frequency changes and curvature in y_nrb using first
          and second differences.
    Notes
    -----
    - The MSE loss is currently hardcoded to 1.0 and not computed from inputs. Uncomment and modify
      the relevant lines to include actual MSE computation (e.g., between y_res and a target).
    - The KK loss relies on a `safe_kk_loss` function, which should implement the Kramers-Kronig
      relation check.
    - NRB smoothness is enforced via absolute differences (first derivative) and second derivatives
      to reduce noise in the NRB estimate.
    - This function assumes batched inputs (e.g., y_res.shape[0] is batch size) and operates along
      the feature dimension for differences.
    """

    mse_loss = 1  # loss_fn(y_res, y_raman)
    # KK Loss: enforce that the resonant part matches the Hilbert transform of (CARS - NRB).
    # resonant_estimate = x_cars - y_nrb
    # expected_raman = hilbert_transform(resonant_estimate)
    # kk_loss_val = loss_fn(y_res, expected_raman)
    kk_loss_val = safe_kk_loss(y_res, x_cars, y_nrb)

    # NRB Smoothness Loss: penalize high-frequency changes in the NRB estimate.
    nrb_loss = torch.mean(torch.abs((y_nrb[:, 1:] - y_nrb[:, :-1])))
    second_deriv = torch.mean((torch.abs(y_nrb[:, 2:] - 2 * y_nrb[:, 1:-1] + y_nrb[:, :-2])))
    # print(mse_loss.item(), kk_loss_val.item(), nrb_loss.item(), second_deriv.item())

    total_loss = lambdas.get("mse", 1.0) * mse_loss + lambdas.get("kk", 1.0) * kk_loss_val + lambdas.get("nrb", 1.0) * (second_deriv + nrb_loss)
    return total_loss


def loss_fn(recon_x: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
    """
    Computes a combined loss function consisting of L1 loss and a weighted KL divergence.
    The inputs are first normalized by dividing by their sum along the last dimension (with a small epsilon for numerical stability).
    The loss is calculated as the L1 loss between the flattened reconstructed and target tensors, plus 0.1 times the KL divergence
    between the log of the reconstructed tensor (plus epsilon) and the target tensor, using batchmean reduction.
    Args:
        recon_x (torch.Tensor): Reconstructed tensor, last dim = spectral length.
        x (torch.Tensor): Target tensor, same spectral length as recon_x.
    Returns:
        torch.Tensor: The computed loss value as a scalar tensor.
    """

    recon_x = recon_x / (torch.sum(recon_x, dim=-1, keepdim=True) + 1e-8)

    x = x / (torch.sum(x, dim=-1, keepdim=True) + 1e-8)

    n_wl = int(recon_x.shape[-1])
    BCE = F.l1_loss(recon_x.reshape(-1, n_wl), x.reshape(-1, n_wl)) + 0.1 * F.kl_div(
        torch.log(recon_x + 1e-8), x, reduction="batchmean"
    )
    return BCE


def safe_kk_loss(y_res: torch.Tensor, x_cars: torch.Tensor, y_nrb: torch.Tensor) -> torch.Tensor:
    """
    Computes a numerically stable KK loss using L1 + KL divergence
    between the predicted resonant signal and the Hilbert transform
    of (x_cars - y_nrb).
    """
    with torch.no_grad():
        resonant_estimate = x_cars - y_nrb
        expected_raman = hilbert_transform(resonant_estimate)

    # Normalize both (to act like probability distributions)
    # y_res_n = y_res / (y_res.sum(dim=-1, keepdim=True) + 1e-8)
    # exp_n = expected_raman / (expected_raman.sum(dim=-1, keepdim=True) + 1e-8)

    # Clamp for safety
    # y_res_n = torch.clamp(y_res_n, min=1e-6, max=1.0)
    # exp_n = torch.clamp(exp_n, min=1e-6, max=1.0)

    # L1 + KL divergence
    l1 = F.l1_loss(y_res, expected_raman)
    # kl = F.kl_div(torch.log(y_res_n), exp_n, reduction="batchmean")

    if torch.isnan(l1):  # or torch.isnan(kl):
        print("NaN in KK loss! l1 =", l1.item())
        print('y_res sum:", y_res.sum(dim=-1)')
        print('expected_raman sum:", expected_raman.sum(dim=-1)')
    # print(l1.item(), kl.item())

    return l1  # + 0.1 * kl


# ---------------------------------------------------------------------------
# Loss of the physical-amplitude pipeline (added; composite_loss above is unchanged).
# Differences from composite_loss:
#   1) Ratio-form KK target z = x/A_hat - A_hat (A_hat = NRB amplitude). H_pad[z] = sqrt(2sK)*eps*Im(chi), i.e. the GT label.
#   2) Data and KK terms are divided by resonant_unit^2, smoothness by nrb_unit^2, so lambdas keep min-max magnitudes.
#   3) kk_relative=True (default) normalizes the KK term by the (detached) target power, which keeps the KK gradient
#      small while A_hat is still inaccurate early in training.
# The input x is never normalized per spectrum; the cross-pixel scale s cancels exactly inside z.
# ---------------------------------------------------------------------------
def physical_loss(
    y_raman: torch.Tensor,
    y_res: torch.Tensor,
    y_nrb_amp: torch.Tensor,
    x_cars: torch.Tensor,
    lambdas: dict[str, float],
    *,
    resonant_unit: float,
    nrb_unit: float = 1.0,
    kk_pad_factor: int = 4,
    kk_pad_mode: str = "taper",
    kk_relative: bool = True,
    return_components: bool = False,
):
    """
    Args:
        y_raman:   GT r = sqrt(2sK)*eps*Im(chi), shape [batch, s] (unused when lambdas["mse"]=0).
        y_res:     predicted Raman r_hat (physical units).
        y_nrb_amp: predicted NRB amplitude A_hat (strictly > 0).
        x_cars:    raw CARS intensity (not normalized).
        lambdas:   {"mse", "kk", "nrb"}, default 1 each.
        resonant_unit / nrb_unit: normalization units; must match the model buffers.
        kk_pad_factor / kk_pad_mode: see hilbert_transform_padded.
        kk_relative: relative KK error (default) or absolute / ru^2 (ablation).
    Returns:
        total or (total, {"mse","kk","nrb"}).
    """
    if float(resonant_unit) <= 0 or float(nrb_unit) <= 0:
        raise ValueError(f"units must be > 0, got resonant_unit={resonant_unit}, nrb_unit={nrb_unit}")
    if torch.any(y_nrb_amp <= 0):
        raise ValueError("y_nrb_amp must be strictly positive (it is a divisor); use RamPINNPhysical's softplus+floor head")
    ru2 = float(resonant_unit) ** 2
    nu2 = float(nrb_unit) ** 2

    # Data term: MSE in physical units.
    mse_loss = torch.mean((y_res - y_raman) ** 2) / ru2

    # KK term: z = x/A - A -> padded Hilbert -> should equal r_hat. Gradients flow into both heads.
    z = x_cars / y_nrb_amp - y_nrb_amp
    expected_raman = hilbert_transform_padded(z, pad_factor=kk_pad_factor, pad_mode=kk_pad_mode)
    kk_sq = torch.mean((y_res - expected_raman) ** 2)
    if kk_relative:
        kk_loss_val = kk_sq / (torch.mean(expected_raman.detach() ** 2) + ru2)
    else:
        kk_loss_val = kk_sq / ru2

    # NRB smoothness on the amplitude A_hat.
    nrb_loss = torch.mean((y_nrb_amp[:, 1:] - y_nrb_amp[:, :-1]) ** 2) / nu2
    second_deriv = torch.mean((y_nrb_amp[:, 2:] - 2 * y_nrb_amp[:, 1:-1] + y_nrb_amp[:, :-2]) ** 2) / nu2

    total_loss = (
        lambdas.get("mse", 1.0) * mse_loss
        + lambdas.get("kk", 1.0) * kk_loss_val
        + lambdas.get("nrb", 1.0) * (second_deriv + nrb_loss)
    )
    if return_components:
        components = {"mse": mse_loss.item(), "kk": kk_loss_val.item(), "nrb": nrb_loss.item() + second_deriv.item()}
        return total_loss, components
    return total_loss
