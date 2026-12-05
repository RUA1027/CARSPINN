import importlib
import re
import sys
import time
from pathlib import Path

import torch
from torch.utils.data import DataLoader, Subset

from data_generation import nwl_folder_suffix, physical_folder_prefix
from dataset import SpectraDataset, get_dataset, read_manifest, resolve_synthetic_folder
from machine_config import resolve_device, synthetic_root
from networks import RamPINN
from physical_model import RamPINNPhysical
from pi_losses import composite_loss, physical_loss
from utils import (
    EMPTY_GT_INTEGRAL,
    amplitude_log2_ratio,
    integral_physical,
    linearity_fit,
    mse_metric,
    mse_physical,
    pearson_physical,
    psnr_metric,
)


def ensure_torch_internal_utils(*, import_tensorboard: bool = False):
    """Make sure torch._utils is torch's own module and not shadowed by this repo's utils.py.

    With some Python / torch versions (observed: Python 3.13 + torch 2.11) the repo root on sys.path can break
    torch's lazy import of torch._utils, and creating an optimizer then fails with
    "module 'torch' has no attribute '_utils'". Re-import it with the repo root temporarily removed from sys.path.
    """
    here = Path(__file__).resolve().parent
    removed: list[str] = []
    for p in list(sys.path):
        take = p == ""
        if not take:
            try:
                take = Path(p).resolve() == here
            except (OSError, RuntimeError):
                take = False
        if take:
            sys.path.remove(p)
            removed.append(p)
    summary_writer = None
    try:
        mod = sys.modules.get("torch._utils")
        f = getattr(mod, "__file__", None) if mod is not None else None
        # Keep it only if it really is torch/_utils.py; anything else is re-imported.
        real = False
        if f:
            fp = Path(f)
            real = "torch" in {p.lower() for p in fp.parts} and fp.name.lower().startswith("_utils")
        if mod is not None and not real:
            del sys.modules["torch._utils"]
        tu = importlib.import_module("torch._utils")
        setattr(torch, "_utils", tu)
        importlib.import_module("torch.optim")
        if import_tensorboard:
            from torch.utils.tensorboard import SummaryWriter as summary_writer
        return summary_writer
    finally:
        for p in reversed(removed):
            sys.path.insert(0, p)


ensure_torch_internal_utils()

# =============================================================================
# User configuration (mirrored in train.ipynb)
# =============================================================================
# "physical": raw intensity in, GT = sqrt(2sK)*eps*Im(chi), RamPINNPhysical + physical_loss (ratio-form KK), physical metrics.
# "minmax":   official RamPINN pipeline (per-spectrum min-max, sigmoid heads, composite_loss, min-max metrics).
PIPELINE = "physical"  # "physical" | "minmax"

# Dataset tag (folder name without the `data_synthetic_` prefix and `_nwl/_fwhm` suffixes), as printed by
# generate_lowsnr_splits.py. Default: eps ~ logU(0.002, 0.03), 1-6 peaks, empirical noise bank from cells.tif, 10k training spectra.
# Other examples: "phys_eps0p002-0p03_pk1-6_n0-0p002c" (parametric noise, 4000 train), v1 noise level "n0p001",
# minmax grid "eps0p02_n0p001".
TRAIN_SPLIT = "phys_eps0p002-0p03_pk1-6_nbank-cells_tr10k"
# Only used to expand the v1 short form ("n0p001" -> data_synthetic_phys_eps{range}_n0p001).
PHYSICAL_EPS_RANGE = (0.004, 0.03)

# physical-only switches (weight names get _eq / _fresh):
#   SCALE_EQUIVARIANT: wrap the network as r_hat = sqrt(m) * f(x/m) (absolute amplitude survives BatchNorm).
#   FRESH_NOISE:       draw new noise for every training sample (needs a v2 dataset with CARS_clean).
SCALE_EQUIVARIANT = True
FRESH_NOISE = True

# Number of spectral points (1000 reads unsuffixed folders, other values read *_nwl{N}).
N_WAVELENGTHS = 200

# Linewidth folder suffix ("" = legacy narrow-peak datasets).
LINEWIDTH_SUFFIX = "_fwhm6-30ch"

# Optimization. batch 64 keeps BatchNorm statistics stable; lr scaled for the larger batch.
BATCH_SIZE = 64
LEARNING_RATE = 3e-4
NUM_EPOCHS = 400
TRAIN_RATIO = 0.8
EVAL_EVERY = 20

# "supervised" uses the Raman-GT MSE term; "unsupervised" sets its weight to 0 (KK / NRB terms unchanged).
TRAIN_MODE = "supervised"  # or "unsupervised"
# physical_loss normalizes by the output units, so the same lambdas work for both pipelines.
LAMBDAS = {"mse": 10.0, "kk": 1.0, "nrb": 10.0}

# Hilbert padding of the KK term (see pi_losses.hilbert_transform_padded). 1 = no padding (official RamPINN).
KK_PAD_FACTOR = 4
KK_PAD_MODE = "taper"

REPO = Path(__file__).resolve().parent
SYNTHETIC_ROOT = synthetic_root()  # configured in machine_config.py
SAVE_DIR = REPO / "saved_models"

_EPS_TOKENS = ("0p01", "0p02", "0p05", "0p1")
_NOISE_TOKENS = ("0p000", "0p001", "0p002", "0p005")
SYNTHETIC_GRID = {f"eps{et}_n{nt}": f"data_synthetic_eps{et}_n{nt}" for et in _EPS_TOKENS for nt in _NOISE_TOKENS}
# physical dataset tag formats (v1 / v2; v2 noise token is parametric n{lo}-{hi}[c] or bank nbank-{name}, optional _tr{N})
_PHYS_V1_TAG_RE = re.compile(r"phys_eps[0-9p]+-[0-9p]+_n(0p\d+)")
_PHYS_V2_TAG_RE = re.compile(r"phys_eps[0-9p]+-[0-9p]+_pk\d+-\d+_(?:n[0-9p]+-[0-9p]+c?|nbank-[a-z0-9]+)(?:_tr\d+k?)?")
_VARIANT_TAIL_RE = re.compile(r"(_nwl\d+)?(_fwhm[0-9.]+-[0-9.]+ch)?$")


def build_config(
    pipeline: str = PIPELINE,
    train_split: str = TRAIN_SPLIT,
    n_wl: int = N_WAVELENGTHS,
    linewidth_suffix: str = LINEWIDTH_SUFFIX,
    train_mode: str = TRAIN_MODE,
    kk_pad_factor: int = KK_PAD_FACTOR,
    kk_pad_mode: str = KK_PAD_MODE,
    physical_eps_range: tuple[float, float] = PHYSICAL_EPS_RANGE,
    synthetic_root: Path = SYNTHETIC_ROOT,
    save_dir: Path = SAVE_DIR,
    scale_equivariant: bool = SCALE_EQUIVARIANT,
    fresh_noise: bool = FRESH_NOISE,
) -> dict:
    """Resolve the user configuration into data folder, checkpoint names and model / loss choice (pure function).

    Checkpoint name:
      model_RamPINN_{tag}_{train_mode}{_nwl200}{_fwhm6-30ch}{_kkpad4}{_eq}{_fresh}{_best|_latest}.pth
    """
    if pipeline not in ("physical", "minmax"):
        raise ValueError(f"PIPELINE must be 'physical' or 'minmax', got {pipeline!r}")
    if train_mode not in ("supervised", "unsupervised"):
        raise ValueError(f"TRAIN_MODE must be 'supervised' or 'unsupervised', got {train_mode!r}")
    if int(kk_pad_factor) < 1 or kk_pad_mode not in ("taper", "edge", "zero"):
        raise ValueError(f"KK_PAD_FACTOR must be >= 1 and KK_PAD_MODE one of taper/edge/zero, got {kk_pad_factor!r}, {kk_pad_mode!r}")

    key = str(train_split).strip()
    if key.startswith("data_synthetic_"):
        key = key[len("data_synthetic_"):]
    if pipeline == "physical":
        # Accepts the v1 short form "n0p001", or a full tag / folder name starting with "phys_".
        m_short = re.fullmatch(r"n?(0p\d+)", key)
        if m_short:
            if m_short.group(1) not in _NOISE_TOKENS:
                raise ValueError(f"physical v1 noise levels: {', '.join('n' + t for t in _NOISE_TOKENS)}; got {train_split!r}")
            tag = f"{physical_folder_prefix(physical_eps_range)}_n{m_short.group(1)}"[len("data_synthetic_"):]
        elif key.startswith("phys_"):
            tag = _VARIANT_TAIL_RE.sub("", key)
            m_v1 = _PHYS_V1_TAG_RE.fullmatch(tag)
            if m_v1 and m_v1.group(1) not in _NOISE_TOKENS:
                raise ValueError(f"physical v1 noise levels: {', '.join('n' + t for t in _NOISE_TOKENS)}; got {train_split!r}")
            if not (m_v1 or _PHYS_V2_TAG_RE.fullmatch(tag)):
                raise ValueError(
                    f"cannot parse physical dataset tag {train_split!r}: v2 looks like phys_eps0p002-0p03_pk1-6_n0-0p002c[_tr10k] "
                    "or phys_eps0p002-0p03_pk1-6_nbank-cells[_tr10k], "
                    "v1 like phys_eps0p004-0p03_n0p001"
                )
        else:
            raise ValueError(
                f"physical TRAIN_SPLIT must be a dataset tag (e.g. phys_eps0p002-0p03_pk1-6_n0-0p002c)"
                f" or a v1 noise level (e.g. n0p001); got {train_split!r}"
            )
        base = "data_synthetic_" + tag
        scale_type = "none"
        if fresh_noise and _PHYS_V1_TAG_RE.fullmatch(tag):
            # v1 datasets have no noise-free CARS; refuse instead of silently using the baked noise.
            raise ValueError(f"{tag} is a v1 dataset (noise baked into CARS); FRESH_NOISE=True is impossible. Set FRESH_NOISE=False or use a v2 dataset")
    else:
        if key not in SYNTHETIC_GRID:
            raise ValueError(f"unknown TRAIN_SPLIT={train_split!r}; minmax options: {', '.join(SYNTHETIC_GRID)}")
        base = SYNTHETIC_GRID[key]
        tag = key
        scale_type = "minmax"

    data_folder = resolve_synthetic_folder(Path(synthetic_root) / base, n_wl=int(n_wl), linewidth_suffix=linewidth_suffix)
    # Suffix order: _nwl{N}, linewidth, KK padding, _eq / _fresh.
    variant = nwl_folder_suffix(int(n_wl)) + str(linewidth_suffix)
    kkpad = "" if int(kk_pad_factor) == 1 else f"_kkpad{int(kk_pad_factor)}" + ("" if kk_pad_mode == "taper" else kk_pad_mode)
    # The two physical-only switches are always off for the minmax pipeline.
    se = bool(scale_equivariant) and pipeline == "physical"
    fn = bool(fresh_noise) and pipeline == "physical"
    v2 = ("_eq" if se else "") + ("_fresh" if fn else "")
    stem = f"model_RamPINN_{tag}_{train_mode}{variant}{kkpad}{v2}"
    save_dir = Path(save_dir)
    return {
        "pipeline": pipeline,
        "tag": tag,
        "train_split": train_split,
        "train_mode": train_mode,
        "n_wl": int(n_wl),
        "scale_type": scale_type,
        "data_folder": data_folder,
        "kk_pad_factor": int(kk_pad_factor),
        "kk_pad_mode": kk_pad_mode,
        "scale_equivariant": se,
        "fresh_noise": fn,
        "variant_suffix": variant + kkpad + v2,
        # ckpt_infer / ckpt_best: plain state_dict; ckpt_latest: full training state for resuming.
        "ckpt_infer": save_dir / f"{stem}.pth",
        "ckpt_best": save_dir / f"{stem}_best.pth",
        "ckpt_latest": save_dir / f"{stem}_latest.pth",
    }


def build_model(cfg: dict, wave_length: int) -> torch.nn.Module:
    """physical -> RamPINNPhysical (optionally scale-equivariant); minmax -> official RamPINN."""
    if cfg["pipeline"] == "physical":
        return RamPINNPhysical(wave_length, scale_equivariant=bool(cfg.get("scale_equivariant", False)))
    return RamPINN(wave_length)


def load_splits(cfg: dict, train_ratio: float = TRAIN_RATIO, generator: torch.Generator | None = None) -> dict:
    """Dataset -> train / test subsets + arrays needed for evaluation (shared by train.py and train.ipynb).

    Split: manifest "head_tail" (v2) -> train = first n_train, test = the rest; otherwise a seeded random permutation.
    Noise: with cfg["fresh_noise"] the training subset draws new noise per sample; the test subset always uses the
    fixed noisy realisation CARS_synthetic.npy, so the best-checkpoint selection is consistent.
    """
    folder = cfg["data_folder"]
    eval_ds = get_dataset(str(folder), scale_type=cfg["scale_type"], degree=None, n_wl=cfg["n_wl"])
    fresh = bool(cfg.get("fresh_noise", False))
    train_src = (
        get_dataset(str(folder), scale_type=cfg["scale_type"], degree=None, n_wl=cfg["n_wl"], fresh_noise=True)
        if fresh else eval_ds
    )
    manifest = read_manifest(folder)
    n_total = len(eval_ds)
    policy = (manifest or {}).get("split_policy", "random")
    if policy == "head_tail":
        n_train = int(manifest["n_train"])
        if abs(n_train / n_total - float(train_ratio)) > 1e-6:
            print(f"[load_splits] note: head_tail split from manifest ({n_train}/{n_total - n_train}); TRAIN_RATIO={train_ratio} ignored")
        train_idx, test_idx = list(range(n_train)), list(range(n_train, n_total))
    else:
        n_train = int(round(float(train_ratio) * n_total))
        gen = torch.Generator().manual_seed(42) if generator is None else generator
        perm = torch.randperm(n_total, generator=gen).tolist()
        train_idx, test_idx = perm[:n_train], perm[n_train:]
    train_ds, test_ds = Subset(train_src, train_idx), Subset(eval_ds, test_idx)
    tidx = torch.as_tensor(test_idx)
    pick = lambda arr: None if arr is None else arr[tidx]
    return {
        "dataset": eval_ds,
        "train_dataset": train_ds,
        "test_dataset": test_ds,
        # in test_loader order (shuffle=False)
        "test_eps": pick(getattr(eval_ds, "epsilon", None)),
        "test_nrb": pick(getattr(eval_ds, "nrb_amp", None)),
        "test_npeaks": pick(getattr(eval_ds, "n_peaks", None)),
        "wave_length": int(eval_ds.cars.shape[-1]),
        "manifest": manifest,
        "split_policy": policy,
        "n_train": len(train_idx),
        "n_test": len(test_idx),
        "fresh_noise": fresh,
        "noise_model": (manifest or {}).get("noise_model"),
    }


def compute_loss(cfg: dict, model, y_raman, y_res, y_nrb, x_cars, loss_weights):
    """Loss of either pipeline; returns (total, components)."""
    if cfg["pipeline"] == "physical":
        return physical_loss(
            y_raman, y_res, y_nrb, x_cars, loss_weights,
            resonant_unit=float(model.resonant_unit), nrb_unit=float(model.nrb_unit),
            kk_pad_factor=cfg["kk_pad_factor"], kk_pad_mode=cfg["kk_pad_mode"], return_components=True,
        )
    return composite_loss(
        y_raman, y_res, y_nrb, x_cars, loss_weights, return_components=True,
        kk_pad_factor=cfg["kk_pad_factor"], kk_pad_mode=cfg["kk_pad_mode"],
    )


@torch.no_grad()
def evaluate_test_mse_psnr(model, loader, device):
    """Paper metrics of the minmax pipeline (per-spectrum min-max, 5% edges cropped)."""
    model.eval()
    mse_sum = 0.0
    psnr_sum = 0.0
    n = 0
    for x_cars, y_raman in loader:
        x_cars = x_cars.to(device)
        y_raman = y_raman.to(device)
        y_res, _y_nrb = model(x_cars)
        mse = mse_metric(y_res, y_raman)
        psnr = psnr_metric(y_res, y_raman)
        bs = x_cars.size(0)
        mse_sum += float(mse.item()) * bs
        psnr_sum += float(psnr.item()) * bs
        n += bs
    model.train()
    return mse_sum / n, psnr_sum / n


@torch.no_grad()
def evaluate_physical(model, loader, device, epsilon: torch.Tensor | None = None, nrb_amp: torch.Tensor | None = None) -> dict:
    """Physical-pipeline metrics (no normalization):
      mse (best-checkpoint criterion), pearson (shape), amp_log2 (mean |log2 int r_hat / int r|),
      amp_fit / eps_fit (linearity of int r_hat vs int r / vs eps), nrb_rel (NRB head error),
      fp_empty (false-positive level on peak-free spectra, if any).
    The loader must not shuffle; epsilon / nrb_amp are given in the same order."""
    model.eval()
    preds, trues, nrbs = [], [], []
    for x_cars, y_raman in loader:
        y_res, y_nrb = model(x_cars.to(device))
        preds.append(y_res.cpu()); trues.append(y_raman); nrbs.append(y_nrb.cpu())
    model.train()
    pred = torch.cat(preds); true = torch.cat(trues); nrb = torch.cat(nrbs)
    out = {
        "mse": float(mse_physical(pred, true)),
        "pearson": float(pearson_physical(pred, true)),
        "amp_log2": float(amplitude_log2_ratio(pred, true)),
        "amp_fit": linearity_fit(integral_physical(true), integral_physical(pred)),
    }
    if epsilon is not None:
        out["eps_fit"] = linearity_fit(epsilon, integral_physical(pred))
        out["eps_fit_gt"] = linearity_fit(epsilon, integral_physical(true))
    if nrb_amp is not None:
        out["nrb_rel"] = float(torch.mean(torch.abs(nrb - nrb_amp) / nrb_amp.clamp_min(1e-6)))
    it, ip = integral_physical(true), integral_physical(pred)
    empty = it <= EMPTY_GT_INTEGRAL
    if bool(empty.any()) and bool((~empty).any()):
        out["fp_empty"] = float(ip[empty].mean() / it[~empty].mean())
        out["n_empty"] = int(empty.sum())
    return out


def _fmt_eval(m: dict) -> str:
    s = f"mse={m['mse']:.3e} pearson={m['pearson']:.3f} amp_log2={m['amp_log2']:.3f} amp_fit(slope={m['amp_fit']['slope']:.3f},r2={m['amp_fit']['r2']:.3f})"
    if "eps_fit" in m:
        s += f" eps_r2={m['eps_fit']['r2']:.3f}(gt {m['eps_fit_gt']['r2']:.3f})"
    if "nrb_rel" in m:
        s += f" nrb_rel={m['nrb_rel']:.3f}"
    if "fp_empty" in m:
        s += f" fp_empty={m['fp_empty']:.3f}(n={m['n_empty']})"
    return s


def save_weights(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(payload, path)
    print(f"  saved {path}")


def main(
    cfg: dict | None = None,
    *,
    num_epochs: int = NUM_EPOCHS,
    eval_every: int = EVAL_EVERY,
    max_train_batches: int | None = None,
    lambdas: dict | None = None,
    batch_size: int = BATCH_SIZE,
    learning_rate: float = LEARNING_RATE,
    train_ratio: float = TRAIN_RATIO,
    device: str | torch.device | None = None,
) -> dict:
    """Training loop. cfg=None uses the module configuration; max_train_batches truncates epochs (smoke tests).
    device=None uses machine_config.DEVICE (automatic if empty)."""
    cfg = build_config() if cfg is None else cfg
    lambdas = dict(LAMBDAS if lambdas is None else lambdas)
    torch.manual_seed(42)
    generator = torch.Generator().manual_seed(42)
    device = resolve_device(device)
    if device.type == "cuda":
        torch.cuda.empty_cache()

    data_folder = cfg["data_folder"]
    splits = load_splits(cfg, train_ratio, generator)
    dataset: SpectraDataset = splits["dataset"]
    dataset_manifest = splits["manifest"]
    wave_length = splits["wave_length"]
    train_dataset, test_dataset = splits["train_dataset"], splits["test_dataset"]
    print(
        f"PIPELINE={cfg['pipeline']}  data={data_folder}  N={len(dataset)}  split={splits['n_train']}/{splits['n_test']} "
        f"({splits['split_policy']})  L={wave_length}  scale_type={cfg['scale_type']}  device={device}"
    )
    print(
        f"SCALE_EQUIVARIANT={cfg.get('scale_equivariant', False)}  FRESH_NOISE={splits['fresh_noise']}"
        + (f"  noise_model={splits['noise_model']}" if splits["fresh_noise"] else "")
    )

    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, generator=generator)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)
    test_eps, test_nrb = splits["test_eps"], splits["test_nrb"]

    model = build_model(cfg, wave_length).to(device)
    ensure_torch_internal_utils()
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)

    loss_weights = dict(lambdas)
    if cfg["train_mode"] == "unsupervised":
        loss_weights["mse"] = 0.0
    print(f"TRAIN_MODE={cfg['train_mode']}  loss_weights={loss_weights}  (LAMBDAS unchanged: {lambdas})")
    print(f"model={type(model).__name__}  KK_PAD_FACTOR={cfg['kk_pad_factor']}  KK_PAD_MODE={cfg['kk_pad_mode']}  ckpt={cfg['ckpt_best'].name}")

    best_score = float("inf")
    epoch = -1
    status = "running"
    last_eval: dict = {}

    def dump_checkpoint(tag: str, *, is_best: bool = False) -> None:
        """Write latest (full training state, resumable) and infer / best (state_dict only)."""
        train_state = {
            "epoch": epoch + 1,
            "tag": tag,
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "best_score": best_score,
            "data_folder": str(data_folder),
            "train_ratio": train_ratio,
            "lambdas": lambdas,
            "train_mode": cfg["train_mode"],
            "pipeline": cfg["pipeline"],
            "scale_type": cfg["scale_type"],
            "model_class": type(model).__name__,
            "n_wavelengths": wave_length,
            "kk_pad_factor": cfg["kk_pad_factor"],
            "kk_pad_mode": cfg["kk_pad_mode"],
            "scale_equivariant": bool(cfg.get("scale_equivariant", False)),
            "fresh_noise": bool(splits["fresh_noise"]),
            "noise_model": splits["noise_model"],
            "split_policy": splits["split_policy"],
            "dataset_manifest": dataset_manifest,
            "last_eval": last_eval,
            # Stored so a resume can refuse mismatching hyper-parameters.
            "batch_size": int(batch_size),
            "learning_rate": float(learning_rate),
        }
        infer_state = model.state_dict()
        save_weights(cfg["ckpt_latest"], train_state)
        save_weights(cfg["ckpt_infer"], infer_state)
        if is_best:
            save_weights(cfg["ckpt_best"], infer_state)

    model.train()
    time_start = time.time()
    try:
        for epoch in range(num_epochs):
            epoch_loss = 0.0
            epoch_components = {"mse": 0.0, "kk": 0.0, "nrb": 0.0}
            n_batches = 0
            for b_idx, (x_cars, y_raman) in enumerate(train_loader):
                if max_train_batches is not None and b_idx >= max_train_batches:
                    break
                x_cars = x_cars.to(device)
                y_raman = y_raman.to(device)

                optimizer.zero_grad()
                y_res, y_nrb = model(x_cars)
                loss, components = compute_loss(cfg, model, y_raman, y_res, y_nrb, x_cars, loss_weights)
                if not torch.isfinite(loss):
                    raise RuntimeError(f"non-finite loss at epoch {epoch + 1} batch {b_idx}: {components}")
                loss.backward()
                optimizer.step()
                epoch_loss += loss.item()
                n_batches += 1
                for k, v in components.items():
                    epoch_components[k] += v

            do_eval = (epoch + 1) % eval_every == 0 or (epoch + 1) == num_epochs
            if do_eval:
                elapsed = time.time() - time_start
                n_b = max(n_batches, 1)
                comp_str = ", ".join(f"{k}: {v / n_b:.6f}" for k, v in epoch_components.items())
                if cfg["pipeline"] == "physical":
                    last_eval = evaluate_physical(model, test_loader, device, epsilon=test_eps, nrb_amp=test_nrb)
                    score = last_eval["mse"]
                    eval_str = _fmt_eval(last_eval)
                else:
                    test_mse, test_psnr = evaluate_test_mse_psnr(model, test_loader, device)
                    last_eval = {"mse": test_mse, "psnr": test_psnr}
                    score = test_mse
                    eval_str = f"test_MSE={test_mse:.6f}  test_PSNR={test_psnr:.2f} dB"
                is_best = score < best_score
                if is_best:
                    best_score = score
                print(
                    f"Epoch {epoch + 1}/{num_epochs}  train_loss={epoch_loss / n_b:.6f} ({comp_str})  "
                    f"{eval_str}{'  [best]' if is_best else ''}  ({elapsed:.1f}s / {eval_every} ep)"
                )
                dump_checkpoint("eval", is_best=is_best)
                time_start = time.time()

        status = "finished"
    except KeyboardInterrupt:
        status = "interrupted"
        print(f"\nKeyboardInterrupt at epoch {epoch + 1}/{num_epochs}, saving weights...")
    finally:
        dump_checkpoint(status, is_best=False)
        print(f"training {status}. inference weights -> {cfg['ckpt_infer']}")
        print(f"latest (resume) -> {cfg['ckpt_latest']}  best -> {cfg['ckpt_best']}")
    return last_eval


def parse_args(argv=None):
    import argparse

    ap = argparse.ArgumentParser(description="Train 1D RamPINN (defaults = the configuration block at the top of train.py).")
    ap.add_argument("--train-split", default=TRAIN_SPLIT, help="dataset tag, e.g. phys_eps0p002-0p03_pk1-6_nbank-cells_tr10k")
    ap.add_argument("--train-mode", default=TRAIN_MODE, choices=("supervised", "unsupervised"))
    ap.add_argument("--pipeline", default=PIPELINE, choices=("physical", "minmax"))
    ap.add_argument("--epochs", type=int, default=NUM_EPOCHS)
    ap.add_argument("--eval-every", type=int, default=EVAL_EVERY)
    ap.add_argument("--batch", type=int, default=BATCH_SIZE)
    ap.add_argument("--lr", type=float, default=LEARNING_RATE)
    ap.add_argument("--device", default=None, help="e.g. cuda, cuda:0, cpu (default: machine_config.DEVICE / automatic)")
    ap.add_argument("--smoke", action="store_true", help="1 epoch x 8 batches, checkpoints written to saved_models/_smoke/")
    return ap.parse_args(argv)


if __name__ == "__main__":
    a = parse_args()
    if a.smoke:
        cfg = build_config(a.pipeline, a.train_split, train_mode=a.train_mode, save_dir=SAVE_DIR / "_smoke")
        main(cfg, num_epochs=1, eval_every=1, max_train_batches=8, batch_size=a.batch, learning_rate=a.lr, device=a.device)
    else:
        cfg = build_config(a.pipeline, a.train_split, train_mode=a.train_mode)
        main(cfg, num_epochs=a.epochs, eval_every=a.eval_every, batch_size=a.batch, learning_rate=a.lr, device=a.device)
