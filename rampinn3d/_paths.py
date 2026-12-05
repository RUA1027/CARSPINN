# -*- coding: utf-8 -*-
"""Path setup and torch compatibility; every rampinn3d module starts with `import _paths`.

1. Adds the repository root (1D modules) and this folder to sys.path.
2. Re-uses train.ensure_torch_internal_utils (importing train pins torch._utils, see train.py).
"""
from __future__ import annotations

import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent  # rampinn3d/
REPO = HERE.parent  # repository root (1D code)


def ensure_paths() -> tuple[Path, Path]:
    for p in (str(REPO), str(HERE)):
        if p not in sys.path:
            sys.path.insert(0, p)
    return REPO, HERE


ensure_paths()

try:
    from train import ensure_torch_internal_utils  # noqa: E402  (importing train pins torch._utils)
except Exception:  # pragma: no cover  numpy-only use (e.g. patch generation) still works without the 1D files
    def ensure_torch_internal_utils(*, import_tensorboard: bool = False):
        return None


# ---------------------------------------------------------------------------
# Version check of the 1D modules used by rampinn3d
# ---------------------------------------------------------------------------
# Fails early (instead of deep inside inference / scoring) if the 1D files at the repo root are older than
# the API rampinn3d relies on.
_API_CHECKS = (
    ("score_real_cube", "score_predictions", "exclude_mask",
     "score_predictions() lacks the exclude_mask argument (needed to exclude noise-window pixels from 3D scoring)"),
)


def check_1d_api(strict: bool = True) -> list[str]:
    """Check that the 1D modules at the repo root provide the API rampinn3d needs. Returns a list of problems."""
    import importlib
    import inspect

    stale: list[str] = []
    for mod_name, func_name, param, why in _API_CHECKS:
        try:
            mod = importlib.import_module(mod_name)
            fn = getattr(mod, func_name)
            if param not in inspect.signature(fn).parameters:
                stale.append(f"{mod_name}.py -- {why}")
        except Exception as exc:  # an import failure counts as a problem too
            stale.append(f"{mod_name}.py -- import failed: {type(exc).__name__}: {exc}")
    for mod_name, attrs in (("data_generation", ("NOISE_BANK_KIND", "NOISE_BANK_SCALE_RANGE", "train_size_token")),
                            ("real_noise_bank", ("load_noise_bank",)),
                            ("pi_losses", ("physical_loss", "hilbert_transform_padded")),
                            ("physical_model", ("model_from_state_dict",))):
        try:
            mod = importlib.import_module(mod_name)
            missing = [a for a in attrs if not hasattr(mod, a)]
            if missing:
                stale.append(f"{mod_name}.py -- missing {', '.join(missing)}")
        except Exception as exc:
            stale.append(f"{mod_name}.py -- import failed: {type(exc).__name__}: {exc}")
    if stale and strict:
        raise RuntimeError(
            "The 1D modules at the repository root are older than rampinn3d expects:\n  "
            + "\n  ".join(stale)
            + f"\n\nFix: use the 1D files from the same release as rampinn3d (repository root {REPO.name}/), "
              "then restart the Python process / notebook kernel so the old modules are not reused from sys.modules."
        )
    return stale
