# -*- coding: utf-8 -*-
"""v2 model / data / training: scale equivariance, model rebuild from weights, fresh noise, head_tail split, peak-free metrics, smoke training."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest
import torch
from torch.utils.data import random_split

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

import data_generation as dg  # noqa: E402
import generate_lowsnr_splits as gl  # noqa: E402
import train as T  # noqa: E402
from dataset import get_dataset  # noqa: E402
from networks import RamPINN  # noqa: E402
from physical_model import RamPINNPhysical, model_from_state_dict  # noqa: E402
from utils import amplitude_log2_ratio, pearson_physical  # noqa: E402

S = 200
V1 = REPO / "all synthetic data" / "data_synthetic_phys_eps0p004-0p03_n0p001_nwl200_fwhm6-30ch"


@pytest.fixture(scope="module")
def v2_folder(tmp_path_factory):
    """Small v2 dataset (80 train + 20 test) with the default recipe; module globals restored afterwards."""
    saved = (dg.WAVE_POINTS, dg.LINEWIDTH_MODE, dg.LINEWIDTH_FWHM_CH, dg.N_PEAKS_RANGE, dg.AMPLITUDE_MODE,
             dg.EPSILON_RANGE, dg.SCALE_RANGE, dg.INTENSITY_SCALE, dg.NOISE_STD_RANGE, dg.NOISE_COLORED, dict(dg.NOISE_COLOR))
    root = tmp_path_factory.mktemp("v2data")
    dg.set_linewidth("channels", (6.0, 30.0), n_peaks=(1, 6))
    dg.set_amplitude("physical", (0.002, 0.03), (0.85, 1.25), 2.0)
    dg.set_noise_model(std_range=(0.0, 0.002), colored=True)
    folder = gl.main(wave_points=S, root=root, n_train=80, n_test=20)[0]
    dg.set_wave_points(saved[0])
    dg.set_linewidth(saved[1], saved[2], n_peaks=saved[3])
    dg.set_amplitude(saved[4], saved[5], saved[6], saved[7])
    dg.set_noise_model(std_range=saved[8], colored=saved[9], color=saved[10])
    return folder


# ---------------- scale equivariance ----------------
@pytest.mark.parametrize("mode", ["train", "eval"])
def test_scale_equivariant_model_is_exactly_sqrt_homogeneous(mode):
    torch.manual_seed(0)
    m = RamPINNPhysical(S, scale_equivariant=True)
    getattr(m, mode)()
    x = torch.rand(4, S) * 0.8 + 0.3
    with torch.no_grad():
        r1, a1 = m(x)
        for k in (0.3, 2.0, 7.5):
            rk, ak = m(x * k)
            assert torch.allclose(rk, r1 * k ** 0.5, rtol=1e-4, atol=1e-9)
            assert torch.allclose(ak, a1 * k ** 0.5, rtol=1e-4, atol=1e-9)


def test_plain_physical_model_is_batch_scale_invariant_in_train_mode():
    """Documents the v1 defect (reason for the wrapper): in train mode, scaling the whole batch by 2 leaves the output unchanged."""
    torch.manual_seed(0)
    m = RamPINNPhysical(S).train()
    x = torch.rand(4, S) + 0.3
    with torch.no_grad():
        assert torch.allclose(m(x)[0], m(2 * x)[0], rtol=1e-3)


def test_model_from_state_dict_distinguishes_three_kinds():
    plain, eq, off = RamPINNPhysical(S), RamPINNPhysical(S, scale_equivariant=True), RamPINN(S)
    for src, pipe, flag in ((plain, "physical", False), (eq, "physical", True), (off, "minmax", False)):
        m, info = model_from_state_dict(src.state_dict(), S)
        assert info["pipeline"] == pipe and info["scale_equivariant"] == flag
        m.load_state_dict(src.state_dict(), strict=True)
    # equivariant and non-equivariant weights cannot be strict-loaded into each other
    with pytest.raises(RuntimeError):
        RamPINNPhysical(S).load_state_dict(eq.state_dict(), strict=True)
    with pytest.raises(RuntimeError):
        RamPINNPhysical(S, scale_equivariant=True).load_state_dict(plain.state_dict(), strict=True)


# ---------------- metrics: peak-free spectra ----------------
def test_metrics_ignore_empty_gt_spectra():
    torch.manual_seed(1)
    t = torch.rand(5, S)
    t[2] = 0.0
    p = t.clone()
    p[2] = 0.01  # false positives on peak-free spectra do not affect shape / amplitude metrics
    assert amplitude_log2_ratio(p, t).item() == pytest.approx(0.0, abs=1e-6)
    assert pearson_physical(p, t).item() == pytest.approx(1.0, abs=1e-5)
    assert np.isnan(amplitude_log2_ratio(p[2:3], t[2:3]).item()) and np.isnan(pearson_physical(p[2:3], t[2:3]).item())


def test_evaluate_physical_reports_fp_empty_only_when_dataset_has_empty_gt_spectra():
    """fp_empty / n_empty appear only when the test set contains peak-free spectra; checked here with a hand-made loader."""
    torch.manual_seed(0)
    model = RamPINNPhysical(S)
    x = torch.rand(6, S) * 0.5 + 0.5
    y = torch.rand(6, S) * 0.02
    y[1] = 0.0
    y[4] = 0.0  # two peak-free spectra (GT = 0), four with peaks
    loader = torch.utils.data.DataLoader(torch.utils.data.TensorDataset(x, y), batch_size=3, shuffle=False)
    ev = T.evaluate_physical(model, loader, torch.device("cpu"))
    assert "fp_empty" in ev and ev["n_empty"] == 2
    no_empty = torch.utils.data.DataLoader(torch.utils.data.TensorDataset(x, y.clamp_min(1e-3)), batch_size=3)
    assert "fp_empty" not in T.evaluate_physical(model, no_empty, torch.device("cpu"))


# ---------------- data: fresh noise ----------------
def test_fresh_noise_dataset_draws_new_noise_each_time(v2_folder):
    tr = get_dataset(str(v2_folder), scale_type="none", n_wl=S, fresh_noise=True)
    ev = get_dataset(str(v2_folder), scale_type="none", n_wl=S)
    i = int(np.flatnonzero(tr.n_peaks.numpy() > 0)[0])
    (x1, y1), (x2, y2) = tr[i], tr[i]
    assert not torch.equal(x1, x2) and torch.equal(y1, y2)
    assert torch.equal(ev[i][0], ev[i][0]) and torch.equal(ev[i][0], ev.cars[i])
    torch.manual_seed(3)
    a = tr[i][0]
    torch.manual_seed(3)
    assert torch.equal(a, tr[i][0])
    seeded = get_dataset(str(v2_folder), scale_type="none", n_wl=S, fresh_noise=True, noise_seed=11)
    assert torch.equal(seeded[i][0], seeded[i][0])
    with pytest.raises(ValueError):
        get_dataset(str(v2_folder), scale_type="minmax", n_wl=S, fresh_noise=True)


@pytest.mark.skipif(not (V1 / "CARS_synthetic.npy").is_file(), reason="v1 physical dataset not present")
def test_fresh_noise_refuses_v1_dataset():
    with pytest.raises(ValueError):
        get_dataset(str(V1), scale_type="none", n_wl=S, fresh_noise=True)


# ---------------- split ----------------
def test_load_splits_head_tail_for_v2(v2_folder):
    cfg = T.build_config("physical", v2_folder.name, save_dir=v2_folder.parent, synthetic_root=v2_folder.parent)
    sp = T.load_splits(cfg, train_ratio=0.8, generator=torch.Generator().manual_seed(0))
    assert sp["split_policy"] == "head_tail" and sp["fresh_noise"]
    assert list(sp["train_dataset"].indices) == list(range(80)) and list(sp["test_dataset"].indices) == list(range(80, 100))
    assert sp["train_dataset"].dataset.fresh_noise and not sp["test_dataset"].dataset.fresh_noise
    assert torch.equal(sp["test_eps"], sp["dataset"].epsilon[80:])


@pytest.mark.skipif(not (V1 / "CARS_synthetic.npy").is_file(), reason="v1 physical dataset not present")
def test_load_splits_random_policy_matches_random_split_bitwise():
    cfg = T.build_config("physical", "n0p001", scale_equivariant=False, fresh_noise=False)
    sp = T.load_splits(cfg, train_ratio=0.8, generator=torch.Generator().manual_seed(32))
    ds = get_dataset(str(cfg["data_folder"]), scale_type="none", n_wl=S)
    ref_tr, ref_te = random_split(ds, [4000, 1000], generator=torch.Generator().manual_seed(32))
    assert list(sp["train_dataset"].indices) == list(ref_tr.indices)
    assert list(sp["test_dataset"].indices) == list(ref_te.indices)


# ---------------- config naming ----------------
def test_build_config_v2_names(tmp_path):
    c = T.build_config("physical", "phys_eps0p002-0p03_pk1-6_n0-0p002c", save_dir=tmp_path)
    assert c["data_folder"].name == "data_synthetic_phys_eps0p002-0p03_pk1-6_n0-0p002c_nwl200_fwhm6-30ch"
    assert c["ckpt_best"].name == "model_RamPINN_phys_eps0p002-0p03_pk1-6_n0-0p002c_supervised_nwl200_fwhm6-30ch_kkpad4_eq_fresh_best.pth"
    assert c["scale_equivariant"] and c["fresh_noise"]
    c2 = T.build_config("physical", "data_synthetic_phys_eps0p002-0p03_pk1-6_n0-0p002c_nwl200_fwhm6-30ch", save_dir=tmp_path,
                        scale_equivariant=False)
    assert c2["ckpt_best"].name.endswith("_kkpad4_fresh_best.pth")
    m = T.build_config("minmax", "eps0p02_n0p001", save_dir=tmp_path)  # v2 switches do not apply to minmax
    assert m["ckpt_best"].name == "model_RamPINN_eps0p02_n0p001_supervised_nwl200_fwhm6-30ch_kkpad4_best.pth"
    assert not m["scale_equivariant"] and not m["fresh_noise"]
    with pytest.raises(ValueError):
        T.build_config("physical", "phys_not_a_tag", save_dir=tmp_path)


# ---------------- training defaults: train.py and the training notebook agree ----------------
def test_training_defaults_match_notebook():
    """train.py and the training notebook must use the same defaults (batch 64, lr 3e-4, 400 epochs, nbank-cells_tr10k)."""
    import ast
    import json

    assert T.BATCH_SIZE == 64 and T.LEARNING_RATE == pytest.approx(3e-4) and T.NUM_EPOCHS == 400
    assert T.TRAIN_SPLIT == "phys_eps0p002-0p03_pk1-6_nbank-cells_tr10k"
    cells = json.loads((REPO / "train.ipynb").read_text(encoding="utf-8"))["cells"]
    names = ("BATCH_SIZE", "LEARNING_RATE", "NUM_EPOCHS", "TRAIN_SPLIT")
    found = {}
    for c in cells:
        if c["cell_type"] != "code":
            continue
        for line in "".join(c["source"]).splitlines():
            for name in names:
                if line.startswith(f"{name} = "):
                    found.setdefault(name, []).append(ast.literal_eval(line.split("=", 1)[1].split("  #")[0].strip()))
    assert found == {n: [getattr(T, n)] for n in names}


# ---------------- nested training set: tag parsing and split ----------------
def test_build_config_nested_tag_names(tmp_path):
    c = T.build_config("physical", "phys_eps0p002-0p03_pk1-6_n0-0p002c_tr10k", save_dir=tmp_path)
    assert c["tag"] == "phys_eps0p002-0p03_pk1-6_n0-0p002c_tr10k"
    assert c["data_folder"].name == "data_synthetic_phys_eps0p002-0p03_pk1-6_n0-0p002c_tr10k_nwl200_fwhm6-30ch"
    assert c["ckpt_best"].name == "model_RamPINN_phys_eps0p002-0p03_pk1-6_n0-0p002c_tr10k_supervised_nwl200_fwhm6-30ch_kkpad4_eq_fresh_best.pth"
    full = T.build_config("physical", "data_synthetic_phys_eps0p002-0p03_pk1-6_n0-0p002c_tr10k_nwl200_fwhm6-30ch", save_dir=tmp_path)
    assert full["ckpt_best"] == c["ckpt_best"]
    # the 4000-spectrum base tag keeps its weight name (no clash with _tr10k)
    base = T.build_config("physical", "phys_eps0p002-0p03_pk1-6_n0-0p002c", save_dir=tmp_path)
    assert base["ckpt_best"].name == "model_RamPINN_phys_eps0p002-0p03_pk1-6_n0-0p002c_supervised_nwl200_fwhm6-30ch_kkpad4_eq_fresh_best.pth"
    for bad in ("phys_eps0p002-0p03_pk1-6_n0-0p002c_trX", "phys_eps0p002-0p03_pk1-6_n0-0p002c_tr"):
        with pytest.raises(ValueError):
            T.build_config("physical", bad, save_dir=tmp_path)


def test_load_splits_nested_dataset_shares_test_set_with_base(v2_folder, tmp_path):
    saved = (dg.WAVE_POINTS, dg.LINEWIDTH_MODE, dg.LINEWIDTH_FWHM_CH, dg.N_PEAKS_RANGE, dg.AMPLITUDE_MODE,
             dg.EPSILON_RANGE, dg.SCALE_RANGE, dg.INTENSITY_SCALE, dg.NOISE_STD_RANGE, dg.NOISE_COLORED, dict(dg.NOISE_COLOR))
    try:
        dg.set_linewidth("channels", (6.0, 30.0), n_peaks=(1, 6))
        dg.set_amplitude("physical", (0.002, 0.03), (0.85, 1.25), 2.0)
        dg.set_noise_model(std_range=(0.0, 0.002), colored=True)
        nested = gl.main(wave_points=S, root=v2_folder.parent, n_train=80, n_test=20, train_total=200)[0]
    finally:
        dg.set_wave_points(saved[0])
        dg.set_linewidth(saved[1], saved[2], n_peaks=saved[3])
        dg.set_amplitude(saved[4], saved[5], saved[6], saved[7])
        dg.set_noise_model(std_range=saved[8], colored=saved[9], color=saved[10])
    cb = T.build_config("physical", v2_folder.name, save_dir=tmp_path, synthetic_root=v2_folder.parent)
    cn = T.build_config("physical", nested.name, save_dir=tmp_path, synthetic_root=v2_folder.parent)
    sb, sn = T.load_splits(cb), T.load_splits(cn)
    assert (sb["n_train"], sb["n_test"], sn["n_train"], sn["n_test"]) == (80, 20, 200, 20)
    assert sn["split_policy"] == "head_tail" and sn["fresh_noise"]
    xb = torch.stack([sb["test_dataset"][i][0] for i in range(20)])
    xn = torch.stack([sn["test_dataset"][i][0] for i in range(20)])
    assert torch.equal(xb, xn)  # same test spectra, same fixed noise realisation
    for k in ("test_eps", "test_nrb", "test_npeaks"):
        assert np.array_equal(np.asarray(sb[k]), np.asarray(sn[k])), k


# ---------------- smoke training ----------------
def test_smoke_train_v2_equivariant_fresh(v2_folder, tmp_path):
    cfg = T.build_config("physical", v2_folder.name, save_dir=tmp_path, synthetic_root=v2_folder.parent)
    ev = T.main(cfg, num_epochs=1, eval_every=1, max_train_batches=6, batch_size=4)
    # default recipe has no peak-free spectra, so fp_empty / n_empty must be absent
    assert np.isfinite(ev["mse"]) and "fp_empty" not in ev
    latest = torch.load(cfg["ckpt_latest"], map_location="cpu", weights_only=False)
    assert latest["scale_equivariant"] is True and latest["fresh_noise"] is True and latest["split_policy"] == "head_tail"
    assert latest["noise_model"]["colored"] is True
    # batch / lr are stored in latest (used by the resume check): the values actually used
    assert latest["batch_size"] == 4 and latest["learning_rate"] == pytest.approx(T.LEARNING_RATE)
    state = torch.load(cfg["ckpt_best"], map_location="cpu", weights_only=False)
    model, info = model_from_state_dict(state, S)
    assert info == {"pipeline": "physical", "scale_equivariant": True, "units": info["units"]}
    model.load_state_dict(state, strict=True)


# ---------------- minmax pipeline regression (generates a tiny legacy dataset if none is present) ----------------
def test_smoke_train_minmax_pipeline_on_generated_legacy_data(tmp_path):
    saved = (dg.WAVE_POINTS, dg.LINEWIDTH_MODE, dg.LINEWIDTH_FWHM_CH, dg.N_PEAKS_RANGE, dg.AMPLITUDE_MODE,
             dg.EPSILON_RANGE, dg.SCALE_RANGE, dg.INTENSITY_SCALE)
    try:
        dg.set_linewidth("channels", (6.0, 30.0), n_peaks=(1, 6))
        gl.main(wave_points=S, root=tmp_path / "syn", amplitude_mode="legacy", n_train=16, n_test=8)
    finally:
        dg.set_wave_points(saved[0])
        dg.set_linewidth(saved[1], saved[2], n_peaks=saved[3])
        dg.set_amplitude(saved[4], saved[5], saved[6], saved[7])
    cfg = T.build_config("minmax", "eps0p02_n0p001", synthetic_root=tmp_path / "syn", save_dir=tmp_path / "sm")
    assert not cfg["scale_equivariant"] and not cfg["fresh_noise"]
    ev = T.main(cfg, num_epochs=1, eval_every=1, max_train_batches=4, batch_size=4)
    assert "psnr" in ev and np.isfinite(ev["mse"])
    latest = torch.load(cfg["ckpt_latest"], map_location="cpu", weights_only=False)
    assert latest["pipeline"] == "minmax" and latest["model_class"] == "RamPINN" and latest["split_policy"] == "random"
    model, info = model_from_state_dict(torch.load(cfg["ckpt_best"], map_location="cpu", weights_only=False), S)
    assert info["pipeline"] == "minmax" and isinstance(model, RamPINN) and not isinstance(model, RamPINNPhysical)
