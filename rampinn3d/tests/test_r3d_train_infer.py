# -*- coding: utf-8 -*-
"""train3d / metrics3d / infer3d / test3d: naming, smoke training, metrics.csv, best/latest, resume guard, evaluation, ladder, tiled inference, TIF."""
from __future__ import annotations

import json

import numpy as np
import pytest
import torch
from torch.utils.data import DataLoader

import dataset3d as ds
import infer3d
import metrics3d as mt
import networks3d as nt
import physics3d as ph
import test3d
import train3d
from score_real_cube import load_cube_syx

S, P, BASE = 64, 16, 8


@pytest.fixture(scope="module")
def toy_cfg(tmp_path_factory, toy_bank):
    root = tmp_path_factory.mktemp("run")
    # the toy fixture has no cube, so rows mode is used; field sampling is tested in test_r3d_noise_field.py
    return train3d.build_config(n_wl=S, patch=P, n_train=8, n_test=4, bank_name="toy", bank_path=toy_bank["path"], base_channels=BASE,
                                noise_mode="rows", save_dir=root / "saved_models", run_root=root / "runs")


@pytest.fixture(scope="module")
def toy_splits(toy_cfg):
    return train3d.load_splits(toy_cfg, verbose=False)


def test_build_config_naming(toy_cfg):
    assert toy_cfg["tag"] == "phys3d_eps0p002-0p03_pk1-6_nbank-toy_p16_tr8"  # rows mode -> nbank
    assert toy_cfg["stem"] == f"model_RamPINN3D_{toy_cfg['tag']}_supervised_nwl64_fwhm6-30ch_kkpad4_c8_eq_fresh"
    assert toy_cfg["ckpt_best"].name.endswith("_best.pth") and toy_cfg["metrics_csv"].name == "metrics.csv"
    assert toy_cfg["run_dir"].name == toy_cfg["stem"].replace("model_RamPINN3D_", "")
    # default (field) and control (rows) tags differ
    assert "_nfield-cells_" in train3d.build_config()["tag"]
    assert "_nbank-cells_" in train3d.build_config(noise_mode="rows")["tag"]
    with pytest.raises(ValueError):
        train3d.build_config(train_mode="semi")
    with pytest.raises(ValueError):
        train3d.build_config(kk_pad_mode="mirror")
    with pytest.raises(ValueError):
        train3d.build_config(noise_mode="white")
    c1 = train3d.build_config(kk_pad_factor=1, scale_equivariant=False)
    assert "_kkpad" not in c1["stem"] and "_eq" not in c1["stem"] and c1["stem"].endswith("_fresh")
    assert "_nwl200" in train3d.build_config()["stem"]


def test_training_writes_checkpoints_metrics_and_resume_guard(toy_cfg, toy_splits):
    ev = train3d.main(toy_cfg, num_epochs=2, eval_every=1, batch_size=4, num_workers=0, use_amp=False, auto_resume=True,
                      save_official=True, splits=toy_splits, device="cpu", make_figures=True)
    for k in ("mse", "pearson", "amp_log2", "eps_fit", "nrb_rel", "map_corr", "map_noise_px", "map_rmse_rel"):
        assert k in ev
    assert np.isfinite(ev["mse"]) and np.isfinite(ev["map_noise_px"])
    for k in ("ckpt_best", "ckpt_latest", "ckpt_infer"):
        assert toy_cfg[k].is_file(), k
    rows = toy_cfg["metrics_csv"].read_text(encoding="utf-8").strip().splitlines()
    assert len(rows) == 3 and rows[0].startswith("epoch,train_loss,train_mse,train_kk,train_nrb,test_mse")
    assert (toy_cfg["run_dir"] / "manifest.json").is_file() and (toy_cfg["fig_dir"] / "epoch_0002.png").is_file()
    payload = torch.load(toy_cfg["ckpt_latest"], map_location="cpu", weights_only=False)
    for k in ("epoch", "model_state_dict", "optimizer_state_dict", "batch_size", "learning_rate", "n_train", "patch", "base_channels", "noise_model"):
        assert k in payload, k
    assert payload["epoch"] == 2 and payload["pipeline"] == "physical3d" and payload["noise_model"]["kind"] == "empirical_bank"
    best = torch.load(toy_cfg["ckpt_best"], map_location="cpu", weights_only=False)
    m, info = nt.model_from_state_dict(best, S)
    m.load_state_dict(best, strict=True)
    assert info["base_channels"] == BASE
    # resume guard: mismatching lr / batch refused
    with pytest.raises(RuntimeError):
        train3d.main(toy_cfg, num_epochs=3, eval_every=1, batch_size=4, learning_rate=1e-4, num_workers=0, use_amp=False,
                     auto_resume=True, splits=toy_splits, device="cpu", make_figures=False)
    with pytest.raises(RuntimeError):
        train3d.main(toy_cfg, num_epochs=3, eval_every=1, batch_size=2, num_workers=0, use_amp=False, auto_resume=True,
                     splits=toy_splits, device="cpu", make_figures=False)
    # matching -> resume from epoch 3, one more csv row
    train3d.main(toy_cfg, num_epochs=3, eval_every=1, batch_size=4, num_workers=0, use_amp=False, auto_resume=True,
                 splits=toy_splits, device="cpu", make_figures=False)
    assert torch.load(toy_cfg["ckpt_latest"], map_location="cpu", weights_only=False)["epoch"] == 3
    assert len(toy_cfg["metrics_csv"].read_text(encoding="utf-8").strip().splitlines()) == 4
    # already finished -> nothing to do
    assert train3d.main(toy_cfg, num_epochs=3, eval_every=1, batch_size=4, num_workers=0, use_amp=False, auto_resume=True,
                        splits=toy_splits, device="cpu", make_figures=False) == {}


def test_smoke_mode_writes_no_official_files(toy_cfg, toy_splits, tmp_path):
    cfg = {**toy_cfg, "ckpt_best": tmp_path / "b.pth", "ckpt_latest": tmp_path / "l.pth", "ckpt_infer": tmp_path / "i.pth",
           "metrics_csv": tmp_path / "m.csv", "run_dir": tmp_path / "run", "fig_dir": tmp_path / "run" / "figures"}
    ev = train3d.main(cfg, num_epochs=1, eval_every=1, max_train_batches=1, batch_size=2, num_workers=0, use_amp=False,
                      auto_resume=False, save_official=False, splits=toy_splits, device="cpu", make_figures=False)
    assert "mse" in ev
    assert not any(p.exists() for p in (cfg["ckpt_best"], cfg["ckpt_latest"], cfg["ckpt_infer"], cfg["metrics_csv"]))


def test_evaluate_patches_and_ladder(toy_cfg, toy_splits, toy_ref):
    te = toy_splits["test_dataset"]
    torch.manual_seed(0)
    model = nt.RamPINN3D(S, base_channels=BASE).eval()
    ev = mt.evaluate_patches(model, DataLoader(te, batch_size=2, shuffle=False), "cpu", te)
    assert ev["n_patches"] == 4 and ev["n_pixels"] == 4 * P * P
    assert 0 <= ev["eps_fit_gt"]["r2"] <= 1 and ev["map_noise_gt_px"] >= 0
    # perfect prediction -> ideal metrics
    class Oracle(torch.nn.Module):
        def forward(self, x):
            y = torch.stack([te[i][1] for i in range(len(te))])
            return y[: x.shape[0]], torch.ones_like(x)
    ev0 = mt.evaluate_patches(Oracle(), DataLoader(te, batch_size=4, shuffle=False), "cpu", te)
    assert ev0["mse"] == 0 and ev0["map_noise_px"] == 0 and abs(ev0["map_corr"] - 1) < 1e-9 and ev0["amp_log2"] == 0
    rows = mt.ladder_diagnostic(model, "cpu", np.load(toy_ref), toy_splits["sources"]["test"], patch=P, n_rep=2,
                                eps_list=(0.0, 0.01), fwhm_list=(8.0,), center_ch=30)
    assert len(rows) == 2 and np.isnan(rows[0]["net_ratio"]) and np.isfinite(rows[1]["net_ratio"]) and np.isfinite(rows[1]["kk_ratio"])
    assert rows[1]["band"] == [26, 35] and rows[1]["noise_ratio"] >= 0
    lp = mt.ladder_patch(np.load(toy_ref), 0.02, fwhm_ch=8.0, center_ch=30, patch=P)
    assert lp["cars_clean"].shape == (S, P, P) and np.allclose(lp["nrb_amp"][:, 0, 0] ** 2, lp["I_ref"])
    mt.print_ladder(rows)


def test_tiled_inference_matches_whole_image(toy_cfg, toy_settings):
    torch.manual_seed(1)
    model = nt.RamPINN3D(S, base_channels=BASE).eval()
    rng = np.random.default_rng(0)
    cube = np.zeros((S, 40, 46), np.float32)
    for y in range(3):
        for x in range(3):
            p = ph.synthesize_patch(300 + 3 * y + x, toy_settings)["cars_clean"]
            cube[:, 16 * y : 16 * y + 16, 16 * x : 16 * x + 16] = p[:, : min(16, 40 - 16 * y), : min(16, 46 - 16 * x)]
    cube += rng.standard_normal(cube.shape).astype(np.float32) * 0.002
    with torch.inference_mode():
        whole, whole_n = model(torch.from_numpy(cube)[None])
    whole, whole_n = whole[0].numpy(), whole_n[0].numpy()
    r32, a32 = infer3d.predict_cube(model, cube, "cpu", tile=32, margin=10, batch_tiles=2, progress=False)
    r_all, _ = infer3d.predict_cube(model, cube, "cpu", tile=200, margin=12, progress=False)
    inner = (slice(None), slice(12, -12), slice(12, -12))
    scale = float(np.abs(whole).mean())
    assert np.abs(r32[inner] - whole[inner]).max() < 1e-4 * scale  # interior equals a whole-image pass (edges may differ by padding)
    assert np.abs(a32[inner] - whole_n[inner]).max() < 1e-4 * float(np.abs(whole_n).mean())
    assert np.abs(r32 - r_all).max() < 1e-4 * scale  # both tilings agree everywhere
    with pytest.raises(ValueError):
        infer3d.predict_cube(model, cube, "cpu", tile=32, margin=8, progress=False)
    with pytest.raises(ValueError):
        infer3d.tile_starts(50, 20, 10)
    assert infer3d.tile_starts(100, 40, 10) == [0, 20, 40, 60]
    assert infer3d.tile_starts(64, 64, 12) == [0]


def test_infer_end_to_end_with_scoring(toy_cfg, toy_ref, tmp_path):
    torch.manual_seed(1)
    model = nt.RamPINN3D(S, base_channels=BASE)
    wpath = tmp_path / "model_RamPINN3D_toy_supervised_c8_eq_fresh_best.pth"
    torch.save(model.state_dict(), wpath)
    ref = np.load(toy_ref)
    rng = np.random.default_rng(0)
    yy, xx = np.mgrid[:30, :34]
    cell = ((yy - 15) ** 2 + (xx - 17) ** 2) < 8**2
    lp_cell = mt.ladder_patch(ref, 0.02, fwhm_ch=8.0, center_ch=30, patch=1)["cars_clean"][:, 0, 0]
    lp_bg = mt.ladder_patch(ref, 0.003, fwhm_ch=8.0, center_ch=30, patch=1)["cars_clean"][:, 0, 0]
    cube = np.where(cell[None], lp_cell[:, None, None], lp_bg[:, None, None]).astype(np.float32)
    cube += rng.standard_normal(cube.shape).astype(np.float32) * 0.002
    cube_path = tmp_path / "cube.npy"
    np.save(cube_path, cube)
    res = infer3d.run_inference(wpath, cube_path=cube_path, nrb_ref_path=toy_ref, out_dir=tmp_path / "out", n_wl=S, tile=32, margin=10,
                                score=True, extra_tifs=[], exclude_bank=False, device="cpu", cfg=toy_cfg)
    assert res["stem"] == "toy_supervised_c8_eq_fresh"
    back = load_cube_syx(res["raman_tif"], n_wl=S)
    assert back.shape == cube.shape and np.isfinite(back).all()
    assert res["nrb_tif"] is not None and (tmp_path / "out" / "score_toy_supervised_c8_eq_fresh.json").is_file()
    sc = json.loads((tmp_path / "out" / "score_toy_supervised_c8_eq_fresh.json").read_text(encoding="utf-8"))
    assert "KK+PEC (reference)" in sc["methods"] and "toy_supervised_c8_eq_fresh" in sc["methods"]
    assert infer3d.output_stem("model_RamPINN3D_abc_latest.pth") == "abc"
    assert infer3d.resolve_weights(wpath, toy_cfg) == wpath
    with pytest.raises(FileNotFoundError):
        infer3d.resolve_weights("nope.pth", toy_cfg)


def test_test3d_run_test(toy_cfg, toy_ref):
    res = test3d.run_test("best", cfg=toy_cfg, nrb_ref_path=toy_ref, device="cpu", eps_list=(0.0, 0.01), fwhm_list=(8.0,), center_ch=30,
                          make_figure=True)
    assert "test_eval" in res and "ladder" in res and (toy_cfg["run_dir"] / "ladder.json").is_file()
    assert (toy_cfg["run_dir"] / "test_panel.png").is_file()
