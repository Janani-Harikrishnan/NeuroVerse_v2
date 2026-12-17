#!/usr/bin/env python3
"""Step 6 (Track 2): Six-Client Cross-Domain Federated Training & Evaluation (C1..C5 + C6).

Executes the frozen Phase 8 configs across Priority 1 (FedAvg, DDPF-Lite, DDPF-Neuro v2 R1)
and Priority 2 (FedProx, Corrected SCAFFOLD) for seeds 42, 43, 44, plus C6 Local-Only baseline,
with Val_macro = 0.5*Val_BraTS21 + 0.5*Val_Africa model selection and strict held-out test isolation.
"""

from __future__ import annotations

import argparse
import copy
import gc
import json
import shutil
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from tqdm import tqdm

PROJECT_ROOT = Path("/home/janani/Projects/Neuroverse")
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from centralized.training.losses import build_loss
from experiments.phase8.run_phase8 import load_phase8_config
from federated.models.unet_fl import build_fl_model
from federated.phase8.manifest_dataset import Phase8ManifestDataset
from federated.phase8.runner import (
    _build_client_train_loader_p8,
    _evaluate_manifest,
    run_phase8_experiment,
)
from federated.ddpf.state import atomic_torch_save, set_fl_seeds

ALGO_CONFIGS: dict[str, str] = {
    "fedavg": "fedavg.yaml",
    "fedprox": "fedprox.yaml",
    "scaffold": "scaffold.yaml",
    "ddpf_lite": "ddpf_lite.yaml",
    "ddpf_v2_r1": "ddpf_v2_r1.yaml",
}


def run_c6_local_only(cfg: dict[str, Any], seed: int, force: bool = False) -> dict[str, Any]:
    """Train C6 Local-Only 3D U-Net on train_africa_glioma (57 pts) with val_africa_glioma selection."""
    m_root = PROJECT_ROOT / "dataset/phase8_manifests"
    c6_manifest = m_root / "scenarios/combined_non_iid/C6.csv"
    val_afr_manifest = m_root / "africa_val_glioma.csv"
    test_afr_glioma = m_root / "africa_test_glioma.csv"
    test_afr_all = m_root / "africa_test_all_cns.csv"
    test_b21 = m_root / "brats21_test.csv"

    rname = f"phase8_local_only_c6_seed{seed}"
    ckpt_root = Path(cfg["paths"]["checkpoint_dir"]) / rname
    log_root = Path(cfg["paths"]["log_dir"]) / rname
    summary_path = log_root / "run_summary.json"
    if summary_path.exists() and not force:
        with open(summary_path, "r", encoding="utf-8") as f:
            return json.load(f)

    ckpt_root.mkdir(parents=True, exist_ok=True)
    log_root.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    set_fl_seeds(seed)

    local_cfg = copy.deepcopy(cfg)
    local_cfg["seed"] = seed
    train_cfg = local_cfg["training"]
    num_epochs = int(local_cfg["federated"]["num_rounds"]) * int(train_cfg["local_epochs"])
    val_interval = int(local_cfg["federated"].get("val_interval", 5))

    ds, loader = _build_client_train_loader_p8(c6_manifest, local_cfg, seed=seed)
    model = build_fl_model("fedavg", local_cfg["model"]).to(device)
    loss_fn = build_loss(local_cfg["loss"]).to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=float(train_cfg["lr"]),
        weight_decay=float(train_cfg["weight_decay"]),
    )
    use_amp = bool(train_cfg.get("use_amp", True)) and device.type == "cuda"
    amp_dtype = torch.bfloat16 if (use_amp and torch.cuda.is_bf16_supported()) else torch.float16
    grad_clip = float(train_cfg.get("grad_clip_norm", 1.0))

    best_val = -1.0
    best_epoch = -1
    best_ckpt = ckpt_root / "best_model.pt"
    t0 = time.time()

    for ep in tqdm(range(1, num_epochs + 1), desc=f"[P8 LocalOnly C6 | s{seed}]", unit="ep"):
        model.train()
        ds.set_epoch(ep)
        for batch in loader:
            imgs = batch["image"].to(device, non_blocking=True)
            segs = batch["seg"].to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_amp):
                logits = model(imgs)
            loss = loss_fn(logits.float(), segs)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=grad_clip)
            optimizer.step()

        if (ep % val_interval == 0) or (ep == num_epochs):
            _, val_sum = _evaluate_manifest(model, val_afr_manifest, local_cfg, device, compute_hd=False, desc=f"[LocalOnly ep{ep} Val Africa]")
            vd = float(val_sum["mean_dice_mean"])
            if vd > best_val:
                best_val = vd
                best_epoch = ep
                atomic_torch_save(
                    {"epoch": ep, "best_val_africa_dice": best_val, "model_state_dict": {k: v.detach().cpu() for k, v in model.state_dict().items()}},
                    best_ckpt,
                )

    elapsed = time.time() - t0
    best_sd = torch.load(best_ckpt, map_location="cpu", weights_only=False)["model_state_dict"]
    model.load_state_dict(best_sd, strict=True)

    test_results: dict[str, Any] = {}
    for tname, tpath in (("brats_africa", test_afr_glioma), ("brats_africa_all_cns", test_afr_all), ("brats2021", test_b21)):
        tdf, tsum = _evaluate_manifest(model, tpath, local_cfg, device, compute_hd=True, desc=f"[LocalOnly s{seed}] Test {tname}")
        tdf.to_csv(log_root / f"global_test_{tname}_per_patient.csv", index=False)
        test_results[tname] = tsum

    del model, optimizer, loss_fn
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()

    out = {
        "run_name": rname,
        "algorithm": "local_only_c6",
        "scenario": "combined_non_iid",
        "seed": seed,
        "best_round": best_epoch,
        "best_val_africa_dice": best_val,
        "simulation_wall_seconds": round(elapsed, 2),
        "global_test_results": test_results,
    }
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    return out


def ensure_all_cns_eval(res: dict[str, Any], cfg: dict[str, Any], force: bool = False) -> dict[str, Any]:
    """Ensure All-CNS test evaluation is also recorded alongside primary Glioma test."""
    rname = res["run_name"]
    ckpt_path = Path(cfg["paths"]["checkpoint_dir"]) / rname / "best_model.pt"
    log_root = Path(cfg["paths"]["log_dir"]) / rname
    all_cns_csv = log_root / "global_test_brats_africa_all_cns_per_patient.csv"
    all_cns_json = log_root / "global_test_brats_africa_all_cns_summary.json"
    if all_cns_json.exists() and not force:
        with open(all_cns_json, "r", encoding="utf-8") as f:
            return json.load(f)

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    sd = torch.load(ckpt_path, map_location="cpu", weights_only=False)["model_state_dict"]
    m = build_fl_model("fedavg", cfg["model"])
    m.load_state_dict(sd, strict=True)
    tdf, tsum = _evaluate_manifest(
        m,
        PROJECT_ROOT / "dataset/phase8_manifests/africa_test_all_cns.csv",
        cfg,
        device,
        compute_hd=True,
        desc=f"[{rname}] All-CNS Test",
    )
    tdf.to_csv(all_cns_csv, index=False)
    with open(all_cns_json, "w", encoding="utf-8") as f:
        json.dump(tsum, f, indent=2)
    del m, sd
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return tsum


def main() -> None:
    parser = argparse.ArgumentParser(description="Execute Phase 8 Track 2 six-client experiments.")
    parser.add_argument("--priority", type=str, default="p1", choices=("p1", "p2", "local_only", "all"))
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44])
    parser.add_argument("--algos", type=str, nargs="*", default=None)
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    if args.algos:
        algos = args.algos
    elif args.priority == "p1":
        algos = ["fedavg", "ddpf_lite", "ddpf_v2_r1"]
    elif args.priority == "p2":
        algos = ["fedprox", "scaffold"]
    elif args.priority == "local_only":
        algos = []
    else:
        algos = ["fedavg", "ddpf_lite", "ddpf_v2_r1", "fedprox", "scaffold"]

    m_root = PROJECT_ROOT / "dataset/phase8_manifests"
    sc_dir = m_root / "scenarios/combined_non_iid"
    client_manifests = {f"C{k}": sc_dir / f"C{k}.csv" for k in range(1, 7)}
    val_manifests = {
        "brats2021": m_root / "brats21_val.csv",
        "brats_africa": m_root / "africa_val_glioma.csv",
    }
    test_manifests = {
        "brats2021": m_root / "brats21_test.csv",
        "brats_africa": m_root / "africa_test_glioma.csv",
    }

    out_dir = PROJECT_ROOT / "results/phase8/track2"
    out_dir.mkdir(parents=True, exist_ok=True)
    summary_rows: list[dict[str, Any]] = []

    for algo in algos:
        base_cfg = load_phase8_config(PROJECT_ROOT / "configs/phase8" / ALGO_CONFIGS[algo])
        for seed in args.seeds:
            free_gb = shutil.disk_usage(PROJECT_ROOT).free / (1024**3)
            if free_gb < 10.0:
                raise RuntimeError(f"Low disk headroom before {algo} seed{seed}: {free_gb:.2f} GB < 10.0 GB")
            cfg = copy.deepcopy(base_cfg)
            cfg["seed"] = int(seed)
            res = run_phase8_experiment(
                cfg=cfg,
                algorithm=algo,
                scenario="combined_non_iid",
                client_manifests=client_manifests,
                val_manifests=val_manifests,
                test_manifests=test_manifests,
                force=args.force,
            )
            all_cns_sum = ensure_all_cns_eval(res, cfg, force=args.force)
            b21 = res["global_test_results"]["brats2021"]
            afr = res["global_test_results"]["brats_africa"]
            pers = res.get("personalized_results", {}).get("C6_africa", {})
            summary_rows.append(
                {
                    "algorithm": algo,
                    "seed": seed,
                    "best_round": res["best_round"],
                    "best_val_macro_dice": round(float(res["best_val_macro_dice"]), 4),
                    "wall_seconds": res["simulation_wall_seconds"],
                    "b21_mean_dice": b21["mean_dice_mean"],
                    "b21_wt_dice": b21["WT_dice_mean"],
                    "b21_tc_dice": b21["TC_dice_mean"],
                    "b21_et_dice": b21["ET_dice_mean"],
                    "b21_hd95": b21["mean_hd95_mean"],
                    "africa_glioma_mean_dice": afr["mean_dice_mean"],
                    "africa_glioma_wt_dice": afr["WT_dice_mean"],
                    "africa_glioma_tc_dice": afr["TC_dice_mean"],
                    "africa_glioma_et_dice": afr["ET_dice_mean"],
                    "africa_glioma_hd95": afr["mean_hd95_mean"],
                    "africa_all_cns_mean_dice": all_cns_sum["mean_dice_mean"],
                    "africa_all_cns_hd95": all_cns_sum["mean_hd95_mean"],
                    "c6_pers_glioma_mean_dice": pers.get("mean_dice_mean", float("nan")),
                    "c6_pers_glioma_wt_dice": pers.get("WT_dice_mean", float("nan")),
                    "c6_pers_glioma_tc_dice": pers.get("TC_dice_mean", float("nan")),
                    "c6_pers_glioma_et_dice": pers.get("ET_dice_mean", float("nan")),
                    "c6_pers_glioma_hd95": pers.get("mean_hd95_mean", float("nan")),
                }
            )

    if args.priority in ("local_only", "all"):
        base_cfg = load_phase8_config(PROJECT_ROOT / "configs/phase8/fedavg.yaml")
        for seed in args.seeds:
            lres = run_c6_local_only(base_cfg, seed=int(seed), force=args.force)
            b21 = lres["global_test_results"]["brats2021"]
            afr = lres["global_test_results"]["brats_africa"]
            afr_all = lres["global_test_results"]["brats_africa_all_cns"]
            summary_rows.append(
                {
                    "algorithm": "local_only_c6",
                    "seed": seed,
                    "best_round": lres["best_round"],
                    "best_val_macro_dice": round(float(lres["best_val_africa_dice"]), 4),
                    "wall_seconds": lres["simulation_wall_seconds"],
                    "b21_mean_dice": b21["mean_dice_mean"],
                    "b21_wt_dice": b21["WT_dice_mean"],
                    "b21_tc_dice": b21["TC_dice_mean"],
                    "b21_et_dice": b21["ET_dice_mean"],
                    "b21_hd95": b21["mean_hd95_mean"],
                    "africa_glioma_mean_dice": afr["mean_dice_mean"],
                    "africa_glioma_wt_dice": afr["WT_dice_mean"],
                    "africa_glioma_tc_dice": afr["TC_dice_mean"],
                    "africa_glioma_et_dice": afr["ET_dice_mean"],
                    "africa_glioma_hd95": afr["mean_hd95_mean"],
                    "africa_all_cns_mean_dice": afr_all["mean_dice_mean"],
                    "africa_all_cns_hd95": afr_all["mean_hd95_mean"],
                    "c6_pers_glioma_mean_dice": afr["mean_dice_mean"],
                    "c6_pers_glioma_wt_dice": afr["WT_dice_mean"],
                    "c6_pers_glioma_tc_dice": afr["TC_dice_mean"],
                    "c6_pers_glioma_et_dice": afr["ET_dice_mean"],
                    "c6_pers_glioma_hd95": afr["mean_hd95_mean"],
                }
            )

    if summary_rows:
        new_df = pd.DataFrame(summary_rows)
        out_csv = out_dir / "track2_runs_summary.csv"
        if out_csv.exists():
            prev = pd.read_csv(out_csv)
            comb = pd.concat([prev, new_df], ignore_index=True).drop_duplicates(subset=["algorithm", "seed"], keep="last")
        else:
            comb = new_df
        comb = comb.sort_values(["algorithm", "seed"]).reset_index(drop=True)
        comb.to_csv(out_csv, index=False)
        print(comb.to_string(index=False))


if __name__ == "__main__":
    main()
