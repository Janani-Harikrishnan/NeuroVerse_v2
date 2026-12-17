"""End-to-end Flower 1.30.0 simulation runner and post-training evaluation."""

from __future__ import annotations

import gc
import json
import os
import shutil
import time
from pathlib import Path
from typing import Any

import pandas as pd
import torch
from flwr.simulation import run_simulation

from federated.clients.brats_client import build_client_app
from federated.evaluation.fl_evaluator import (
    evaluate_model_on_split,
    summarize_per_client_metrics,
)
from federated.models.unet_fl import build_fl_model
from federated.server.brats_server import build_server_app
from federated.utils.state import merge_fedbn_state_dict


def verify_preflight_safety(
    cfg: dict[str, Any], scenario: str, min_free_gb: float = 5.0
) -> dict[str, Any]:
    """Verify CUDA GPU, VRAM, disk space, and zero train/val/test leakage before running."""
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU is required for federated simulation.")
    torch.cuda.init()
    free_vram, total_vram = torch.cuda.mem_get_info(0)
    disk = shutil.disk_usage("/home/janani/Projects/Neuroverse")
    free_disk_gb = disk.free / (1024**3)
    if free_disk_gb < min_free_gb:
        raise RuntimeError(f"Insufficient disk space: {free_disk_gb:.2f} GB < {min_free_gb} GB")

    splits_dir = Path(cfg["paths"]["splits_dir"])
    clients_dir = Path(cfg["paths"]["clients_dir"]) / scenario
    train_ids = set(pd.read_csv(splits_dir / "train_patients.csv")["patient_id"])
    val_ids = set(pd.read_csv(splits_dir / "val_patients.csv")["patient_id"])
    test_ids = set(pd.read_csv(splits_dir / "test_patients.csv")["patient_id"])

    seen: set[str] = set()
    client_counts: dict[str, int] = {}
    for k in range(1, 6):
        cid = f"C{k}"
        c_df = pd.read_csv(clients_dir / f"{cid}.csv")
        ids = set(c_df["patient_id"])
        assert len(ids) == len(c_df), f"Duplicate patient in {scenario}/{cid}"
        assert len(ids & val_ids) == 0, f"Val leakage in {scenario}/{cid}"
        assert len(ids & test_ids) == 0, f"Test leakage in {scenario}/{cid}"
        assert len(seen & ids) == 0, f"Overlap across clients in {scenario}/{cid}"
        seen |= ids
        client_counts[cid] = len(c_df)
    assert seen == train_ids, f"Client union != train_patients.csv in {scenario}"

    return {
        "gpu_name": torch.cuda.get_device_name(0),
        "vram_free_gb": round(free_vram / (1024**3), 2),
        "vram_total_gb": round(total_vram / (1024**3), 2),
        "disk_free_gb": round(free_disk_gb, 2),
        "client_counts": client_counts,
        "zero_leakage_verified": True,
    }


def run_federated_experiment(
    cfg: dict[str, Any],
    algorithm: str,
    scenario: str,
    force: bool = False,
) -> dict[str, Any]:
    """Execute one complete (algorithm, scenario) federated run and evaluate Val & Test."""
    algo = algorithm.lower()
    run_name = f"{algo}_{scenario}_seed{cfg['seed']}"
    ckpt_root = Path(cfg["paths"]["checkpoint_dir"]) / run_name
    log_root = Path(cfg["paths"]["log_dir"]) / run_name
    summary_path = log_root / "run_summary.json"

    if summary_path.exists() and not force:
        print(f"[{run_name}] Existing run_summary.json found; loading cached summary.")
        with open(summary_path, "r", encoding="utf-8") as f:
            return json.load(f)

    preflight = verify_preflight_safety(cfg, scenario)
    scenario_dir = Path(cfg["paths"]["clients_dir"]) / scenario
    preproc_dir = Path(cfg["paths"]["preprocessed_dir"])
    splits_dir = Path(cfg["paths"]["splits_dir"])

    ckpt_root.mkdir(parents=True, exist_ok=True)
    log_root.mkdir(parents=True, exist_ok=True)

    client_app = build_client_app(
        cfg=cfg,
        algorithm=algo,
        scenario_dir=scenario_dir,
        run_ckpt_dir=ckpt_root,
    )
    server_app = build_server_app(
        cfg=cfg,
        algorithm=algo,
        scenario=scenario,
        run_ckpt_dir=ckpt_root,
        run_log_dir=log_root,
    )

    t_sim_start = time.time()
    run_simulation(
        server_app=server_app,
        client_app=client_app,
        num_supernodes=int(cfg["federated"]["num_clients"]),
        backend_name="ray",
        backend_config={
            "init_args": {
                "num_gpus": 1,
                "ignore_reinit_error": True,
            },
            "client_resources": {
                "num_cpus": int(cfg["federated"].get("ray_client_cpus", 4)),
                "num_gpus": float(cfg["federated"].get("ray_client_gpus", 1.0)),
            },
        },
        verbose_logging=False,
    )
    sim_seconds = time.time() - t_sim_start

    # Post-training frozen evaluation on Validation (187) and Held-Out Test (188)
    device = torch.device("cuda:0")
    best_ckpt = torch.load(ckpt_root / "best_model.pt", map_location="cpu", weights_only=False)
    best_round = int(best_ckpt["round"])
    history_df = pd.read_csv(log_root / "round_history.csv")

    per_client_test_rows: list[dict[str, Any]] = []
    per_client_summaries: dict[str, dict[str, Any]] = {}

    if algo == "fedbn":
        non_bn_sd = best_ckpt["non_bn_state_dict"]
        best_client_dir = ckpt_root / "best_client_states"
        # Evaluate each client's personalized FedBN model on Val and Test
        val_summaries_c: list[dict[str, Any]] = []
        for k in range(1, 6):
            cid = f"C{k}"
            bn_sd = torch.load(best_client_dir / f"{cid}_fedbn.pt", map_location="cpu", weights_only=True)
            m = build_fl_model(algo, cfg["model"])
            m.load_state_dict(merge_fedbn_state_dict(non_bn_sd, bn_sd), strict=True)

            _, c_val_sum = evaluate_model_on_split(
                model=m,
                manifest_csv=splits_dir / "val_patients.csv",
                data_dir=preproc_dir / "val",
                cfg=cfg,
                device=device,
                compute_hd=(k == 1),
                desc=f"[{run_name}] Final Val {cid} (R{best_round})",
            )
            val_summaries_c.append(c_val_sum)

            c_test_df, c_test_sum = evaluate_model_on_split(
                model=m,
                manifest_csv=splits_dir / "test_patients.csv",
                data_dir=preproc_dir / "test",
                cfg=cfg,
                device=device,
                compute_hd=True,
                desc=f"[{run_name}] Held-Out Test {cid} (R{best_round})",
            )
            c_test_df.to_csv(log_root / f"test_per_patient_{cid}.csv", index=False)
            per_client_summaries[cid] = c_test_sum
            per_client_test_rows.append({"client_id": cid, **c_test_sum})
            del m
            gc.collect()
            torch.cuda.empty_cache()

        # For FedBN, "global" summary represents the mean across the 5 client models
        # (also evaluate a uniform BN-averaged model transparently for comparison).
        avg_bn: dict[str, torch.Tensor] = {}
        bn_sds = [
            torch.load(best_client_dir / f"C{k}_fedbn.pt", map_location="cpu", weights_only=True)
            for k in range(1, 6)
        ]
        for key in bn_sds[0]:
            if bn_sds[0][key].is_floating_point():
                avg_bn[key] = sum(sd[key].float() for sd in bn_sds) / 5.0
            else:
                avg_bn[key] = bn_sds[0][key].clone()
        m_global = build_fl_model(algo, cfg["model"])
        m_global.load_state_dict(merge_fedbn_state_dict(non_bn_sd, avg_bn), strict=True)
        val_df, val_summary = evaluate_model_on_split(
            model=m_global,
            manifest_csv=splits_dir / "val_patients.csv",
            data_dir=preproc_dir / "val",
            cfg=cfg,
            device=device,
            compute_hd=True,
            desc=f"[{run_name}] Global(BN-Avg) Val",
        )
        test_df, test_summary = evaluate_model_on_split(
            model=m_global,
            manifest_csv=splits_dir / "test_patients.csv",
            data_dir=preproc_dir / "test",
            cfg=cfg,
            device=device,
            compute_hd=True,
            desc=f"[{run_name}] Global(BN-Avg) Held-Out Test",
        )
        val_df.to_csv(log_root / "global_val_per_patient_metrics.csv", index=False)
        test_df.to_csv(log_root / "global_test_per_patient_metrics.csv", index=False)
        del m_global
        gc.collect()
        torch.cuda.empty_cache()
    else:
        global_sd = best_ckpt["model_state_dict"]
        m_global = build_fl_model(algo, cfg["model"])
        m_global.load_state_dict(global_sd, strict=True)

        val_df, val_summary = evaluate_model_on_split(
            model=m_global,
            manifest_csv=splits_dir / "val_patients.csv",
            data_dir=preproc_dir / "val",
            cfg=cfg,
            device=device,
            compute_hd=True,
            desc=f"[{run_name}] Global Final Val (R{best_round})",
        )
        test_df, test_summary = evaluate_model_on_split(
            model=m_global,
            manifest_csv=splits_dir / "test_patients.csv",
            data_dir=preproc_dir / "test",
            cfg=cfg,
            device=device,
            compute_hd=True,
            desc=f"[{run_name}] Global Held-Out Test (R{best_round})",
        )
        val_df.to_csv(log_root / "global_val_per_patient_metrics.csv", index=False)
        test_df.to_csv(log_root / "global_test_per_patient_metrics.csv", index=False)
        del m_global
        gc.collect()
        torch.cuda.empty_cache()

        # Evaluate each client's pre-aggregation local model at best_round on Held-Out Test
        best_client_dir = ckpt_root / "best_client_states"
        for k in range(1, 6):
            cid = f"C{k}"
            c_path = best_client_dir / f"{cid}_latest.pt"
            if not c_path.exists():
                c_path = ckpt_root / "client_states" / f"{cid}_latest.pt"
            c_sd = torch.load(c_path, map_location="cpu", weights_only=True)
            mc = build_fl_model(algo, cfg["model"])
            mc.load_state_dict(c_sd, strict=True)
            c_test_df, c_test_sum = evaluate_model_on_split(
                model=mc,
                manifest_csv=splits_dir / "test_patients.csv",
                data_dir=preproc_dir / "test",
                cfg=cfg,
                device=device,
                compute_hd=False,
                desc=f"[{run_name}] Client {cid} Held-Out Test (R{best_round})",
            )
            c_test_df.to_csv(log_root / f"test_per_patient_{cid}.csv", index=False)
            per_client_summaries[cid] = c_test_sum
            per_client_test_rows.append({"client_id": cid, **c_test_sum})
            del mc
            gc.collect()
            torch.cuda.empty_cache()

    pd.DataFrame(per_client_test_rows).to_csv(log_root / "per_client_test_metrics.csv", index=False)
    client_agg = summarize_per_client_metrics(per_client_summaries)

    total_comm_mb = float(history_df["total_comm_mb"].sum()) if "total_comm_mb" in history_df else 0.0
    peak_vram_gb = float(history_df["peak_vram_gb"].max()) if "peak_vram_gb" in history_df else 0.0

    run_summary = {
        "run_name": run_name,
        "algorithm": algo,
        "scenario": scenario,
        "seed": int(cfg["seed"]),
        "num_rounds": int(cfg["federated"]["num_rounds"]),
        "local_epochs": int(cfg["training"]["local_epochs"]),
        "best_round": best_round,
        "best_val_mean_dice_selection": round(float(best_ckpt["best_val_mean_dice"]), 4),
        "simulation_wall_seconds": round(sim_seconds, 2),
        "total_comm_mb": round(total_comm_mb, 3),
        "peak_client_vram_gb": round(peak_vram_gb, 3),
        "preflight": preflight,
        "global_val_metrics": val_summary,
        "global_test_metrics": test_summary,
        "per_client_test_summary": client_agg,
        "per_client_test_details": per_client_summaries,
        "best_checkpoint": str(ckpt_root / "best_model.pt"),
    }
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(run_summary, f, indent=2)
    return run_summary
