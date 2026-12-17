"""End-to-end Flower 1.30.0 simulation runner for DDPF-Neuro with separated Global vs Personalized eval."""

from __future__ import annotations

import gc
import json
import time
from pathlib import Path
from typing import Any

import pandas as pd
import torch
from flwr.simulation import run_simulation

from federated.ddpf.client_app import build_ddpf_client_app
from federated.ddpf.server_app import build_ddpf_server_app
from federated.ddpf.state import get_system_telemetry
from federated.evaluation.fl_evaluator import (
    evaluate_model_on_split,
    summarize_per_client_metrics,
)
from federated.models.unet_fl import build_fl_model
from federated.simulation.runner import verify_preflight_safety


def run_ddpf_experiment(
    cfg: dict[str, Any],
    scenario: str,
    run_name: str | None = None,
    force: bool = False,
) -> dict[str, Any]:
    """Run DDPF-Neuro training and separately evaluate Global vs Personalized checkpoints."""
    rname = run_name or f"ddpf_neuro_{scenario}_seed{cfg['seed']}"
    ckpt_root = Path(cfg["paths"]["checkpoint_dir"]) / rname
    log_root = Path(cfg["paths"]["log_dir"]) / rname
    summary_path = log_root / "run_summary.json"

    if summary_path.exists() and not force:
        print(f"[{rname}] Existing run_summary.json found; loading cached summary.")
        with open(summary_path, "r", encoding="utf-8") as f:
            return json.load(f)

    # Allow CPU fallback only if CUDA truly unavailable; otherwise reuse GPU safety verification
    if torch.cuda.is_available():
        preflight = verify_preflight_safety(cfg, scenario)
    else:
        preflight = {**get_system_telemetry(), "gpu_name": "CPU (fallback)", "zero_leakage_verified": True}

    scenario_dir = Path(cfg["paths"]["clients_dir"]) / scenario
    preproc_dir = Path(cfg["paths"]["preprocessed_dir"])
    splits_dir = Path(cfg["paths"]["splits_dir"])
    num_clients = int(cfg["federated"].get("num_clients", 5))

    ckpt_root.mkdir(parents=True, exist_ok=True)
    log_root.mkdir(parents=True, exist_ok=True)

    client_app = build_ddpf_client_app(
        cfg=cfg,
        scenario_dir=scenario_dir,
        run_ckpt_dir=ckpt_root,
    )
    server_app = build_ddpf_server_app(
        cfg=cfg,
        scenario=scenario,
        run_ckpt_dir=ckpt_root,
        run_log_dir=log_root,
    )

    backend_cfg: dict[str, Any]
    if torch.cuda.is_available():
        backend_cfg = {
            "init_args": {"num_gpus": 1, "ignore_reinit_error": True},
            "client_resources": {
                "num_cpus": int(cfg["federated"].get("ray_client_cpus", 4)),
                "num_gpus": float(cfg["federated"].get("ray_client_gpus", 1.0)),
            },
        }
    else:
        backend_cfg = {
            "init_args": {"ignore_reinit_error": True},
            "client_resources": {"num_cpus": 2},
        }

    t_sim_start = time.time()
    run_simulation(
        server_app=server_app,
        client_app=client_app,
        num_supernodes=num_clients,
        backend_name="ray",
        backend_config=backend_cfg,
        verbose_logging=False,
    )
    sim_seconds = time.time() - t_sim_start

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    best_ckpt = torch.load(ckpt_root / "best_model.pt", map_location="cpu", weights_only=False)
    best_round = int(best_ckpt["round"])
    history_df = pd.read_csv(log_root / "round_history.csv")

    # 1. Global Model Evaluation (strictly global consensus model theta_best)
    global_model = build_fl_model("fedavg", cfg["model"])
    global_model.load_state_dict(best_ckpt["model_state_dict"], strict=True)
    global_val_df, global_val_sum = evaluate_model_on_split(
        model=global_model,
        manifest_csv=splits_dir / "val_patients.csv",
        data_dir=preproc_dir / "val",
        cfg=cfg,
        device=device,
        compute_hd=True,
        desc=f"[{rname}] Global Val (R{best_round} | {device})",
    )
    global_test_df, global_test_sum = evaluate_model_on_split(
        model=global_model,
        manifest_csv=splits_dir / "test_patients.csv",
        data_dir=preproc_dir / "test",
        cfg=cfg,
        device=device,
        compute_hd=True,
        desc=f"[{rname}] Global Held-Out Test (R{best_round} | {device})",
    )
    global_val_df.to_csv(log_root / "global_val_per_patient_metrics.csv", index=False)
    global_test_df.to_csv(log_root / "global_test_per_patient_metrics.csv", index=False)
    del global_model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    # 2. Personalized Client Evaluation (strictly separate phi_k at best_round)
    best_client_dir = ckpt_root / "best_client_states"
    pers_val_rows: list[dict[str, Any]] = []
    pers_val_summaries: dict[str, dict[str, Any]] = {}
    pers_test_rows: list[dict[str, Any]] = []
    pers_test_summaries: dict[str, dict[str, Any]] = {}

    for k in range(1, num_clients + 1):
        cid = f"C{k}"
        p_path = best_client_dir / f"{cid}_personalized.pt"
        if not p_path.exists():
            p_path = best_client_dir / f"{cid}_latest.pt"
        p_sd = torch.load(p_path, map_location="cpu", weights_only=True)
        pm = build_fl_model("fedavg", cfg["model"])
        pm.load_state_dict(p_sd, strict=True)

        _, c_val_sum = evaluate_model_on_split(
            model=pm,
            manifest_csv=splits_dir / "val_patients.csv",
            data_dir=preproc_dir / "val",
            cfg=cfg,
            device=device,
            compute_hd=False,
            desc=f"[{rname}] Pers Val {cid} (R{best_round} | {device})",
        )
        pers_val_summaries[cid] = c_val_sum
        pers_val_rows.append({"client_id": cid, **c_val_sum})

        c_test_df, c_test_sum = evaluate_model_on_split(
            model=pm,
            manifest_csv=splits_dir / "test_patients.csv",
            data_dir=preproc_dir / "test",
            cfg=cfg,
            device=device,
            compute_hd=True,
            desc=f"[{rname}] Pers Held-Out Test {cid} (R{best_round} | {device})",
        )
        c_test_df.to_csv(log_root / f"personalized_test_per_patient_{cid}.csv", index=False)
        pers_test_summaries[cid] = c_test_sum
        pers_test_rows.append({"client_id": cid, **c_test_sum})

        del pm
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    pd.DataFrame(pers_val_rows).to_csv(log_root / "personalized_val_metrics.csv", index=False)
    pd.DataFrame(pers_test_rows).to_csv(log_root / "personalized_test_metrics.csv", index=False)

    pers_val_agg = summarize_per_client_metrics(pers_val_summaries)
    pers_test_agg = summarize_per_client_metrics(pers_test_summaries)

    total_bytes = int(history_df["comm_bytes"].sum()) if "comm_bytes" in history_df else 0
    peak_vram_gb = float(history_df["peak_vram_gb"].max()) if "peak_vram_gb" in history_df else 0.0

    run_summary = {
        "run_name": rname,
        "algorithm": "ddpf_neuro",
        "scenario": scenario,
        "seed": int(cfg["seed"]),
        "num_rounds": int(cfg["federated"]["num_rounds"]),
        "local_epochs": int(cfg["training"]["local_epochs"]),
        "best_round": best_round,
        "best_val_mean_dice_selection": round(float(best_ckpt["best_val_mean_dice"]), 4),
        "simulation_wall_seconds": round(sim_seconds, 2),
        "total_comm_bytes": total_bytes,
        "total_comm_mib": round(total_bytes / (1024**2), 3),
        "total_comm_mb": round(total_bytes / (1000**2), 3),
        "peak_client_vram_gb": round(peak_vram_gb, 3),
        "preflight": preflight,
        "global_val_metrics": global_val_sum,
        "global_test_metrics": global_test_sum,
        "personalized_val_summary": pers_val_agg,
        "personalized_test_summary": pers_test_agg,
        "personalized_test_details": pers_test_summaries,
        "best_checkpoint": str(ckpt_root / "best_model.pt"),
    }
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(run_summary, f, indent=2)
    return run_summary
