"""Phase 6 DDPF-Neuro runner with L2-normalized bottleneck diversity, post-best Ditto personalization, and lean checkpoints."""

from __future__ import annotations

import csv
import gc
import json
import shutil
import time
from collections import OrderedDict
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from flwr.app import ArrayRecord, ConfigRecord, Context, Message, MetricRecord, RecordDict
from flwr.clientapp import ClientApp
from flwr.serverapp import Grid, ServerApp
from flwr.simulation import run_simulation
from torch.utils.data import DataLoader
from tqdm import tqdm

from centralized.training.dataset import BraTSNPZDataset, collate_patch_batch
from federated.ddpf.difficulty import compute_local_difficulty_raw_signals
from federated.ddpf.personalization import run_personalized_finetuning
from federated.ddpf.state import atomic_torch_save, get_system_telemetry, set_fl_seeds
from federated.ddpf.strategy import DDPFNeuroStrategy
from federated.ddpf.uncertainty import estimate_patch_batch_mc_uncertainty
from federated.evaluation.fl_evaluator import evaluate_model_on_split, summarize_per_client_metrics
from federated.models.unet_fl import build_fl_model
from federated.phase6.baselines import apply_simulated_fault_to_state
from federated.simulation.runner import verify_preflight_safety
from federated.training.local_trainer import build_client_train_loader, run_local_training


def _extract_l2_normalized_diagnostic_stats(
    model: nn.Module,
    diag_loader: DataLoader,
    device: torch.device,
    max_batches: int = 10,
) -> tuple[float, dict[str, torch.Tensor] | None]:
    """Compute hard-region ratio and L2-normalized bottleneck channel moments (scale-invariant W2)."""
    model = model.to(device)
    model.eval()
    hard_ratios: list[float] = []
    bottleneck_feats: list[torch.Tensor] = []
    captured: list[torch.Tensor] = []

    def _hook(_mod: nn.Module, _inp: Any, out: torch.Tensor) -> None:
        if isinstance(out, torch.Tensor) and out.ndim == 5:
            captured.append(out.detach().float())

    handle = None
    for name, mod in model.named_modules():
        if name.endswith("1.submodule.1.submodule.1.submodule.1.submodule"):
            handle = mod.register_forward_hook(_hook)
            break

    with torch.no_grad():
        for b_idx, batch in enumerate(diag_loader):
            if b_idx >= max_batches:
                break
            imgs = batch["image"].to(device, non_blocking=True)
            segs = batch["seg"]
            fg_cnt = int(torch.count_nonzero(segs > 0).item())
            if fg_cnt > 0:
                hard_cnt = int(torch.count_nonzero((segs == 1) | (segs == 3)).item())
                hard_ratios.append(float(hard_cnt) / float(fg_cnt))
            if handle is not None:
                captured.clear()
                _ = model(imgs)
                if captured:
                    pooled = captured[-1].mean(dim=(2, 3, 4))  # [B, C]
                    # L2-normalize per sample so W2 magnitude cannot drift across rounds
                    normed = torch.nn.functional.normalize(pooled, p=2, dim=1)
                    bottleneck_feats.append(normed.cpu())

    if handle is not None:
        handle.remove()

    hr = float(np.mean(hard_ratios)) if hard_ratios else 0.5
    moments: dict[str, torch.Tensor] | None = None
    if bottleneck_feats:
        stacked = torch.cat(bottleneck_feats, dim=0)
        mu = stacked.mean(dim=0)
        std = stacked.std(dim=0, unbiased=False) if stacked.shape[0] > 1 else torch.zeros_like(mu)
        moments = {"mu": mu.float(), "std": std.float()}
    return hr, moments


def _build_p6_ddpf_client_app(
    cfg: dict[str, Any],
    scenario_dir: Path,
    run_ckpt_dir: Path,
    robustness_cfg: dict[str, Any] | None = None,
) -> ClientApp:
    client_states_dir = run_ckpt_dir / "client_states"
    client_states_dir.mkdir(parents=True, exist_ok=True)
    preproc_dir = Path(cfg["paths"]["preprocessed_dir"])

    ddpf_cfg = cfg["ddpf"]
    diff_cfg = ddpf_cfg.get("difficulty", {})
    div_cfg = ddpf_cfg.get("diversity", {})
    unc_cfg = ddpf_cfg.get("uncertainty", {})

    client_app = ClientApp()

    @client_app.train()
    def train(msg: Message, context: Context) -> Message:
        import torch

        device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
        partition_id = int(context.node_config["partition-id"])
        cid = f"C{partition_id + 1}"
        server_round = int(msg.content["config"]["server-round"])
        seed = int(cfg["seed"]) + server_round * 100 + partition_id
        set_fl_seeds(seed)

        model = build_fl_model("fedavg", cfg["model"])
        incoming_global_sd = msg.content["arrays"].to_torch_state_dict()

        _, should_drop = apply_simulated_fault_to_state(
            OrderedDict(), {}, cid, server_round, robustness_cfg, seed
        )
        if should_drop:
            return Message(
                content=RecordDict(
                    {
                        "arrays": ArrayRecord(incoming_global_sd),
                        "metrics": MetricRecord({
                            "num-examples": 0,
                            "num_steps": 0,
                            "train_task_loss": 0.0,
                            "train_total_loss": 0.0,
                            "train_prox_loss": 0.0,
                            "train_seconds": 0.0,
                            "peak_vram_gb": 0.0,
                            "client_num": int(partition_id + 1),
                            "raw_mc_uncertainty": 0.0,
                            "raw_mc_mi": 0.0,
                            "wt_entropy": 0.0,
                            "tc_entropy": 0.0,
                            "et_entropy": 0.0,
                            "mc_seconds": 0.0,
                            "raw_hard_region_complexity": 0.5,
                        }),
                    }
                ),
                reply_to=msg,
            )

        model.load_state_dict(incoming_global_sd, strict=True)

        client_csv = scenario_dir / f"{cid}.csv"
        train_ds, train_loader = build_client_train_loader(
            client_csv=client_csv,
            preprocessed_train_dir=preproc_dir / "train",
            cfg=cfg,
            seed=seed,
        )

        diag_ds = BraTSNPZDataset(
            manifest_csv=client_csv,
            data_dir=preproc_dir / "train",
            mode="train",
            patch_size=tuple(int(x) for x in cfg["training"]["patch_size"]),
            patches_per_load=2,
            tumor_bias_prob=0.80,
            augment=False,
            seed=int(cfg["seed"]) + 500 + partition_id,
        )
        diag_ds.set_epoch(server_round)
        diag_loader = DataLoader(
            diag_ds,
            batch_size=1,
            shuffle=False,
            num_workers=min(2, int(cfg["training"].get("num_workers", 2))),
            pin_memory=(device.type == "cuda"),
            persistent_workers=False,
            collate_fn=collate_patch_batch,
        )

        mc_stats: dict[str, float] | None = None
        if bool(unc_cfg.get("enabled", True)) and bool(diff_cfg.get("use_mc_uncertainty", True)):
            mc_stats = estimate_patch_batch_mc_uncertainty(
                model=model,
                loader=diag_loader,
                device=device,
                mc_samples=int(unc_cfg.get("mc_samples", 5)),
                max_batches=int(unc_cfg.get("diag_max_batches", 10)),
                dropout_p=float(unc_cfg.get("dropout_p", 0.1)),
                use_amp=bool(cfg["training"].get("use_amp", True)),
                seed=seed + 11,
                show_progress=False,
            )

        hard_ratio, latent_moments = _extract_l2_normalized_diagnostic_stats(
            model=model,
            diag_loader=diag_loader,
            device=device,
            max_batches=int(unc_cfg.get("diag_max_batches", 10)),
        )

        res = run_local_training(
            model=model,
            algorithm="fedavg",
            client_id=cid,
            server_round=server_round,
            train_loader=train_loader,
            train_ds=train_ds,
            cfg=cfg,
            device=device,
            show_progress=False,
        )

        raw_signals = compute_local_difficulty_raw_signals(
            avg_task_loss=float(res["metrics"]["train_task_loss"]),
            mc_uncertainty_stats=mc_stats,
            hard_region_ratio=hard_ratio,
        )

        upload_sd, _ = apply_simulated_fault_to_state(
            res["upload_state_dict"], incoming_global_sd, cid, server_round, robustness_cfg, seed
        )
        atomic_torch_save(upload_sd, client_states_dir / f"{cid}_latest.pt")

        metrics_out = dict(res["metrics"])
        metrics_out.update(
            {
                "client_num": int(partition_id + 1),
                "raw_mc_uncertainty": raw_signals["raw_mc_uncertainty"],
                "raw_mc_mi": raw_signals["raw_mc_mi"],
                "wt_entropy": float(mc_stats.get("WT_entropy", 0.0)) if mc_stats else 0.0,
                "tc_entropy": float(mc_stats.get("TC_entropy", 0.0)) if mc_stats else 0.0,
                "et_entropy": float(mc_stats.get("ET_entropy", 0.0)) if mc_stats else 0.0,
                "mc_seconds": float(mc_stats.get("mc_seconds", 0.0)) if mc_stats else 0.0,
                "raw_hard_region_complexity": raw_signals["raw_hard_region_complexity"],
            }
        )

        reply_dict: dict[str, Any] = {
            "arrays": ArrayRecord(upload_sd),
            "metrics": MetricRecord(metrics_out),
        }
        if bool(div_cfg.get("use_feature_moments", True)) and latent_moments is not None:
            reply_dict["latent_moments"] = ArrayRecord(latent_moments)

        del model, train_loader, train_ds, diag_loader, diag_ds, res
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        return Message(content=RecordDict(reply_dict), reply_to=msg)

    return client_app


def _build_p6_ddpf_server_app(
    cfg: dict[str, Any],
    scenario: str,
    run_ckpt_dir: Path,
    run_log_dir: Path,
) -> ServerApp:
    fl_cfg = cfg["federated"]
    train_cfg = cfg["training"]
    ddpf_cfg = cfg["ddpf"]
    preproc_dir = Path(cfg["paths"]["preprocessed_dir"])
    splits_dir = Path(cfg["paths"]["splits_dir"])

    num_clients = int(fl_cfg.get("num_clients", 5))
    num_rounds = int(fl_cfg["num_rounds"])
    val_interval = int(fl_cfg.get("val_interval", 5))
    fraction_train = float(fl_cfg.get("fraction_train", 1.0))
    min_train_nodes = int(fl_cfg.get("min_train_nodes", num_clients))

    server_app = ServerApp()

    @server_app.main()
    def main(grid: Grid, context: Context) -> None:
        device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
        set_fl_seeds(int(cfg["seed"]))

        model_template = build_fl_model("fedavg", cfg["model"])
        full_init_sd = model_template.state_dict()
        initial_arrays = ArrayRecord(full_init_sd)

        round_ckpt_path = run_ckpt_dir / "latest_server_state.pt"
        best_ckpt_path = run_ckpt_dir / "best_model.pt"
        history_csv = run_log_dir / "round_history.csv"
        diag_csv = run_log_dir / "client_round_diagnostics.csv"
        run_ckpt_dir.mkdir(parents=True, exist_ok=True)
        run_log_dir.mkdir(parents=True, exist_ok=True)

        round_offset = 0
        history_rows: list[dict[str, Any]] = []
        diag_rows_all: list[dict[str, Any]] = []
        best_val_dice = -1.0
        best_round = -1
        prev_vecs: dict[str, torch.Tensor] = {}

        if round_ckpt_path.exists():
            saved = torch.load(round_ckpt_path, map_location="cpu", weights_only=False)
            round_offset = int(saved["completed_round"])
            initial_arrays = ArrayRecord(saved["arrays_sd"])
            best_val_dice = float(saved["best_val_dice"])
            best_round = int(saved["best_round"])
            history_rows = list(saved["history_rows"])
            diag_rows_all = list(saved.get("diag_rows_all", []))
            prev_vecs = dict(saved.get("prev_delta_vecs", {}))

        remaining_rounds = num_rounds - round_offset
        if remaining_rounds <= 0:
            return

        strategy = DDPFNeuroStrategy(
            initial_global_sd=initial_arrays.to_torch_state_dict(),
            ddpf_cfg=ddpf_cfg,
            fraction_train=fraction_train,
            fraction_evaluate=0.0,
            min_train_nodes=min_train_nodes,
            min_evaluate_nodes=0,
            min_available_nodes=num_clients,
        )
        strategy.prev_delta_vecs = prev_vecs

        round_pbar = tqdm(
            total=num_rounds,
            initial=round_offset,
            desc=f"[P6 DDPF-Neuro | {scenario} | s{cfg['seed']} | {device}]",
            unit="rnd",
            dynamic_ncols=True,
        )
        t_run_start = time.time()

        def _evaluate_fn(local_round: int, arrays: ArrayRecord) -> MetricRecord | None:
            nonlocal best_val_dice, best_round
            if local_round == 0:
                return None

            actual_round = round_offset + local_round
            should_val = (actual_round % val_interval == 0) or (actual_round == num_rounds)
            sd_cpu = arrays.to_torch_state_dict()

            val_metrics_dict = {
                "val_WT_dice": float("nan"),
                "val_TC_dice": float("nan"),
                "val_ET_dice": float("nan"),
                "val_mean_dice": float("nan"),
            }
            if should_val:
                eval_model = build_fl_model("fedavg", cfg["model"])
                eval_model.load_state_dict(sd_cpu, strict=True)
                _, val_summary = evaluate_model_on_split(
                    model=eval_model,
                    manifest_csv=splits_dir / "val_patients.csv",
                    data_dir=preproc_dir / "val",
                    cfg=cfg,
                    device=device,
                    compute_hd=False,
                    desc=f"[R{actual_round}/{num_rounds} DDPF Val]",
                )
                del eval_model
                gc.collect()
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()

                val_mean = float(val_summary["mean_dice_mean"])
                val_metrics_dict = {
                    "val_WT_dice": float(val_summary["WT_dice_mean"]),
                    "val_TC_dice": float(val_summary["TC_dice_mean"]),
                    "val_ET_dice": float(val_summary["ET_dice_mean"]),
                    "val_mean_dice": val_mean,
                }
                if val_mean > best_val_dice:
                    best_val_dice = val_mean
                    best_round = actual_round
                    atomic_torch_save(
                        {
                            "round": actual_round,
                            "algorithm": "ddpf_neuro",
                            "scenario": scenario,
                            "model_state_dict": sd_cpu,
                            "best_val_mean_dice": best_val_dice,
                            "config": cfg,
                        },
                        best_ckpt_path,
                    )
                    src_dir = run_ckpt_dir / "client_states"
                    dst_dir = run_ckpt_dir / "best_client_states"
                    dst_dir.mkdir(parents=True, exist_ok=True)
                    for k in range(1, num_clients + 1):
                        src = src_dir / f"C{k}_latest.pt"
                        if src.exists():
                            shutil.copy2(src, dst_dir / f"C{k}_latest.pt")

            comm = strategy.round_comm_bytes.get(local_round, {"down_bytes": 0, "up_bytes": 0})
            total_bytes = int(comm["down_bytes"] + comm["up_bytes"])
            telem = get_system_telemetry()

            for drow in strategy.round_client_diagnostics.get(local_round, []):
                dcopy = dict(drow)
                dcopy["round"] = actual_round
                diag_rows_all.append(dcopy)
            if diag_rows_all:
                with open(diag_csv, "w", newline="", encoding="utf-8") as f:
                    writer = csv.DictWriter(f, fieldnames=list(diag_rows_all[0].keys()))
                    writer.writeheader()
                    writer.writerows(diag_rows_all)

            row = {
                "round": actual_round,
                "train_seconds": strategy.round_train_seconds.get(local_round, 0.0),
                "comm_bytes": total_bytes,
                "comm_mib": round(total_bytes / (1024**2), 3),
                "comm_mb": round(total_bytes / (1000**2), 3),
                "disk_free_gb": telem["disk_free_gb"],
                **val_metrics_dict,
            }
            history_rows.append(row)
            with open(history_csv, "w", newline="", encoding="utf-8") as f:
                writer = csv.DictWriter(f, fieldnames=list(row.keys()))
                writer.writeheader()
                writer.writerows(history_rows)

            atomic_torch_save(
                {
                    "completed_round": actual_round,
                    "arrays_sd": sd_cpu,
                    "best_val_dice": best_val_dice,
                    "best_round": best_round,
                    "history_rows": history_rows,
                    "diag_rows_all": diag_rows_all,
                    "prev_delta_vecs": strategy.prev_delta_vecs,
                },
                round_ckpt_path,
            )
            round_pbar.update(1)
            round_pbar.set_postfix(
                val=f"{val_metrics_dict['val_mean_dice']:.4f}" if should_val else "skip",
                best=f"{best_val_dice:.4f}@R{best_round}" if best_round > 0 else "n/a",
                refresh=False,
            )
            return MetricRecord({"val_mean_dice": float(val_metrics_dict["val_mean_dice"])})

        train_cfg_record = ConfigRecord(
            {"local-epochs": int(train_cfg["local_epochs"]), "lr": float(train_cfg["lr"])}
        )
        if round_offset > 0:
            orig_cfg_train = strategy.configure_train

            def _offset_cfg_train(sr: int, arr: ArrayRecord, cr: ConfigRecord, g: Grid):
                return orig_cfg_train(sr + round_offset, arr, cr, g)

            strategy.configure_train = _offset_cfg_train  # type: ignore[method-assign]

        result = strategy.start(
            grid=grid,
            initial_arrays=initial_arrays,
            num_rounds=remaining_rounds,
            timeout=7200,
            train_config=train_cfg_record,
            evaluate_fn=_evaluate_fn,
        )
        round_pbar.close()

        for row in history_rows:
            actual_r = int(row["round"])
            if actual_r <= round_offset:
                continue
            local_r = actual_r - round_offset
            tr_m = dict(result.train_metrics_clientapp.get(local_r, {}))
            row["train_task_loss"] = float(tr_m.get("train_task_loss", float("nan")))
            row["peak_vram_gb"] = float(tr_m.get("peak_vram_gb", float("nan")))
        with open(history_csv, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(history_rows[0].keys()))
            writer.writeheader()
            writer.writerows(history_rows)

        atomic_torch_save(
            {
                "completed_round": num_rounds,
                "arrays_sd": result.arrays.to_torch_state_dict(),
                "best_val_dice": best_val_dice,
                "best_round": best_round,
                "total_fl_wall_seconds": round(time.time() - t_run_start, 2),
                "history_rows": history_rows,
                "diag_rows_all": diag_rows_all,
                "prev_delta_vecs": strategy.prev_delta_vecs,
            },
            round_ckpt_path,
        )

    return server_app


def run_phase6_ddpf_experiment(
    cfg: dict[str, Any],
    scenario: str,
    run_name: str | None = None,
    robustness_cfg: dict[str, Any] | None = None,
    force: bool = False,
    prune_scratch_after: bool = True,
) -> dict[str, Any]:
    """Execute one Phase 6 DDPF-Neuro run (or ablation variant) with separated Global/Personalized eval."""
    rname = run_name or f"ddpf_neuro_{scenario}_seed{cfg['seed']}"
    ckpt_root = Path(cfg["paths"]["checkpoint_dir"]) / rname
    log_root = Path(cfg["paths"]["log_dir"]) / rname
    summary_path = log_root / "run_summary.json"

    if summary_path.exists() and not force:
        with open(summary_path, "r", encoding="utf-8") as f:
            return json.load(f)

    preflight = verify_preflight_safety(cfg, scenario, min_free_gb=2.5)
    scenario_dir = Path(cfg["paths"]["clients_dir"]) / scenario
    preproc_dir = Path(cfg["paths"]["preprocessed_dir"])
    splits_dir = Path(cfg["paths"]["splits_dir"])
    num_clients = int(cfg["federated"].get("num_clients", 5))

    ckpt_root.mkdir(parents=True, exist_ok=True)
    log_root.mkdir(parents=True, exist_ok=True)

    capp = _build_p6_ddpf_client_app(
        cfg=cfg, scenario_dir=scenario_dir, run_ckpt_dir=ckpt_root, robustness_cfg=robustness_cfg
    )
    sapp = _build_p6_ddpf_server_app(
        cfg=cfg, scenario=scenario, run_ckpt_dir=ckpt_root, run_log_dir=log_root
    )

    t0 = time.time()
    run_simulation(
        server_app=sapp,
        client_app=capp,
        num_supernodes=num_clients,
        backend_name="ray",
        backend_config={
            "init_args": {"num_gpus": 1, "ignore_reinit_error": True},
            "client_resources": {
                "num_cpus": int(cfg["federated"].get("ray_client_cpus", 4)),
                "num_gpus": float(cfg["federated"].get("ray_client_gpus", 1.0)),
            },
        },
        verbose_logging=False,
    )
    sim_sec = time.time() - t0

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    best_ckpt = torch.load(ckpt_root / "best_model.pt", map_location="cpu", weights_only=False)
    best_round = int(best_ckpt["round"])
    global_best_sd = best_ckpt["model_state_dict"]
    history_df = pd.read_csv(log_root / "round_history.csv")

    # 1. Global Model Evaluation
    m_global = build_fl_model("fedavg", cfg["model"])
    m_global.load_state_dict(global_best_sd, strict=True)
    n_params = sum(p.numel() for p in m_global.parameters())

    global_val_df, global_val_sum = evaluate_model_on_split(
        m_global, splits_dir / "val_patients.csv", preproc_dir / "val", cfg, device, compute_hd=True,
        desc=f"[{rname}] Global Val (R{best_round})",
    )
    global_test_df, global_test_sum = evaluate_model_on_split(
        m_global, splits_dir / "test_patients.csv", preproc_dir / "test", cfg, device, compute_hd=True,
        desc=f"[{rname}] Global Held-Out Test (R{best_round})",
    )
    global_val_df.to_csv(log_root / "global_val_per_patient_metrics.csv", index=False)
    global_test_df.to_csv(log_root / "global_test_per_patient_metrics.csv", index=False)
    del m_global
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    pers_cfg = cfg["ddpf"].get("personalization", {})
    pers_enabled = bool(pers_cfg.get("enabled", True))

    # 2. Pre-aggregation client local models (evaluated when personalization is disabled)
    best_client_dir = ckpt_root / "best_client_states"
    local_rows: list[dict[str, Any]] = []
    local_summaries: dict[str, dict[str, Any]] = {}
    if not pers_enabled:
        for k in range(1, num_clients + 1):
            cid = f"C{k}"
            c_path = best_client_dir / f"{cid}_latest.pt"
            if not c_path.exists():
                continue
            mc = build_fl_model("fedavg", cfg["model"])
            mc.load_state_dict(torch.load(c_path, map_location="cpu", weights_only=True), strict=True)
            _, c_sum = evaluate_model_on_split(
                mc, splits_dir / "test_patients.csv", preproc_dir / "test", cfg, device, compute_hd=False,
                desc=f"[{rname}] Pre-Agg Local {cid} Test",
            )
            local_summaries[cid] = c_sum
            local_rows.append({"client_id": cid, **c_sum})
            del mc
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        if local_rows:
            pd.DataFrame(local_rows).to_csv(log_root / "per_client_test_metrics.csv", index=False)
    local_agg = summarize_per_client_metrics(local_summaries) if local_summaries else {}

    # 3. Controlled Post-Global Ditto Personalization anchored directly to theta_best (zero lag, zero test leakage)
    pers_val_rows: list[dict[str, Any]] = []
    pers_val_summaries: dict[str, dict[str, Any]] = {}
    pers_test_rows: list[dict[str, Any]] = []
    pers_test_summaries: dict[str, dict[str, Any]] = {}
    pers_overhead_sec = 0.0

    if pers_enabled:
        pers_wrap_cfg = {
            "seed": cfg["seed"],
            "loss": cfg["loss"],
            "training": cfg["training"],
            "personalization": pers_cfg,
        }
        for k in range(1, num_clients + 1):
            cid = f"C{k}"
            _, client_loader = build_client_train_loader(
                client_csv=scenario_dir / f"{cid}.csv",
                preprocessed_train_dir=preproc_dir / "train",
                cfg=cfg,
                seed=int(cfg["seed"]) + 700 + k,
            )
            pm = build_fl_model("fedavg", cfg["model"])
            phi_sd, p_met = run_personalized_finetuning(
                model=pm,
                global_anchor_sd=global_best_sd,
                prev_personalized_sd=None,  # blend_gamma=1.0 direct anchor to frozen theta_best
                train_loader=client_loader,
                cfg=pers_wrap_cfg,
                device=device,
                client_id=cid,
                server_round=best_round,
            )
            pers_overhead_sec += float(p_met["pers_seconds"])
            atomic_torch_save(phi_sd, best_client_dir / f"{cid}_personalized.pt")
            pm.load_state_dict(phi_sd, strict=True)

            _, c_val_sum = evaluate_model_on_split(
                pm, splits_dir / "val_patients.csv", preproc_dir / "val", cfg, device, compute_hd=False,
                desc=f"[{rname}] Pers Val {cid}",
            )
            pers_val_summaries[cid] = c_val_sum
            pers_val_rows.append({"client_id": cid, **c_val_sum})

            c_test_df, c_test_sum = evaluate_model_on_split(
                pm, splits_dir / "test_patients.csv", preproc_dir / "test", cfg, device, compute_hd=True,
                desc=f"[{rname}] Pers Test {cid}",
            )
            c_test_df.to_csv(log_root / f"personalized_test_per_patient_{cid}.csv", index=False)
            pers_test_summaries[cid] = c_test_sum
            pers_test_rows.append({"client_id": cid, **c_test_sum})

            del pm, client_loader
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

        pd.DataFrame(pers_val_rows).to_csv(log_root / "personalized_val_metrics.csv", index=False)
        pd.DataFrame(pers_test_rows).to_csv(log_root / "personalized_test_metrics.csv", index=False)

    pers_val_agg = summarize_per_client_metrics(pers_val_summaries) if pers_enabled else {}
    pers_test_agg = summarize_per_client_metrics(pers_test_summaries) if pers_enabled else {}

    total_bytes = int(history_df["comm_bytes"].sum()) if "comm_bytes" in history_df else 0
    peak_vram_gb = float(history_df["peak_vram_gb"].max()) if "peak_vram_gb" in history_df else 0.0
    mc_overhead_sec = 0.0
    diag_csv = log_root / "client_round_diagnostics.csv"
    if diag_csv.exists():
        ddf = pd.read_csv(diag_csv)
        if "mc_seconds" in ddf.columns:
            mc_overhead_sec = round(float(ddf["mc_seconds"].sum()), 2)

    summary = {
        "run_name": rname,
        "algorithm": "ddpf_neuro",
        "scenario": scenario,
        "seed": int(cfg["seed"]),
        "num_rounds": int(cfg["federated"]["num_rounds"]),
        "local_epochs": int(cfg["training"]["local_epochs"]),
        "num_parameters": int(n_params),
        "best_round": best_round,
        "best_val_mean_dice_selection": round(float(best_ckpt["best_val_mean_dice"]), 4),
        "simulation_wall_seconds": round(sim_sec, 2),
        "mc_overhead_seconds": mc_overhead_sec,
        "pers_overhead_seconds": round(pers_overhead_sec, 2),
        "total_comm_bytes": total_bytes,
        "total_comm_mib": round(total_bytes / (1024**2), 3),
        "total_comm_mb": round(total_bytes / (1000**2), 3),
        "peak_client_vram_gb": round(peak_vram_gb, 3),
        "personalization_enabled": pers_enabled,
        "robustness_cfg": robustness_cfg or {},
        "preflight": preflight,
        "global_val_metrics": global_val_sum,
        "global_test_metrics": global_test_sum,
        "per_client_test_summary": local_agg,
        "per_client_test_details": local_summaries,
        "personalized_val_summary": pers_val_agg,
        "personalized_test_summary": pers_test_agg,
        "personalized_test_details": pers_test_summaries,
        "best_checkpoint": str(ckpt_root / "best_model.pt"),
    }
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    if prune_scratch_after:
        for scratch in (ckpt_root / "latest_server_state.pt",):
            if scratch.exists():
                scratch.unlink()
        for p in (ckpt_root / "client_states").glob("C*_latest.pt"):
            p.unlink()
        for p in best_client_dir.glob("C*_latest.pt"):
            p.unlink()

    return summary
