"""Flower 1.30.0 ServerApp for DDPF-Neuro with global/personalized separation and resume."""

from __future__ import annotations

import csv
import gc
import shutil
import time
from pathlib import Path
from typing import Any

import torch
from flwr.app import ArrayRecord, ConfigRecord, Context, MetricRecord
from flwr.serverapp import Grid, ServerApp
from tqdm import tqdm

from federated.ddpf.state import atomic_torch_save, get_system_telemetry, set_fl_seeds
from federated.ddpf.strategy import DDPFNeuroStrategy
from federated.evaluation.fl_evaluator import evaluate_model_on_split
from federated.models.unet_fl import build_fl_model


def _snapshot_best_personalized_states(
    run_ckpt_dir: Path, server_round: int, num_clients: int = 5
) -> None:
    """Snapshot round-matched personalized models and local states for best_round."""
    src_dir = run_ckpt_dir / "client_states"
    dst_dir = run_ckpt_dir / "best_client_states"
    dst_dir.mkdir(parents=True, exist_ok=True)
    for k in range(1, num_clients + 1):
        cid = f"C{k}"
        for suffix in (f"{cid}_latest.pt", f"{cid}_personalized_r{server_round}.pt"):
            src = src_dir / suffix
            if src.exists():
                dst_name = f"{cid}_personalized.pt" if "personalized" in suffix else suffix
                shutil.copy2(src, dst_dir / dst_name)


def build_ddpf_server_app(
    cfg: dict[str, Any],
    scenario: str,
    run_ckpt_dir: Path,
    run_log_dir: Path,
) -> ServerApp:
    """Create Flower 1.30.0 ServerApp for DDPF-Neuro with strict Val selection."""
    fl_cfg = cfg["federated"]
    train_cfg = cfg["training"]
    ddpf_cfg = cfg["ddpf"]
    preproc_dir = Path(cfg["paths"]["preprocessed_dir"])
    splits_dir = Path(cfg["paths"]["splits_dir"])

    num_clients = int(fl_cfg.get("num_clients", 5))
    num_rounds = int(fl_cfg["num_rounds"])
    val_interval = int(fl_cfg.get("val_interval", 1))
    fraction_train = float(fl_cfg.get("fraction_train", 1.0))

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
            print(f"[DDPF-Neuro/{scenario}] Resuming from round {round_offset}/{num_rounds}")

        remaining_rounds = num_rounds - round_offset
        if remaining_rounds <= 0:
            print(f"[DDPF-Neuro/{scenario}] All {num_rounds} rounds already completed.")
            return

        strategy = DDPFNeuroStrategy(
            initial_global_sd=initial_arrays.to_torch_state_dict(),
            ddpf_cfg=ddpf_cfg,
            fraction_train=fraction_train,
            fraction_evaluate=0.0,
            min_train_nodes=num_clients,
            min_evaluate_nodes=0,
            min_available_nodes=num_clients,
        )
        strategy.prev_delta_vecs = prev_vecs

        round_pbar = tqdm(
            total=num_rounds,
            initial=round_offset,
            desc=f"[DDPF-Neuro | {scenario} | {device}]",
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
                    desc=f"[R{actual_round}/{num_rounds} DDPF Global Val | {device}]",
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
                    _snapshot_best_personalized_states(run_ckpt_dir, actual_round, num_clients)

            comm = strategy.round_comm_bytes.get(local_round, {"down_bytes": 0, "up_bytes": 0})
            total_bytes = int(comm["down_bytes"] + comm["up_bytes"])
            r_sec = strategy.round_train_seconds.get(local_round, 0.0)
            telem = get_system_telemetry()

            # Offset round index inside stored diagnostics & flush CSVs
            r_diags = strategy.round_client_diagnostics.get(local_round, [])
            for drow in r_diags:
                drow_copy = dict(drow)
                drow_copy["round"] = actual_round
                diag_rows_all.append(drow_copy)

            if diag_rows_all:
                with open(diag_csv, "w", newline="", encoding="utf-8") as f:
                    writer = csv.DictWriter(f, fieldnames=list(diag_rows_all[0].keys()))
                    writer.writeheader()
                    writer.writerows(diag_rows_all)

            row = {
                "round": actual_round,
                "train_seconds": r_sec,
                "comm_bytes": total_bytes,
                "comm_mib": round(total_bytes / (1024**2), 3),
                "comm_mb": round(total_bytes / (1000**2), 3),
                "disk_free_gb": telem["disk_free_gb"],
                "ram_available_gb": telem["ram_available_gb"],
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
                val_dice=f"{val_metrics_dict['val_mean_dice']:.4f}" if should_val else "skip",
                best=f"{best_val_dice:.4f}@R{best_round}" if best_round > 0 else "n/a",
                refresh=False,
            )
            return MetricRecord({"val_mean_dice": float(val_metrics_dict["val_mean_dice"])})

        train_cfg_record = ConfigRecord(
            {
                "local-epochs": int(train_cfg["local_epochs"]),
                "lr": float(train_cfg["lr"]),
            }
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

        # Enrich history_rows with train metrics
        for row in history_rows:
            actual_r = int(row["round"])
            if actual_r <= round_offset:
                continue
            local_r = actual_r - round_offset
            tr_m = dict(result.train_metrics_clientapp.get(local_r, {}))
            row["train_task_loss"] = float(tr_m.get("train_task_loss", float("nan")))
            row["pers_loss"] = float(tr_m.get("pers_loss", float("nan")))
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
