"""Flower 1.30.0 ServerApp factory with validation selection, logging, and resume."""

from __future__ import annotations

import csv
import gc
import shutil
import time
from collections import OrderedDict
from pathlib import Path
from typing import Any

import torch
from flwr.app import ArrayRecord, ConfigRecord, Context, MetricRecord
from flwr.serverapp import Grid, ServerApp
from tqdm import tqdm

from federated.evaluation.fl_evaluator import evaluate_model_on_split
from federated.models.unet_fl import build_fl_model
from federated.strategies.algorithms import (
    NeuroverseFedAvg,
    NeuroverseFedBN,
    NeuroverseFedProx,
    NeuroverseScaffold,
)
from federated.utils.state import (
    atomic_torch_save,
    get_bn_parameter_keys,
    get_trainable_param_names,
    set_fl_seeds,
    split_fedbn_state_dict,
)


def _snapshot_best_client_states(
    run_ckpt_dir: Path, algorithm: str, server_round: int, num_clients: int = 5
) -> None:
    """Copy current client states into best_client_states/ at the selected best round."""
    src_dir = run_ckpt_dir / "client_states"
    dst_dir = run_ckpt_dir / "best_client_states"
    dst_dir.mkdir(parents=True, exist_ok=True)
    for k in range(1, num_clients + 1):
        cid = f"C{k}"
        latest = src_dir / f"{cid}_latest.pt"
        if latest.exists():
            shutil.copy2(latest, dst_dir / f"{cid}_latest.pt")
        if algorithm.lower() == "fedbn":
            bn_r = src_dir / f"{cid}_fedbn_r{server_round}.pt"
            if bn_r.exists():
                shutil.copy2(bn_r, dst_dir / f"{cid}_fedbn.pt")


def build_server_app(
    cfg: dict[str, Any],
    algorithm: str,
    scenario: str,
    run_ckpt_dir: Path,
    run_log_dir: Path,
) -> ServerApp:
    """Create a Flower 1.30.0 ServerApp for one federated experiment."""
    algo = algorithm.lower()
    fl_cfg = cfg["federated"]
    train_cfg = cfg["training"]
    preproc_dir = Path(cfg["paths"]["preprocessed_dir"])
    splits_dir = Path(cfg["paths"]["splits_dir"])

    num_clients = int(fl_cfg.get("num_clients", 5))
    num_rounds = int(fl_cfg["num_rounds"])
    val_interval = int(fl_cfg.get("val_interval", 2))
    fraction_train = float(fl_cfg.get("fraction_train", 1.0))

    server_app = ServerApp()

    @server_app.main()
    def main(grid: Grid, context: Context) -> None:
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA GPU is required for Neuroverse server evaluation.")
        device = torch.device("cuda:0")
        set_fl_seeds(int(cfg["seed"]))

        model_template = build_fl_model(algo, cfg["model"])
        full_init_sd = model_template.state_dict()
        bn_keys = get_bn_parameter_keys(model_template) if algo == "fedbn" else []

        if algo == "fedbn":
            init_non_bn, _ = split_fedbn_state_dict(full_init_sd, bn_keys)
            initial_arrays = ArrayRecord(init_non_bn)
        else:
            initial_arrays = ArrayRecord(full_init_sd)

        round_ckpt_path = run_ckpt_dir / "latest_server_state.pt"
        best_ckpt_path = run_ckpt_dir / "best_model.pt"
        history_csv = run_log_dir / "round_history.csv"
        run_ckpt_dir.mkdir(parents=True, exist_ok=True)
        run_log_dir.mkdir(parents=True, exist_ok=True)

        # Resume support if interrupted mid-run
        round_offset = 0
        history_rows: list[dict[str, Any]] = []
        best_val_dice = -1.0
        best_round = -1
        c_server_init: dict[str, torch.Tensor] | None = None

        if round_ckpt_path.exists():
            saved = torch.load(round_ckpt_path, map_location="cpu", weights_only=False)
            round_offset = int(saved["completed_round"])
            initial_arrays = ArrayRecord(saved["arrays_sd"])
            best_val_dice = float(saved["best_val_dice"])
            best_round = int(saved["best_round"])
            history_rows = list(saved["history_rows"])
            c_server_init = saved.get("c_server")
            print(f"[{algo}/{scenario}] Resuming from completed round {round_offset}/{num_rounds}")

        remaining_rounds = num_rounds - round_offset
        if remaining_rounds <= 0:
            print(f"[{algo}/{scenario}] All {num_rounds} rounds already completed.")
            return

        if algo == "scaffold" and c_server_init is None:
            trainable = get_trainable_param_names(model_template)
            c_server_init = {
                k: torch.zeros_like(full_init_sd[k], dtype=torch.float32, device="cpu")
                for k in trainable
            }

        strategy_kwargs = dict(
            fraction_train=fraction_train,
            fraction_evaluate=1.0 if algo == "fedbn" else 0.0,
            min_train_nodes=num_clients,
            min_evaluate_nodes=num_clients if algo == "fedbn" else 0,
            min_available_nodes=num_clients,
        )

        if algo == "fedavg":
            strategy = NeuroverseFedAvg(**strategy_kwargs)
        elif algo == "fedprox":
            strategy = NeuroverseFedProx(
                proximal_mu=float(train_cfg.get("proximal_mu", 0.01)),
                **strategy_kwargs,
            )
        elif algo == "scaffold":
            assert c_server_init is not None
            strategy = NeuroverseScaffold(
                initial_c_server=c_server_init,
                num_total_clients=num_clients,
                **strategy_kwargs,
            )
        elif algo == "fedbn":
            strategy = NeuroverseFedBN(
                val_interval=val_interval,
                num_rounds=num_rounds,
                **strategy_kwargs,
            )
        else:
            raise ValueError(f"Unsupported FL algorithm: {algo}")

        round_pbar = tqdm(
            total=num_rounds,
            initial=round_offset,
            desc=f"[{algo.upper()} | {scenario}] Rounds",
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

            if algo == "fedbn":
                if should_val:
                    atomic_torch_save(
                        sd_cpu,
                        run_ckpt_dir / f"non_bn_r{actual_round}.pt",
                    )
                return MetricRecord({"round": float(actual_round)})

            val_metrics_dict = {
                "val_WT_dice": float("nan"),
                "val_TC_dice": float("nan"),
                "val_ET_dice": float("nan"),
                "val_mean_dice": float("nan"),
            }

            if should_val:
                eval_model = build_fl_model(algo, cfg["model"])
                eval_model.load_state_dict(sd_cpu, strict=True)
                _, val_summary = evaluate_model_on_split(
                    model=eval_model,
                    manifest_csv=splits_dir / "val_patients.csv",
                    data_dir=preproc_dir / "val",
                    cfg=cfg,
                    device=device,
                    compute_hd=False,
                    desc=f"[R{actual_round}/{num_rounds} {algo.upper()} Global Val]",
                )
                del eval_model
                gc.collect()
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
                            "algorithm": algo,
                            "scenario": scenario,
                            "model_state_dict": sd_cpu,
                            "best_val_mean_dice": best_val_dice,
                            "config": cfg,
                        },
                        best_ckpt_path,
                    )
                    _snapshot_best_client_states(run_ckpt_dir, algo, actual_round, num_clients)

            comm = strategy.round_comm_bytes.get(local_round, {"down_bytes": 0, "up_bytes": 0})
            r_sec = strategy.round_train_seconds.get(local_round, 0.0)
            row = {
                "round": actual_round,
                "train_seconds": r_sec,
                "down_bytes": comm["down_bytes"],
                "up_bytes": comm["up_bytes"],
                "total_comm_mb": round((comm["down_bytes"] + comm["up_bytes"]) / (1024**2), 3),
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
                    "c_server": getattr(strategy, "c_server", None),
                    "best_val_dice": best_val_dice,
                    "best_round": best_round,
                    "history_rows": history_rows,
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

        # Override FedBN round offset if resuming
        train_cfg_record = ConfigRecord(
            {
                "local-epochs": int(train_cfg["local_epochs"]),
                "lr": float(train_cfg["lr"]),
            }
        )
        eval_cfg_record = ConfigRecord({"split": "val"})

        # Wrap strategy methods to offset server_round on resume cleanly
        if round_offset > 0:
            orig_cfg_train = strategy.configure_train
            orig_cfg_eval = strategy.configure_evaluate

            def _offset_cfg_train(sr: int, arr: ArrayRecord, cr: ConfigRecord, g: Grid):
                return orig_cfg_train(sr + round_offset, arr, cr, g)

            def _offset_cfg_eval(sr: int, arr: ArrayRecord, cr: ConfigRecord, g: Grid):
                return orig_cfg_eval(sr + round_offset, arr, cr, g)

            strategy.configure_train = _offset_cfg_train  # type: ignore[method-assign]
            strategy.configure_evaluate = _offset_cfg_eval  # type: ignore[method-assign]

        result = strategy.start(
            grid=grid,
            initial_arrays=initial_arrays,
            num_rounds=remaining_rounds,
            timeout=7200,
            train_config=train_cfg_record,
            evaluate_config=eval_cfg_record,
            evaluate_fn=_evaluate_fn,
        )
        round_pbar.close()

        # Enrich round_history.csv with train metrics (and FedBN client-aggregated val metrics)
        if algo == "fedbn":
            prior_rows = list(history_rows)
            new_rows: list[dict[str, Any]] = []
            for local_r in range(1, remaining_rounds + 1):
                actual_r = round_offset + local_r
                comm = strategy.round_comm_bytes.get(local_r, {"down_bytes": 0, "up_bytes": 0})
                r_sec = strategy.round_train_seconds.get(local_r, 0.0)
                tr_m = dict(result.train_metrics_clientapp.get(local_r, {}))
                ev_m = dict(result.evaluate_metrics_clientapp.get(local_r, {}))
                val_mean = float(ev_m.get("val_mean_dice", float("nan")))
                row = {
                    "round": actual_r,
                    "train_seconds": r_sec,
                    "down_bytes": comm["down_bytes"],
                    "up_bytes": comm["up_bytes"],
                    "total_comm_mb": round((comm["down_bytes"] + comm["up_bytes"]) / (1024**2), 3),
                    "train_total_loss": float(tr_m.get("train_total_loss", float("nan"))),
                    "train_task_loss": float(tr_m.get("train_total_loss", float("nan"))),
                    "train_prox_loss": 0.0,
                    "peak_vram_gb": float(tr_m.get("peak_vram_gb", float("nan"))),
                    "val_WT_dice": float(ev_m.get("val_WT_dice", float("nan"))),
                    "val_TC_dice": float(ev_m.get("val_TC_dice", float("nan"))),
                    "val_ET_dice": float(ev_m.get("val_ET_dice", float("nan"))),
                    "val_mean_dice": val_mean,
                }
                new_rows.append(row)
                if not torch.isnan(torch.tensor(val_mean)) and val_mean > best_val_dice:
                    best_val_dice = val_mean
                    best_round = actual_r
            history_rows = prior_rows + new_rows
            chosen_round = best_round if best_round > 0 else num_rounds
            best_non_bn_path = run_ckpt_dir / f"non_bn_r{chosen_round}.pt"
            if best_non_bn_path.exists():
                chosen_non_bn = torch.load(best_non_bn_path, map_location="cpu", weights_only=True)
            else:
                chosen_non_bn = result.arrays.to_torch_state_dict()
            atomic_torch_save(
                {
                    "round": chosen_round,
                    "algorithm": algo,
                    "scenario": scenario,
                    "non_bn_state_dict": chosen_non_bn,
                    "best_val_mean_dice": best_val_dice,
                    "config": cfg,
                },
                best_ckpt_path,
            )
            _snapshot_best_client_states(run_ckpt_dir, algo, chosen_round, num_clients)
            with open(history_csv, "w", newline="", encoding="utf-8") as f:
                writer = csv.DictWriter(f, fieldnames=list(history_rows[0].keys()))
                writer.writeheader()
                writer.writerows(history_rows)
        else:
            # Merge client train metrics into newly appended history_rows
            for row in history_rows:
                actual_r = int(row["round"])
                if actual_r <= round_offset:
                    continue
                local_r = actual_r - round_offset
                tr_m = dict(result.train_metrics_clientapp.get(local_r, {}))
                row["train_total_loss"] = float(tr_m.get("train_total_loss", float("nan")))
                row["train_task_loss"] = float(tr_m.get("train_task_loss", float("nan")))
                row["train_prox_loss"] = float(tr_m.get("train_prox_loss", 0.0))
                row["peak_vram_gb"] = float(tr_m.get("peak_vram_gb", float("nan")))
            with open(history_csv, "w", newline="", encoding="utf-8") as f:
                writer = csv.DictWriter(f, fieldnames=list(history_rows[0].keys()))
                writer.writeheader()
                writer.writerows(history_rows)

        # Save final server summary metadata
        atomic_torch_save(
            {
                "completed_round": num_rounds,
                "arrays_sd": result.arrays.to_torch_state_dict(),
                "c_server": getattr(strategy, "c_server", None),
                "best_val_dice": best_val_dice,
                "best_round": best_round,
                "total_fl_wall_seconds": round(time.time() - t_run_start, 2),
                "history_rows": history_rows,
            },
            round_ckpt_path,
        )

    return server_app
