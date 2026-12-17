"""Phase 6 matched-horizon FL baselines (FedAvg, FedProx, Corrected SCAFFOLD) & robustness hooks.

Key Phase 6 Audit Fixes over Phase 4:
  - Identical InstanceNorm3d 3D U-Net backbone (dropout configurable & matched at 0.1).
  - Corrected SCAFFOLD: exact Option II control-variate update c_k^+ = c_k - c + (w^t - y_i)/(K * eta)
    with update-space drift shift applied outside AdamW's nonlinear second-moment denominator.
  - Controlled simulated fault-injection hooks (noise/sign-flip corruption, client dropout failures).
  - Lean checkpoint policy keeping best_model.pt + best_client_states/ and pruning transient buffers.
"""

from __future__ import annotations

import csv
import gc
import json
import shutil
import time
from collections import OrderedDict
from pathlib import Path
from typing import Any

import pandas as pd
import torch
import torch.nn as nn
from flwr.app import ArrayRecord, ConfigRecord, Context, Message, MetricRecord, RecordDict
from flwr.clientapp import ClientApp
from flwr.serverapp import Grid, ServerApp
from flwr.simulation import run_simulation
from tqdm import tqdm

from centralized.training.losses import build_loss
from federated.ddpf.state import atomic_torch_save, get_system_telemetry, set_fl_seeds
from federated.evaluation.fl_evaluator import evaluate_model_on_split, summarize_per_client_metrics
from federated.models.unet_fl import build_fl_model
from federated.simulation.runner import verify_preflight_safety
from federated.strategies.algorithms import (
    NeuroverseFedAvg,
    NeuroverseFedProx,
    NeuroverseScaffold,
)
from federated.training.local_trainer import (
    build_client_train_loader,
    compute_proximal_term,
    run_local_training,
)
from federated.utils.state import get_trainable_param_names


def apply_simulated_fault_to_state(
    sd: OrderedDict[str, torch.Tensor],
    ref_sd: dict[str, torch.Tensor],
    client_id: str,
    server_round: int,
    robustness_cfg: dict[str, Any] | None,
    seed: int,
) -> tuple[OrderedDict[str, torch.Tensor], bool]:
    """Optionally inject simulated corruption or outage for Stage 4 robustness testing.

    Returns (modified_state_dict, should_drop_client).
    """
    if not robustness_cfg:
        return sd, False

    drop_map = robustness_cfg.get("drop_clients_by_round", {})
    if str(server_round) in drop_map and client_id in drop_map[str(server_round)]:
        return sd, True
    if server_round in drop_map and client_id in drop_map[server_round]:
        return sd, True

    corrupt_clients = set(robustness_cfg.get("corrupt_clients", []))
    corrupt_rounds = set(int(r) for r in robustness_cfg.get("corrupt_rounds", []))
    if client_id not in corrupt_clients or server_round not in corrupt_rounds:
        return sd, False

    mode = str(robustness_cfg.get("corruption_mode", "sign_flip")).lower()
    gen = torch.Generator(device="cpu").manual_seed(seed + server_round * 97)
    out: OrderedDict[str, torch.Tensor] = OrderedDict()

    if mode == "sign_flip":
        scale = float(robustness_cfg.get("corruption_scale", 3.0))
        for k, v in sd.items():
            if v.is_floating_point() and k in ref_sd:
                delta = v.float() - ref_sd[k].detach().cpu().float()
                out[k] = (ref_sd[k].detach().cpu().float() - scale * delta).to(dtype=v.dtype)
            else:
                out[k] = v.clone()
    elif mode == "gaussian_noise":
        sigma = float(robustness_cfg.get("noise_std", 0.5))
        for k, v in sd.items():
            if v.is_floating_point():
                noise = torch.randn(v.shape, generator=gen, dtype=torch.float32) * sigma
                out[k] = (v.float() + noise).to(dtype=v.dtype)
            else:
                out[k] = v.clone()
    else:
        raise ValueError(f"Unknown corruption_mode '{mode}'")
    return out, False


def run_corrected_scaffold_local_training(
    model: nn.Module,
    client_id: str,
    server_round: int,
    train_loader: Any,
    train_ds: Any,
    cfg: dict[str, Any],
    device: torch.device,
    c_server: dict[str, torch.Tensor],
    c_local: dict[str, torch.Tensor],
    show_progress: bool = False,
) -> dict[str, Any]:
    """Corrected Option II SCAFFOLD compatible with AdamW.

    Applies AdamW steps cleanly without polluting second-moment denominators with (c - c_k),
    shifts parameters linearly in update space by -lr * (c - c_k) (bounded to prevent
    explosive drift), and computes exact Karimireddy Option II control variates:
      c_k^{new} = c_k - c + (w^t - y_i) / (K * lr)
      delta_c_k = c_k^{new} - c_k
    """
    train_cfg = cfg["training"]
    local_epochs = int(train_cfg["local_epochs"])
    lr = float(train_cfg["lr"])
    weight_decay = float(train_cfg.get("weight_decay", 1e-5))
    grad_clip = float(train_cfg.get("grad_clip_norm", 1.0))
    use_amp = bool(train_cfg.get("use_amp", True)) and device.type == "cuda"

    seed = int(cfg["seed"]) + server_round * 100 + int(client_id.lstrip("C"))
    set_fl_seeds(seed)

    if device.type == "cuda":
        torch.cuda.init()
        torch.cuda.reset_peak_memory_stats(device)

    trainable_names = get_trainable_param_names(model)
    w_start_cpu: dict[str, torch.Tensor] = {
        name: p.detach().cpu().float().clone()
        for name, p in model.named_parameters()
        if p.requires_grad
    }

    model = model.to(device)
    criterion = build_loss(cfg["loss"]).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)

    use_bf16 = use_amp and torch.cuda.is_bf16_supported()
    amp_dtype = torch.bfloat16 if use_bf16 else torch.float16
    scaler = torch.amp.GradScaler("cuda", enabled=(use_amp and not use_bf16))

    drift_gpu: dict[str, torch.Tensor] = {}
    for name in trainable_names:
        drift = c_server[name].to(device=device, dtype=torch.float32) - c_local[name].to(
            device=device, dtype=torch.float32
        )
        # Bound per-tensor drift correction magnitude smoothly to avoid step explosions on early rounds
        drift_gpu[name] = torch.clamp(drift, min=-2.0, max=2.0)

    t0 = time.time()
    total_task_loss = 0.0
    total_steps = 0

    model.train()
    for ep in range(1, local_epochs + 1):
        if train_ds is not None:
            train_ds.set_epoch(server_round * 100 + ep)
        for batch in train_loader:
            imgs = batch["image"].to(device, non_blocking=True)
            segs = batch["seg"].to(device, non_blocking=True)

            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_amp):
                logits = model(imgs)
            task_loss = criterion(logits.float(), segs)

            if not torch.isfinite(task_loss):
                raise FloatingPointError(
                    f"Corrected SCAFFOLD {client_id} R{server_round} ep{ep}: non-finite loss {task_loss.item()}"
                )

            if scaler.is_enabled():
                scaler.scale(task_loss).backward()
                scaler.unscale_(optimizer)
            else:
                task_loss.backward()

            if grad_clip > 0.0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=grad_clip)

            if scaler.is_enabled():
                scaler.step(optimizer)
                scaler.update()
            else:
                optimizer.step()

            # Linear update-space variance-reduction shift outside AdamW moments
            with torch.no_grad():
                for name, param in model.named_parameters():
                    if param.requires_grad:
                        param.data.add_(drift_gpu[name].to(param.dtype), alpha=-lr)

            total_task_loss += float(task_loss.detach().item())
            total_steps += 1

    elapsed_sec = time.time() - t0
    peak_vram_gb = (
        torch.cuda.max_memory_allocated(device) / (1024**3) if device.type == "cuda" else 0.0
    )

    full_sd_cpu: OrderedDict[str, torch.Tensor] = OrderedDict(
        (k, v.detach().cpu().clone()) for k, v in model.state_dict().items()
    )

    # Exact Karimireddy Option II control-variate update
    denom = float(max(1, total_steps)) * lr
    new_c_local: dict[str, torch.Tensor] = {}
    delta_c: dict[str, torch.Tensor] = {}
    for name in trainable_names:
        y_end = full_sd_cpu[name].float()
        c_new = c_local[name].cpu().float() - c_server[name].cpu().float() + (w_start_cpu[name] - y_end) / denom
        new_c_local[name] = c_new
        delta_c[name] = c_new - c_local[name].cpu().float()

    num_examples = len(train_ds) if train_ds is not None else total_steps
    metrics = {
        "num-examples": int(num_examples),
        "num_steps": int(total_steps),
        "train_task_loss": round(total_task_loss / max(1, total_steps), 6),
        "train_total_loss": round(total_task_loss / max(1, total_steps), 6),
        "train_prox_loss": 0.0,
        "train_seconds": round(elapsed_sec, 3),
        "peak_vram_gb": round(peak_vram_gb, 4),
    }

    return {
        "upload_state_dict": full_sd_cpu,
        "full_state_dict": full_sd_cpu,
        "c_local_new": new_c_local,
        "delta_c": delta_c,
        "metrics": metrics,
    }


def _build_phase6_baseline_client_app(
    cfg: dict[str, Any],
    algorithm: str,
    scenario_dir: Path,
    run_ckpt_dir: Path,
    robustness_cfg: dict[str, Any] | None = None,
) -> ClientApp:
    algo = algorithm.lower()
    client_states_dir = run_ckpt_dir / "client_states"
    client_states_dir.mkdir(parents=True, exist_ok=True)
    preproc_dir = Path(cfg["paths"]["preprocessed_dir"])

    client_app = ClientApp()

    @client_app.train()
    def train(msg: Message, context: Context) -> Message:
        import torch

        device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
        partition_id = int(context.node_config["partition-id"])
        cid = f"C{partition_id + 1}"
        server_round = int(msg.content["config"]["server-round"])
        seed = int(cfg["seed"]) + server_round * 100 + partition_id

        model = build_fl_model("fedavg", cfg["model"])
        incoming_sd = msg.content["arrays"].to_torch_state_dict()

        # Check simulated client outage before heavy local work
        _, should_drop = apply_simulated_fault_to_state(
            OrderedDict(), {}, cid, server_round, robustness_cfg, seed
        )
        if should_drop:
            reply_drop: dict[str, Any] = {
                "arrays": ArrayRecord(incoming_sd),
                "metrics": MetricRecord({
                    "num-examples": 0,
                    "num_steps": 0,
                    "train_task_loss": 0.0,
                    "train_total_loss": 0.0,
                    "train_prox_loss": 0.0,
                    "train_seconds": 0.0,
                    "peak_vram_gb": 0.0,
                }),
            }
            if algo == "scaffold_corrected":
                trainable = get_trainable_param_names(model)
                reply_drop["delta_c"] = ArrayRecord(
                    {k: torch.zeros_like(incoming_sd[k], dtype=torch.float32) for k in trainable}
                )
            return Message(content=RecordDict(reply_drop), reply_to=msg)

        model.load_state_dict(incoming_sd, strict=True)

        client_csv = scenario_dir / f"{cid}.csv"
        train_ds, train_loader = build_client_train_loader(
            client_csv=client_csv,
            preprocessed_train_dir=preproc_dir / "train",
            cfg=cfg,
            seed=seed,
        )

        if algo == "scaffold_corrected":
            c_server = msg.content["c_server"].to_torch_state_dict()
            c_path = client_states_dir / f"{cid}_scaffold.pt"
            if c_path.exists():
                c_local = torch.load(c_path, map_location="cpu", weights_only=True)
            else:
                trainable = get_trainable_param_names(model)
                sd_ref = model.state_dict()
                c_local = {
                    k: torch.zeros_like(sd_ref[k], dtype=torch.float32, device="cpu")
                    for k in trainable
                }
            res = run_corrected_scaffold_local_training(
                model=model,
                client_id=cid,
                server_round=server_round,
                train_loader=train_loader,
                train_ds=train_ds,
                cfg=cfg,
                device=device,
                c_server=c_server,
                c_local=c_local,
                show_progress=False,
            )
            atomic_torch_save(res["c_local_new"], client_states_dir / f"{cid}_scaffold.pt")
        else:
            local_cfg = dict(cfg)
            local_cfg["training"] = dict(cfg["training"])
            res = run_local_training(
                model=model,
                algorithm=algo,
                client_id=cid,
                server_round=server_round,
                train_loader=train_loader,
                train_ds=train_ds,
                cfg=local_cfg,
                device=device,
                show_progress=False,
            )

        upload_sd, _ = apply_simulated_fault_to_state(
            res["upload_state_dict"], incoming_sd, cid, server_round, robustness_cfg, seed
        )
        atomic_torch_save(upload_sd, client_states_dir / f"{cid}_latest.pt")

        reply_dict: dict[str, Any] = {
            "arrays": ArrayRecord(upload_sd),
            "metrics": MetricRecord(res["metrics"]),
        }
        if algo == "scaffold_corrected" and res["delta_c"] is not None:
            reply_dict["delta_c"] = ArrayRecord(res["delta_c"])

        del model, train_loader, train_ds, res
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        return Message(content=RecordDict(reply_dict), reply_to=msg)

    return client_app


def _build_phase6_baseline_server_app(
    cfg: dict[str, Any],
    algorithm: str,
    scenario: str,
    run_ckpt_dir: Path,
    run_log_dir: Path,
) -> ServerApp:
    algo = algorithm.lower()
    fl_cfg = cfg["federated"]
    train_cfg = cfg["training"]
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
        run_ckpt_dir.mkdir(parents=True, exist_ok=True)
        run_log_dir.mkdir(parents=True, exist_ok=True)

        round_offset = 0
        history_rows: list[dict[str, Any]] = []
        best_val_dice = -1.0
        best_round = -1
        c_server_init = None

        if round_ckpt_path.exists():
            saved = torch.load(round_ckpt_path, map_location="cpu", weights_only=False)
            round_offset = int(saved["completed_round"])
            initial_arrays = ArrayRecord(saved["arrays_sd"])
            best_val_dice = float(saved["best_val_dice"])
            best_round = int(saved["best_round"])
            history_rows = list(saved["history_rows"])
            c_server_init = saved.get("c_server")

        remaining_rounds = num_rounds - round_offset
        if remaining_rounds <= 0:
            return

        if algo == "scaffold_corrected" and c_server_init is None:
            trainable = get_trainable_param_names(model_template)
            c_server_init = {
                k: torch.zeros_like(full_init_sd[k], dtype=torch.float32, device="cpu")
                for k in trainable
            }

        strategy_kwargs = dict(
            fraction_train=fraction_train,
            fraction_evaluate=0.0,
            min_train_nodes=min_train_nodes,
            min_evaluate_nodes=0,
            min_available_nodes=num_clients,
        )
        if algo == "fedavg":
            strategy = NeuroverseFedAvg(**strategy_kwargs)
        elif algo == "fedprox":
            strategy = NeuroverseFedProx(
                proximal_mu=float(train_cfg.get("proximal_mu", 0.01)),
                **strategy_kwargs,
            )
        elif algo == "scaffold_corrected":
            assert c_server_init is not None
            strategy = NeuroverseScaffold(
                initial_c_server=c_server_init,
                num_total_clients=num_clients,
                **strategy_kwargs,
            )
        else:
            raise ValueError(f"Unsupported Phase 6 baseline: {algo}")

        round_pbar = tqdm(
            total=num_rounds,
            initial=round_offset,
            desc=f"[P6 {algo.upper()} | {scenario} | s{cfg['seed']} | {device}]",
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
                    desc=f"[R{actual_round}/{num_rounds} {algo.upper()} Val]",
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
                            "algorithm": algo,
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
                    "c_server": getattr(strategy, "c_server", None),
                    "best_val_dice": best_val_dice,
                    "best_round": best_round,
                    "history_rows": history_rows,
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
            row["train_prox_loss"] = float(tr_m.get("train_prox_loss", 0.0))
            row["peak_vram_gb"] = float(tr_m.get("peak_vram_gb", float("nan")))
        with open(history_csv, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(history_rows[0].keys()))
            writer.writeheader()
            writer.writerows(history_rows)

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


def run_phase6_baseline_experiment(
    cfg: dict[str, Any],
    algorithm: str,
    scenario: str,
    run_name: str | None = None,
    robustness_cfg: dict[str, Any] | None = None,
    force: bool = False,
    prune_scratch_after: bool = True,
) -> dict[str, Any]:
    """Execute one Phase 6 baseline run (FedAvg, FedProx, Corrected SCAFFOLD) and evaluate."""
    algo = algorithm.lower()
    rname = run_name or f"{algo}_{scenario}_seed{cfg['seed']}"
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

    capp = _build_phase6_baseline_client_app(
        cfg=cfg, algorithm=algo, scenario_dir=scenario_dir, run_ckpt_dir=ckpt_root, robustness_cfg=robustness_cfg
    )
    sapp = _build_phase6_baseline_server_app(
        cfg=cfg, algorithm=algo, scenario=scenario, run_ckpt_dir=ckpt_root, run_log_dir=log_root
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
    history_df = pd.read_csv(log_root / "round_history.csv")

    m_global = build_fl_model("fedavg", cfg["model"])
    m_global.load_state_dict(best_ckpt["model_state_dict"], strict=True)
    n_params = sum(p.numel() for p in m_global.parameters())

    val_df, val_sum = evaluate_model_on_split(
        m_global, splits_dir / "val_patients.csv", preproc_dir / "val", cfg, device, compute_hd=True,
        desc=f"[{rname}] Global Val (R{best_round})",
    )
    test_df, test_sum = evaluate_model_on_split(
        m_global, splits_dir / "test_patients.csv", preproc_dir / "test", cfg, device, compute_hd=True,
        desc=f"[{rname}] Global Held-Out Test (R{best_round})",
    )
    val_df.to_csv(log_root / "global_val_per_patient_metrics.csv", index=False)
    test_df.to_csv(log_root / "global_test_per_patient_metrics.csv", index=False)
    del m_global
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    # Evaluate each client's local model at best_round on Held-Out Test
    best_client_dir = ckpt_root / "best_client_states"
    per_client_rows: list[dict[str, Any]] = []
    per_client_summaries: dict[str, dict[str, Any]] = {}
    for k in range(1, num_clients + 1):
        cid = f"C{k}"
        c_path = best_client_dir / f"{cid}_latest.pt"
        if not c_path.exists():
            continue
        mc = build_fl_model("fedavg", cfg["model"])
        mc.load_state_dict(torch.load(c_path, map_location="cpu", weights_only=True), strict=True)
        _, c_sum = evaluate_model_on_split(
            mc, splits_dir / "test_patients.csv", preproc_dir / "test", cfg, device, compute_hd=False,
            desc=f"[{rname}] Local Client {cid} Test (R{best_round})",
        )
        per_client_summaries[cid] = c_sum
        per_client_rows.append({"client_id": cid, **c_sum})
        del mc
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    pd.DataFrame(per_client_rows).to_csv(log_root / "per_client_test_metrics.csv", index=False)
    client_agg = summarize_per_client_metrics(per_client_summaries)

    total_bytes = int(history_df["comm_bytes"].sum()) if "comm_bytes" in history_df else 0
    peak_vram_gb = float(history_df["peak_vram_gb"].max()) if "peak_vram_gb" in history_df else 0.0

    summary = {
        "run_name": rname,
        "algorithm": algo,
        "scenario": scenario,
        "seed": int(cfg["seed"]),
        "num_rounds": int(cfg["federated"]["num_rounds"]),
        "local_epochs": int(cfg["training"]["local_epochs"]),
        "num_parameters": int(n_params),
        "best_round": best_round,
        "best_val_mean_dice_selection": round(float(best_ckpt["best_val_mean_dice"]), 4),
        "simulation_wall_seconds": round(sim_sec, 2),
        "total_comm_bytes": total_bytes,
        "total_comm_mib": round(total_bytes / (1024**2), 3),
        "total_comm_mb": round(total_bytes / (1000**2), 3),
        "peak_client_vram_gb": round(peak_vram_gb, 3),
        "robustness_cfg": robustness_cfg or {},
        "preflight": preflight,
        "global_val_metrics": val_sum,
        "global_test_metrics": test_sum,
        "per_client_test_summary": client_agg,
        "per_client_test_details": per_client_summaries,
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
