"""Isolated Phase 8 six-client (C1..C6) manifest-driven Federated Learning runner.

Supports five independently selectable algorithms:
  - fedavg
  - fedprox
  - scaffold   (Corrected Option-II SCAFFOLD with dynamic num_total_clients)
  - ddpf_lite  (FedAvg x Reliability Gate, skipping MC uncertainty & bottleneck hooks)
  - ddpf_v2_r1 (Mean-centered residual uplift v2 R1 + relaxed [0.02, 0.70] simplex + Ditto)

Does NOT modify federated/simulation/runner.py or federated/phase6/.
Does NOT launch any real download or training when imported.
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

import numpy as np
import pandas as pd
import torch
from flwr.app import ArrayRecord, ConfigRecord, Context, Message, MetricRecord, RecordDict
from flwr.clientapp import ClientApp
from flwr.serverapp import Grid, ServerApp
from flwr.simulation import run_simulation
from torch.utils.data import DataLoader
from tqdm import tqdm

from centralized.evaluation.evaluator import evaluate_dataset
from federated.ddpf.difficulty import compute_local_difficulty_raw_signals
from federated.ddpf.personalization import run_personalized_finetuning
from federated.ddpf.state import atomic_torch_save, get_system_telemetry, set_fl_seeds
from federated.ddpf.uncertainty import estimate_patch_batch_mc_uncertainty
from federated.evaluation.fl_evaluator import summarize_per_client_metrics
from federated.models.unet_fl import build_fl_model
from federated.phase6.baselines import run_corrected_scaffold_local_training
from federated.phase6.ddpf_runner import _extract_l2_normalized_diagnostic_stats
from federated.phase8.manifest_dataset import (
    Phase8ManifestDataset,
    collate_patch_batch,
    validate_manifest_dataframe,
)
from federated.phase8.strategy import Phase8DDPFStrategy
from federated.strategies.algorithms import (
    NeuroverseFedAvg,
    NeuroverseFedProx,
    NeuroverseScaffold,
)
from federated.training.local_trainer import run_local_training
from federated.utils.state import get_trainable_param_names

SUPPORTED_PHASE8_ALGORITHMS: tuple[str, ...] = (
    "fedavg",
    "fedprox",
    "scaffold",
    "ddpf_lite",
    "ddpf_v2_r1",
)

CLIENT_MATCHED_ALLOWED_SCENARIOS: tuple[str, ...] = (
    "tumour_burden_skew",
    "region_skew",
    "combined_non_iid",
    "brats_africa_c6",
)


def check_storage_guard(target_dir: Path, min_free_gb: float = 5.0) -> float:
    """Enforce Phase 8 minimum free disk guard and return available GiB."""
    probe = Path(target_dir)
    while not probe.exists() and probe != probe.parent:
        probe = probe.parent
    free_gb = shutil.disk_usage(probe).free / (1024**3)
    if free_gb < float(min_free_gb):
        raise RuntimeError(
            f"Storage guard triggered at {probe}: {free_gb:.2f} GB free < {min_free_gb:.2f} GB required."
        )
    return float(round(free_gb, 3))


def compute_domain_balanced_val_dice(val_brats21_dice: float, val_africa_dice: float) -> float:
    """Compute frozen Track 2 checkpoint selection score: 0.5 * Val_BraTS21 + 0.5 * Val_Africa."""
    return 0.5 * float(val_brats21_dice) + 0.5 * float(val_africa_dice)


def validate_client_matched_eligibility(scenario: str) -> None:
    """Enforce Step F rule: forbid client-matched subsets for quantity_skew / iid."""
    s = scenario.lower().strip()
    if s not in CLIENT_MATCHED_ALLOWED_SCENARIOS:
        raise ValueError(
            f"Client-matched test subsetting is forbidden for '{scenario}' "
            f"(allowed: {CLIENT_MATCHED_ALLOWED_SCENARIOS})."
        )


def verify_phase8_manifests(
    client_manifests: dict[str, Path | pd.DataFrame],
    val_manifests: dict[str, Path | pd.DataFrame],
    test_manifests: dict[str, Path | pd.DataFrame] | None = None,
    expected_clients: tuple[str, ...] = ("C1", "C2", "C3", "C4", "C5", "C6"),
    require_paths_exist: bool = False,
) -> dict[str, Any]:
    """Verify 6-client structure, zero leakage across train/val/test, and valid masks."""
    missing_clients = [c for c in expected_clients if c not in client_manifests]
    if missing_clients:
        raise ValueError(f"Missing expected client manifests: {missing_clients}")

    def _load(src: Path | pd.DataFrame) -> pd.DataFrame:
        df = pd.read_csv(src) if isinstance(src, (str, Path)) else src.copy()
        return validate_manifest_dataframe(df, require_valid_masks=True)

    val_ids: set[str] = set()
    for name, src in val_manifests.items():
        vdf = _load(src)
        if require_paths_exist:
            for p in vdf["npz_path"]:
                if not Path(p).is_file():
                    raise FileNotFoundError(f"Missing val NPZ ({name}): {p}")
        val_ids.update(vdf["patient_id"].tolist())

    test_ids: set[str] = set()
    if test_manifests:
        for name, src in test_manifests.items():
            tdf = _load(src)
            if require_paths_exist:
                for p in tdf["npz_path"]:
                    if not Path(p).is_file():
                        raise FileNotFoundError(f"Missing test NPZ ({name}): {p}")
            overlap_vt = set(tdf["patient_id"]) & val_ids
            if overlap_vt:
                raise AssertionError(f"Val/test overlap in '{name}': {sorted(overlap_vt)[:5]}")
            test_ids.update(tdf["patient_id"].tolist())

    seen_train: set[str] = set()
    client_counts: dict[str, int] = {}
    client_centres: dict[str, dict[str, int]] = {}
    for cid in expected_clients:
        cdf = _load(client_manifests[cid])
        if require_paths_exist:
            for p in cdf["npz_path"]:
                if not Path(p).is_file():
                    raise FileNotFoundError(f"Missing train NPZ ({cid}): {p}")
        ids = set(cdf["patient_id"].tolist())
        if ids & val_ids:
            raise AssertionError(f"Validation leakage in {cid}: {sorted(ids & val_ids)[:5]}")
        if ids & test_ids:
            raise AssertionError(f"Test leakage in {cid}: {sorted(ids & test_ids)[:5]}")
        if ids & seen_train:
            raise AssertionError(f"Cross-client overlap in {cid}: {sorted(ids & seen_train)[:5]}")
        seen_train |= ids
        client_counts[cid] = len(cdf)
        client_centres[cid] = {
            str(k): int(v) for k, v in cdf["centre"].value_counts().to_dict().items()
        }

    return {
        "clients": list(expected_clients),
        "num_clients": len(expected_clients),
        "client_counts": client_counts,
        "client_centres": client_centres,
        "total_train_patients": len(seen_train),
        "total_val_patients": len(val_ids),
        "total_test_patients": len(test_ids),
        "zero_leakage_verified": True,
    }


def _evaluate_manifest(
    model: torch.nn.Module,
    manifest: Path | pd.DataFrame,
    cfg: dict[str, Any],
    device: torch.device,
    compute_hd: bool = True,
    desc: str = "Phase 8 Eval",
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Run sliding-window evaluation on any Phase8ManifestDataset manifest."""
    eval_cfg = cfg["evaluation"]
    ds = Phase8ManifestDataset(
        manifest=manifest,
        mode="eval",
        require_valid_masks=True,
        verify_paths_exist=True,
        seed=int(cfg["seed"]),
    )
    loader = DataLoader(
        ds,
        batch_size=1,
        shuffle=False,
        num_workers=min(4, int(cfg["training"].get("num_workers", 4))),
        pin_memory=(device.type == "cuda"),
        persistent_workers=False,
    )
    model = model.to(device)
    use_amp = bool(cfg["training"].get("use_amp", True)) and device.type == "cuda"
    return evaluate_dataset(
        model=model,
        loader=loader,
        device=device,
        roi_size=tuple(int(x) for x in eval_cfg["roi_size"]),
        sw_batch_size=int(eval_cfg["sw_batch_size"]),
        overlap=float(eval_cfg["overlap"]),
        use_amp=use_amp,
        compute_hd=compute_hd,
        desc=desc,
    )


def _build_client_train_loader_p8(
    client_manifest: Path,
    cfg: dict[str, Any],
    seed: int,
    augment: bool = True,
    tumor_bias_prob: float | None = None,
) -> tuple[Phase8ManifestDataset, DataLoader]:
    train_cfg = cfg["training"]
    bias = float(train_cfg["tumor_bias_prob"]) if tumor_bias_prob is None else float(tumor_bias_prob)
    ds = Phase8ManifestDataset(
        manifest=client_manifest,
        mode="train",
        require_valid_masks=True,
        verify_paths_exist=True,
        patch_size=tuple(int(x) for x in train_cfg["patch_size"]),
        patches_per_load=int(train_cfg["patches_per_load"]),
        tumor_bias_prob=bias,
        augment=augment,
        seed=seed,
    )
    loader = DataLoader(
        ds,
        batch_size=int(train_cfg["batch_size"]),
        shuffle=True,
        num_workers=int(train_cfg.get("num_workers", 4)),
        pin_memory=torch.cuda.is_available(),
        persistent_workers=False,
        collate_fn=collate_patch_batch,
    )
    return ds, loader


def _build_phase8_client_app(
    cfg: dict[str, Any],
    algorithm: str,
    client_manifests: dict[str, Path],
    run_ckpt_dir: Path,
) -> ClientApp:
    algo = algorithm.lower().strip()
    if algo not in SUPPORTED_PHASE8_ALGORITHMS:
        raise ValueError(f"Unsupported Phase 8 algorithm '{algorithm}'")

    client_ids = sorted(client_manifests.keys())
    client_states_dir = run_ckpt_dir / "client_states"
    client_states_dir.mkdir(parents=True, exist_ok=True)
    ddpf_cfg = cfg.get("ddpf", {})
    unc_cfg = ddpf_cfg.get("uncertainty", {})
    diff_cfg = ddpf_cfg.get("difficulty", {})
    div_cfg = ddpf_cfg.get("diversity", {})

    client_app = ClientApp()

    @client_app.train()
    def train(msg: Message, context: Context) -> Message:
        partition_id = int(context.node_config["partition-id"])
        cid = client_ids[partition_id]
        server_round = int(msg.content["config"]["server-round"])
        seed = int(cfg["seed"]) + server_round * 100 + partition_id
        set_fl_seeds(seed)
        device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

        model = build_fl_model("fedavg", cfg["model"])
        incoming_global_sd = msg.content["arrays"].to_torch_state_dict()
        model.load_state_dict(incoming_global_sd, strict=True)

        train_ds, train_loader = _build_client_train_loader_p8(
            client_manifest=client_manifests[cid],
            cfg=cfg,
            seed=seed,
        )

        reply_dict: dict[str, Any] = {}
        if algo == "scaffold":
            c_server_sd = msg.content["c_server"].to_torch_state_dict()
            c_local_path = client_states_dir / f"{cid}_c_local.pt"
            if c_local_path.exists():
                c_local_sd = torch.load(c_local_path, map_location="cpu", weights_only=True)
            else:
                trainable = get_trainable_param_names(model)
                c_local_sd = {k: torch.zeros_like(incoming_global_sd[k], dtype=torch.float32) for k in trainable}
            res = run_corrected_scaffold_local_training(
                model=model,
                client_id=cid,
                server_round=server_round,
                train_loader=train_loader,
                train_ds=train_ds,
                cfg=cfg,
                device=device,
                c_server=c_server_sd,
                c_local=c_local_sd,
                show_progress=False,
            )
            atomic_torch_save(res["c_local_new"], c_local_path)
            delta_c_arr = OrderedDict((k, v.detach().cpu()) for k, v in res["delta_c"].items())
            reply_dict["delta_c"] = ArrayRecord(delta_c_arr)
            metrics_out = dict(res["metrics"])
        elif algo in ("ddpf_lite", "ddpf_v2_r1"):
            need_diff = (algo == "ddpf_v2_r1") and bool(diff_cfg.get("enabled", True))
            need_div = (algo == "ddpf_v2_r1") and bool(div_cfg.get("enabled", True))
            need_mc = need_diff and bool(unc_cfg.get("enabled", True)) and bool(diff_cfg.get("use_mc_uncertainty", True))
            need_moments = need_div and bool(div_cfg.get("use_feature_moments", True))

            mc_stats: dict[str, float] | None = None
            hard_ratio = 0.5
            latent_moments: dict[str, torch.Tensor] | None = None
            if need_diff or need_div:
                diag_ds, diag_loader = _build_client_train_loader_p8(
                    client_manifest=client_manifests[cid],
                    cfg=cfg,
                    seed=int(cfg["seed"]) + 500 + partition_id,
                    augment=False,
                    tumor_bias_prob=0.80,
                )
                diag_ds.set_epoch(server_round)
                if need_mc:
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
                if need_moments or need_diff:
                    hard_ratio, latent_moments = _extract_l2_normalized_diagnostic_stats(
                        model=model,
                        diag_loader=diag_loader,
                        device=device,
                        max_batches=int(unc_cfg.get("diag_max_batches", 10)),
                    )
                del diag_ds, diag_loader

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
            raw_sig = compute_local_difficulty_raw_signals(
                avg_task_loss=float(res["metrics"]["train_task_loss"]),
                mc_uncertainty_stats=mc_stats,
                hard_region_ratio=hard_ratio,
            )
            metrics_out = dict(res["metrics"])
            metrics_out.update(
                {
                    "raw_mc_uncertainty": raw_sig["raw_mc_uncertainty"],
                    "raw_mc_mi": raw_sig["raw_mc_mi"],
                    "mc_seconds": float(mc_stats.get("mc_seconds", 0.0)) if mc_stats else 0.0,
                    "raw_hard_region_complexity": raw_sig["raw_hard_region_complexity"],
                }
            )
            if need_moments and latent_moments is not None:
                reply_dict["latent_moments"] = ArrayRecord(latent_moments)
        else:
            # Pure fedavg or fedprox
            res = run_local_training(
                model=model,
                algorithm=algo,
                client_id=cid,
                server_round=server_round,
                train_loader=train_loader,
                train_ds=train_ds,
                cfg=cfg,
                device=device,
                show_progress=False,
            )
            metrics_out = dict(res["metrics"])

        metrics_out["client_num"] = int(cid.lstrip("C"))
        atomic_torch_save(res["upload_state_dict"], client_states_dir / f"{cid}_latest.pt")
        reply_dict["arrays"] = ArrayRecord(res["upload_state_dict"])
        reply_dict["metrics"] = MetricRecord(metrics_out)

        del model, train_loader, train_ds, res
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        return Message(content=RecordDict(reply_dict), reply_to=msg)

    return client_app


def _build_phase8_server_app(
    cfg: dict[str, Any],
    algorithm: str,
    scenario: str,
    client_ids: list[str],
    val_manifests: dict[str, Path],
    run_ckpt_dir: Path,
    run_log_dir: Path,
) -> ServerApp:
    algo = algorithm.lower().strip()
    fl_cfg = cfg["federated"]
    train_cfg = cfg["training"]
    num_clients = len(client_ids)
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
        init_sd = model_template.state_dict()
        initial_arrays = ArrayRecord(init_sd)

        if algo == "fedavg":
            strategy: Any = NeuroverseFedAvg(
                fraction_train=fraction_train,
                fraction_evaluate=0.0,
                min_train_nodes=min_train_nodes,
                min_evaluate_nodes=0,
                min_available_nodes=num_clients,
            )
        elif algo == "fedprox":
            strategy = NeuroverseFedProx(
                proximal_mu=float(train_cfg["proximal_mu"]),
                fraction_train=fraction_train,
                fraction_evaluate=0.0,
                min_train_nodes=min_train_nodes,
                min_evaluate_nodes=0,
                min_available_nodes=num_clients,
            )
        elif algo == "scaffold":
            trainable = get_trainable_param_names(model_template)
            init_c = {k: torch.zeros_like(init_sd[k], dtype=torch.float32) for k in trainable}
            strategy = NeuroverseScaffold(
                initial_c_server=init_c,
                num_total_clients=num_clients,
                fraction_train=fraction_train,
                fraction_evaluate=0.0,
                min_train_nodes=min_train_nodes,
                min_evaluate_nodes=0,
                min_available_nodes=num_clients,
            )
        else:
            strategy = Phase8DDPFStrategy(
                initial_global_sd=init_sd,
                mode=algo,
                ddpf_cfg=cfg.get("ddpf", {}),
                fraction_train=fraction_train,
                fraction_evaluate=0.0,
                min_train_nodes=min_train_nodes,
                min_evaluate_nodes=0,
                min_available_nodes=num_clients,
            )

        best_val_macro = -1.0
        best_round = -1
        history_rows: list[dict[str, Any]] = []
        diag_rows_all: list[dict[str, Any]] = []
        best_ckpt_path = run_ckpt_dir / "best_model.pt"
        history_csv = run_log_dir / "round_history.csv"
        diag_csv = run_log_dir / "client_round_diagnostics.csv"

        round_pbar = tqdm(
            total=num_rounds,
            desc=f"[P8 {algo} | {scenario} | {num_clients}C | s{cfg['seed']} | {device}]",
            unit="rnd",
            dynamic_ncols=True,
        )

        def _evaluate_fn(server_round: int, arrays: ArrayRecord) -> MetricRecord | None:
            nonlocal best_val_macro, best_round
            if server_round == 0:
                return None
            should_val = (server_round % val_interval == 0) or (server_round == num_rounds)
            sd_cpu = arrays.to_torch_state_dict()
            val_b21 = float("nan")
            val_afr = float("nan")
            val_macro = float("nan")

            if should_val:
                em = build_fl_model("fedavg", cfg["model"])
                em.load_state_dict(sd_cpu, strict=True)
                _, b21_sum = _evaluate_manifest(
                    em, val_manifests["brats2021"], cfg, device, compute_hd=False,
                    desc=f"[R{server_round}/{num_rounds} Val BraTS21]",
                )
                _, afr_sum = _evaluate_manifest(
                    em, val_manifests["brats_africa"], cfg, device, compute_hd=False,
                    desc=f"[R{server_round}/{num_rounds} Val Africa]",
                )
                del em
                gc.collect()
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()

                val_b21 = float(b21_sum["mean_dice_mean"])
                val_afr = float(afr_sum["mean_dice_mean"])
                val_macro = compute_domain_balanced_val_dice(val_b21, val_afr)

                if val_macro > best_val_macro:
                    best_val_macro = val_macro
                    best_round = int(server_round)
                    atomic_torch_save(
                        {
                            "round": server_round,
                            "algorithm": algo,
                            "scenario": scenario,
                            "model_state_dict": sd_cpu,
                            "best_val_macro_dice": best_val_macro,
                            "val_brats21_mean_dice": val_b21,
                            "val_africa_mean_dice": val_afr,
                            "config": cfg,
                        },
                        best_ckpt_path,
                    )

            comm = strategy.round_comm_bytes.get(server_round, {"down_bytes": 0, "up_bytes": 0})
            total_bytes = int(comm["down_bytes"] + comm["up_bytes"])
            telem = get_system_telemetry()

            if hasattr(strategy, "round_client_diagnostics"):
                for drow in strategy.round_client_diagnostics.get(server_round, []):
                    diag_rows_all.append(dict(drow))
                if diag_rows_all:
                    with open(diag_csv, "w", newline="", encoding="utf-8") as f:
                        writer = csv.DictWriter(f, fieldnames=list(diag_rows_all[0].keys()))
                        writer.writeheader()
                        writer.writerows(diag_rows_all)

            row = {
                "round": int(server_round),
                "train_seconds": strategy.round_train_seconds.get(server_round, 0.0),
                "comm_bytes": total_bytes,
                "comm_mib": round(total_bytes / (1024**2), 3),
                "comm_mb": round(total_bytes / (1000**2), 3),
                "disk_free_gb": telem["disk_free_gb"],
                "val_brats21_mean_dice": val_b21,
                "val_africa_mean_dice": val_afr,
                "val_macro_mean_dice": val_macro,
            }
            history_rows.append(row)
            with open(history_csv, "w", newline="", encoding="utf-8") as f:
                writer = csv.DictWriter(f, fieldnames=list(row.keys()))
                writer.writeheader()
                writer.writerows(history_rows)

            round_pbar.update(1)
            round_pbar.set_postfix(
                macro=f"{val_macro:.4f}" if should_val else "skip",
                best=f"{best_val_macro:.4f}@R{best_round}" if best_round > 0 else "n/a",
                refresh=False,
            )
            return MetricRecord({"val_macro_mean_dice": float(val_macro)})

        strategy.start(
            grid=grid,
            initial_arrays=initial_arrays,
            num_rounds=num_rounds,
            timeout=7200,
            train_config=ConfigRecord(
                {"local-epochs": int(train_cfg["local_epochs"]), "lr": float(train_cfg["lr"])}
            ),
            evaluate_fn=_evaluate_fn,
        )
        round_pbar.close()

    return server_app


def run_phase8_experiment(
    cfg: dict[str, Any],
    algorithm: str,
    scenario: str,
    client_manifests: dict[str, Path],
    val_manifests: dict[str, Path],
    test_manifests: dict[str, Path],
    run_name: str | None = None,
    force: bool = False,
) -> dict[str, Any]:
    """Execute one complete isolated Phase 8 six-client FL run (post-Step 0)."""
    algo = algorithm.lower().strip()
    if algo not in SUPPORTED_PHASE8_ALGORITHMS:
        raise ValueError(f"Unsupported Phase 8 algorithm '{algorithm}'")

    rname = run_name or f"phase8_{algo}_{scenario}_seed{cfg['seed']}"
    ckpt_root = Path(cfg["paths"]["checkpoint_dir"]) / rname
    log_root = Path(cfg["paths"]["log_dir"]) / rname
    summary_path = log_root / "run_summary.json"
    if summary_path.exists() and not force:
        with open(summary_path, "r", encoding="utf-8") as f:
            return json.load(f)

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU required for Phase 8 training.")
    free_gb = check_storage_guard(
        ckpt_root.parent,
        min_free_gb=float(cfg.get("storage", {}).get("min_free_gb", 5.0)),
    )
    expected_clients = tuple(sorted(client_manifests.keys()))
    preflight = verify_phase8_manifests(
        client_manifests=client_manifests,
        val_manifests=val_manifests,
        test_manifests=test_manifests,
        expected_clients=expected_clients,
        require_paths_exist=True,
    )
    preflight["disk_free_gb"] = free_gb

    ckpt_root.mkdir(parents=True, exist_ok=True)
    log_root.mkdir(parents=True, exist_ok=True)

    capp = _build_phase8_client_app(cfg, algo, client_manifests, ckpt_root)
    sapp = _build_phase8_server_app(
        cfg, algo, scenario, list(expected_clients), val_manifests, ckpt_root, log_root
    )

    t0 = time.time()
    run_simulation(
        server_app=sapp,
        client_app=capp,
        num_supernodes=len(expected_clients),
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

    device = torch.device("cuda:0")
    best_ckpt = torch.load(ckpt_root / "best_model.pt", map_location="cpu", weights_only=False)
    global_best_sd = best_ckpt["model_state_dict"]
    m_global = build_fl_model("fedavg", cfg["model"])
    m_global.load_state_dict(global_best_sd, strict=True)

    test_results: dict[str, Any] = {}
    for tname, tmanifest in sorted(test_manifests.items()):
        tdf, tsum = _evaluate_manifest(
            m_global, tmanifest, cfg, device, compute_hd=True, desc=f"[{rname}] Test {tname}"
        )
        tdf.to_csv(log_root / f"global_test_{tname}_per_patient.csv", index=False)
        test_results[tname] = tsum
    del m_global
    gc.collect()
    torch.cuda.empty_cache()

    pers_cfg = cfg.get("ddpf", {}).get("personalization", {})
    pers_enabled = algo in ("ddpf_lite", "ddpf_v2_r1") and bool(pers_cfg.get("enabled", True))
    pers_summaries: dict[str, dict[str, Any]] = {}
    if pers_enabled and "brats_africa" in test_manifests:
        pers_wrap_cfg = {
            "seed": cfg["seed"],
            "loss": cfg["loss"],
            "training": cfg["training"],
            "personalization": pers_cfg,
        }
        best_cdir = ckpt_root / "best_client_states"
        best_cdir.mkdir(parents=True, exist_ok=True)
        for cid in expected_clients:
            _, c_loader = _build_client_train_loader_p8(
                client_manifest=client_manifests[cid],
                cfg=cfg,
                seed=int(cfg["seed"]) + 700 + int(cid.lstrip("C")),
            )
            pm = build_fl_model("fedavg", cfg["model"])
            phi_sd, _ = run_personalized_finetuning(
                model=pm,
                global_anchor_sd=global_best_sd,
                prev_personalized_sd=None,
                train_loader=c_loader,
                cfg=pers_wrap_cfg,
                device=device,
                client_id=cid,
                server_round=int(best_ckpt["round"]),
            )
            atomic_torch_save(phi_sd, best_cdir / f"{cid}_personalized.pt")
            if cid == "C6":
                pm.load_state_dict(phi_sd, strict=True)
                _, afr_p_sum = _evaluate_manifest(
                    pm, test_manifests["brats_africa"], cfg, device, compute_hd=True,
                    desc=f"[{rname}] C6 Personalized Africa Test",
                )
                pers_summaries["C6_africa"] = afr_p_sum
            del pm, c_loader
            gc.collect()
            torch.cuda.empty_cache()

    out = {
        "run_name": rname,
        "algorithm": algo,
        "scenario": scenario,
        "seed": int(cfg["seed"]),
        "best_round": int(best_ckpt["round"]),
        "best_val_macro_dice": float(best_ckpt["best_val_macro_dice"]),
        "simulation_wall_seconds": round(sim_sec, 2),
        "preflight": preflight,
        "global_test_results": test_results,
        "personalized_results": pers_summaries,
    }
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    return out
