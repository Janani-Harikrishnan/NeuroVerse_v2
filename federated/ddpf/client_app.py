"""Flower 1.30.0 ClientApp factory for DDPF-Neuro."""

from __future__ import annotations

import gc
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
from flwr.app import ArrayRecord, Context, Message, MetricRecord, RecordDict
from flwr.clientapp import ClientApp
from torch.utils.data import DataLoader

from centralized.training.dataset import BraTSNPZDataset, collate_patch_batch
from federated.ddpf.difficulty import compute_local_difficulty_raw_signals
from federated.ddpf.personalization import run_personalized_finetuning
from federated.ddpf.state import atomic_torch_save, set_fl_seeds
from federated.ddpf.uncertainty import estimate_patch_batch_mc_uncertainty
from federated.models.unet_fl import build_fl_model
from federated.training.local_trainer import build_client_train_loader, run_local_training


def _extract_local_diagnostic_stats(
    model: nn.Module,
    diag_loader: DataLoader,
    device: torch.device,
    max_batches: int = 12,
) -> tuple[float, dict[str, torch.Tensor] | None]:
    """Compute privacy-safe local hard-region complexity & optional bottleneck moments."""
    model = model.to(device)
    model.eval()
    hard_ratios: list[float] = []
    bottleneck_feats: list[torch.Tensor] = []
    captured: list[torch.Tensor] = []

    def _hook(_mod: nn.Module, _inp: Any, out: torch.Tensor) -> None:
        # Global spatial average & std across D,H,W per channel -> [B, C]
        if isinstance(out, torch.Tensor) and out.ndim == 5:
            captured.append(out.detach().float())

    handle = None
    # MONAI UNet bottleneck is typically model.1.submodule.1.submodule.1.submodule.1.submodule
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
            # Hard-region ratio from local ground-truth patches (stays strictly on client):
            # proportion of foreground tumour voxels that are NCR/NET (1) or ET (3) vs Edema (2)
            fg = segs > 0
            fg_cnt = int(torch.count_nonzero(fg).item())
            if fg_cnt > 0:
                hard_cnt = int(torch.count_nonzero((segs == 1) | (segs == 3)).item())
                hard_ratios.append(float(hard_cnt) / float(fg_cnt))
            if handle is not None:
                captured.clear()
                _ = model(imgs)
                if captured:
                    feat = captured[-1]  # [B, C, d, h, w]
                    bottleneck_feats.append(feat.mean(dim=(2, 3, 4)).cpu())

    if handle is not None:
        handle.remove()

    hr = float(np.mean(hard_ratios)) if hard_ratios else 0.5
    moments: dict[str, torch.Tensor] | None = None
    if bottleneck_feats:
        stacked = torch.cat(bottleneck_feats, dim=0)  # [N, C]
        mu = stacked.mean(dim=0)
        std = stacked.std(dim=0, unbiased=False) if stacked.shape[0] > 1 else torch.zeros_like(mu)
        moments = {"mu": mu.float(), "std": std.float()}
    return hr, moments


def build_ddpf_client_app(
    cfg: dict[str, Any],
    scenario_dir: Path,
    run_ckpt_dir: Path,
) -> ClientApp:
    """Create Flower 1.30.0 ClientApp executing local training, MC uncertainty, and personalization."""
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
        # Flower 1.30.0 ArrayRecord.to_torch_state_dict checks sys.modules['torch'].
        import torch

        device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
        partition_id = int(context.node_config["partition-id"])
        cid = f"C{partition_id + 1}"
        server_round = int(msg.content["config"]["server-round"])
        seed = int(cfg["seed"]) + server_round * 100 + partition_id
        set_fl_seeds(seed)

        model = build_fl_model("fedavg", cfg["model"])
        incoming_global_sd = msg.content["arrays"].to_torch_state_dict()
        model.load_state_dict(incoming_global_sd, strict=True)

        client_csv = scenario_dir / f"{cid}.csv"
        train_ds, train_loader = build_client_train_loader(
            client_csv=client_csv,
            preprocessed_train_dir=preproc_dir / "train",
            cfg=cfg,
            seed=seed,
        )

        # Deterministic diagnostic loader over client's local training set (no test leakage)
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

        # Evaluate local MC uncertainty on incoming global model theta^t before local adaptation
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

        hard_ratio, latent_moments = _extract_local_diagnostic_stats(
            model=model,
            diag_loader=diag_loader,
            device=device,
            max_batches=int(unc_cfg.get("diag_max_batches", 10)),
        )

        # 1. Local training for global aggregation
        res = run_local_training(
            model=model,
            algorithm="fedavg",
            client_id=cid,
            server_round=server_round,
            train_loader=train_loader,
            train_ds=train_ds,
            cfg=cfg,
            device=device,
            show_progress=bool(cfg.get("logging", {}).get("show_client_progress", False)),
        )

        raw_signals = compute_local_difficulty_raw_signals(
            avg_task_loss=float(res["metrics"]["train_task_loss"]),
            mc_uncertainty_stats=mc_stats,
            hard_region_ratio=hard_ratio,
        )

        # 2. Controlled personalization branch phi_k anchored to incoming global theta^t
        pers_path = client_states_dir / f"{cid}_personalized.pt"
        prev_pers_sd = (
            torch.load(pers_path, map_location="cpu", weights_only=True)
            if pers_path.exists()
            else None
        )
        pers_model = build_fl_model("fedavg", cfg["model"])
        phi_sd, pers_metrics = run_personalized_finetuning(
            model=pers_model,
            global_anchor_sd=incoming_global_sd,
            prev_personalized_sd=prev_pers_sd,
            train_loader=train_loader,
            cfg=ddpf_cfg_to_pers_cfg(cfg),
            device=device,
            client_id=cid,
            server_round=server_round,
        )
        atomic_torch_save(phi_sd, pers_path)
        atomic_torch_save(phi_sd, client_states_dir / f"{cid}_personalized_r{server_round}.pt")
        atomic_torch_save(res["full_state_dict"], client_states_dir / f"{cid}_latest.pt")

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
                "pers_loss": float(pers_metrics["pers_loss"]),
                "pers_steps": int(pers_metrics["pers_steps"]),
                "pers_seconds": float(pers_metrics["pers_seconds"]),
            }
        )

        reply_dict: dict[str, Any] = {
            "arrays": ArrayRecord(res["upload_state_dict"]),
            "metrics": MetricRecord(metrics_out),
        }
        if bool(div_cfg.get("use_feature_moments", True)) and latent_moments is not None:
            reply_dict["latent_moments"] = ArrayRecord(latent_moments)

        del model, pers_model, train_loader, train_ds, diag_loader, diag_ds, res, phi_sd
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        return Message(content=RecordDict(reply_dict), reply_to=msg)

    return client_app


def ddpf_cfg_to_pers_cfg(cfg: dict[str, Any]) -> dict[str, Any]:
    """Merge top-level seed/training/loss with ddpf.personalization config."""
    return {
        "seed": cfg["seed"],
        "loss": cfg["loss"],
        "training": cfg["training"],
        "personalization": cfg["ddpf"].get("personalization", {}),
    }
