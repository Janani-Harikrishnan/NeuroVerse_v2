"""GPU-accelerated centralized 3D brain tumour segmentation trainer."""

from __future__ import annotations

import csv
import json
import random
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from tqdm import tqdm

from centralized.evaluation.evaluator import evaluate_dataset
from centralized.models.architectures import build_model
from centralized.training.dataset import BraTSNPZDataset, collate_patch_batch
from centralized.training.losses import build_loss


def set_reproducible_seeds(seed: int) -> None:
    """Fix Python, NumPy, and PyTorch/CUDA seeds for deterministic training."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def train_and_evaluate_model(
    cfg: dict[str, Any],
    seed: int,
    run_name: str,
    save_val_preds: bool = False,
) -> dict[str, Any]:
    """Train one centralized model run on GPU, select best by val Dice, and evaluate."""
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU is required for Neuroverse centralized training.")

    device = torch.device("cuda:0")
    torch.cuda.init()
    set_reproducible_seeds(seed)
    torch.cuda.reset_peak_memory_stats(device)

    paths_cfg = cfg["paths"]
    train_cfg = cfg["training"]
    eval_cfg = cfg["evaluation"]

    splits_dir = Path(paths_cfg["splits_dir"])
    preproc_dir = Path(paths_cfg["preprocessed_dir"])
    ckpt_dir = Path(paths_cfg["checkpoint_dir"]) / run_name
    log_dir = Path(paths_cfg["log_dir"]) / run_name
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    log_dir.mkdir(parents=True, exist_ok=True)

    patch_size = tuple(int(x) for x in train_cfg["patch_size"])
    batch_size = int(train_cfg["batch_size"])
    num_workers = int(train_cfg["num_workers"])
    epochs = int(train_cfg["epochs"])
    val_interval = int(train_cfg.get("val_interval", 2))
    early_stop_patience = int(train_cfg.get("early_stop_patience", 5))
    use_amp = bool(train_cfg.get("use_amp", True))
    grad_clip = float(train_cfg.get("grad_clip_norm", 1.0))

    train_ds = BraTSNPZDataset(
        manifest_csv=splits_dir / "train_patients.csv",
        data_dir=preproc_dir / "train",
        mode="train",
        patch_size=patch_size,
        patches_per_load=int(train_cfg.get("patches_per_load", 2)),
        tumor_bias_prob=float(train_cfg.get("tumor_bias_prob", 0.70)),
        augment=True,
        seed=seed,
    )
    val_ds = BraTSNPZDataset(
        manifest_csv=splits_dir / "val_patients.csv",
        data_dir=preproc_dir / "val",
        mode="eval",
        seed=seed,
    )
    test_ds = BraTSNPZDataset(
        manifest_csv=splits_dir / "test_patients.csv",
        data_dir=preproc_dir / "test",
        mode="eval",
        seed=seed,
    )

    train_gen = torch.Generator()
    train_gen.manual_seed(seed)
    train_loader = DataLoader(
        train_ds,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=True,
        persistent_workers=num_workers > 0,
        collate_fn=collate_patch_batch,
        generator=train_gen,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=1,
        shuffle=False,
        num_workers=min(4, num_workers),
        pin_memory=True,
        persistent_workers=num_workers > 0,
    )
    test_loader = DataLoader(
        test_ds,
        batch_size=1,
        shuffle=False,
        num_workers=min(4, num_workers),
        pin_memory=True,
        persistent_workers=num_workers > 0,
    )

    model: nn.Module = build_model(cfg["model"]).to(device)
    param_count = sum(p.numel() for p in model.parameters())
    criterion = build_loss(cfg["loss"]).to(device)

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=float(train_cfg["lr"]),
        weight_decay=float(train_cfg.get("weight_decay", 1e-5)),
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=epochs, eta_min=float(train_cfg.get("min_lr", 1e-6))
    )
    use_bf16 = use_amp and torch.cuda.is_bf16_supported()
    amp_dtype = torch.bfloat16 if use_bf16 else torch.float16
    scaler = torch.amp.GradScaler("cuda", enabled=(use_amp and not use_bf16))

    history_rows: list[dict[str, Any]] = []
    history_csv = log_dir / "training_history.csv"
    best_val_dice = -1.0
    best_epoch = -1
    no_improve_evals = 0
    best_ckpt_path = ckpt_dir / "best_model.pt"
    last_ckpt_path = ckpt_dir / "last_model.pt"

    t_train_start = time.time()
    for epoch in range(1, epochs + 1):
        model.train()
        train_ds.set_epoch(epoch)
        epoch_loss = 0.0
        n_steps = 0
        t_ep = time.time()

        pbar = tqdm(
            train_loader,
            desc=f"[{run_name}] Epoch {epoch}/{epochs}",
            unit="batch",
            dynamic_ncols=True,
        )
        for batch in pbar:
            imgs = batch["image"].to(device, non_blocking=True)
            segs = batch["seg"].to(device, non_blocking=True)

            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_amp):
                logits = model(imgs)
            loss = criterion(logits.float(), segs)

            if not torch.isfinite(loss):
                raise FloatingPointError(f"{run_name} epoch {epoch}: non-finite loss {loss.item()}")

            if scaler.is_enabled():
                scaler.scale(loss).backward()
                if grad_clip > 0.0:
                    scaler.unscale_(optimizer)
                    torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=grad_clip)
                scaler.step(optimizer)
                scaler.update()
            else:
                loss.backward()
                if grad_clip > 0.0:
                    torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=grad_clip)
                optimizer.step()

            loss_val = float(loss.detach().item())
            epoch_loss += loss_val
            n_steps += 1
            pbar.set_postfix(
                loss=f"{epoch_loss / n_steps:.4f}",
                lr=f"{optimizer.param_groups[0]['lr']:.2e}",
                vram_gb=f"{torch.cuda.max_memory_allocated(device) / (1024**3):.2f}",
                refresh=False,
            )

        scheduler.step()
        avg_train_loss = epoch_loss / max(1, n_steps)
        ep_sec = time.time() - t_ep
        peak_vram_gb = torch.cuda.max_memory_allocated(device) / (1024**3)

        row_log: dict[str, Any] = {
            "epoch": epoch,
            "train_loss": round(avg_train_loss, 5),
            "lr": float(optimizer.param_groups[0]["lr"]),
            "epoch_seconds": round(ep_sec, 2),
            "peak_vram_gb": round(peak_vram_gb, 3),
            "val_WT_dice": float("nan"),
            "val_TC_dice": float("nan"),
            "val_ET_dice": float("nan"),
            "val_mean_dice": float("nan"),
        }

        should_val = (epoch % val_interval == 0) or (epoch == epochs)
        if should_val:
            # Skip expensive HD95 during mid-training epoch selection; compute full HD95 on final best eval.
            _, val_summary = evaluate_dataset(
                model=model,
                loader=val_loader,
                device=device,
                roi_size=tuple(int(x) for x in eval_cfg["roi_size"]),
                sw_batch_size=int(eval_cfg["sw_batch_size"]),
                overlap=float(eval_cfg["overlap"]),
                use_amp=use_amp,
                compute_hd=False,
                desc=f"[{run_name}] Val Epoch {epoch}",
            )
            val_mean_dice = float(val_summary["mean_dice_mean"])
            row_log["val_WT_dice"] = val_summary["WT_dice_mean"]
            row_log["val_TC_dice"] = val_summary["TC_dice_mean"]
            row_log["val_ET_dice"] = val_summary["ET_dice_mean"]
            row_log["val_mean_dice"] = val_mean_dice

            if val_mean_dice > best_val_dice:
                best_val_dice = val_mean_dice
                best_epoch = epoch
                no_improve_evals = 0
                torch.save(
                    {
                        "epoch": epoch,
                        "seed": seed,
                        "model_state_dict": model.state_dict(),
                        "optimizer_state_dict": optimizer.state_dict(),
                        "best_val_mean_dice": best_val_dice,
                        "config": cfg,
                    },
                    best_ckpt_path,
                )
            else:
                no_improve_evals += 1

        torch.save(
            {
                "epoch": epoch,
                "seed": seed,
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "best_val_mean_dice": best_val_dice,
                "config": cfg,
            },
            last_ckpt_path,
        )
        history_rows.append(row_log)

        with open(history_csv, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(history_rows[0].keys()))
            writer.writeheader()
            writer.writerows(history_rows)

        if should_val and no_improve_evals >= early_stop_patience:
            print(
                f"[{run_name}] Early stopping triggered at epoch {epoch} "
                f"(best_epoch={best_epoch}, best_val_mean_dice={best_val_dice:.4f})"
            )
            break

    total_train_sec = time.time() - t_train_start

    # Load best checkpoint strictly selected on validation Dice for final Val & held-out Test evaluation.
    ckpt = torch.load(best_ckpt_path, map_location=device, weights_only=False)
    model.load_state_dict(ckpt["model_state_dict"])

    val_pred_dir = (log_dir / "val_predictions") if save_val_preds else None
    val_df, val_full_summary = evaluate_dataset(
        model=model,
        loader=val_loader,
        device=device,
        roi_size=tuple(int(x) for x in eval_cfg["roi_size"]),
        sw_batch_size=int(eval_cfg["sw_batch_size"]),
        overlap=float(eval_cfg["overlap"]),
        use_amp=use_amp,
        compute_hd=True,
        desc=f"[{run_name}] Final Val (Best Ep {best_epoch})",
        save_pred_dir=val_pred_dir,
    )
    val_df.to_csv(log_dir / "val_per_patient_metrics.csv", index=False)

    test_df, test_full_summary = evaluate_dataset(
        model=model,
        loader=test_loader,
        device=device,
        roi_size=tuple(int(x) for x in eval_cfg["roi_size"]),
        sw_batch_size=int(eval_cfg["sw_batch_size"]),
        overlap=float(eval_cfg["overlap"]),
        use_amp=use_amp,
        compute_hd=True,
        desc=f"[{run_name}] Held-Out Test (Best Ep {best_epoch})",
        save_pred_dir=(log_dir / "test_predictions") if save_val_preds else None,
    )
    test_df.to_csv(log_dir / "test_per_patient_metrics.csv", index=False)

    run_summary = {
        "run_name": run_name,
        "architecture": cfg["model"]["name"],
        "parameter_count": int(param_count),
        "seed": seed,
        "device": torch.cuda.get_device_name(device),
        "epochs_completed": len(history_rows),
        "best_epoch": best_epoch,
        "best_val_mean_dice_selection": round(best_val_dice, 4),
        "total_train_seconds": round(total_train_sec, 2),
        "peak_vram_gb": round(torch.cuda.max_memory_allocated(device) / (1024**3), 3),
        "val_metrics": val_full_summary,
        "test_metrics": test_full_summary,
        "best_checkpoint": str(best_ckpt_path),
    }
    with open(log_dir / "run_summary.json", "w", encoding="utf-8") as f:
        json.dump(run_summary, f, indent=2)

    return run_summary
