"""Local GPU client training routines for FedAvg, FedProx, SCAFFOLD, and FedBN."""

from __future__ import annotations

import time
from collections import OrderedDict
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from tqdm import tqdm

from centralized.training.dataset import BraTSNPZDataset, collate_patch_batch
from centralized.training.losses import build_loss
from federated.utils.state import (
    get_bn_parameter_keys,
    get_trainable_param_names,
    merge_fedbn_state_dict,
    set_fl_seeds,
    split_fedbn_state_dict,
)


def compute_proximal_term(
    model: nn.Module, global_params: dict[str, torch.Tensor]
) -> torch.Tensor:
    """Compute (1/2) * sum_p ||p - p_global||_2^2 in float32 across trainable params."""
    prox = torch.zeros((), dtype=torch.float32, device=next(model.parameters()).device)
    for name, param in model.named_parameters():
        if param.requires_grad:
            diff = param.float() - global_params[name]
            prox = prox + torch.sum(diff * diff)
    return 0.5 * prox


def run_local_training(
    model: nn.Module,
    algorithm: str,
    client_id: str,
    server_round: int,
    train_loader: DataLoader,
    train_ds: BraTSNPZDataset | None,
    cfg: dict[str, Any],
    device: torch.device,
    c_server: dict[str, torch.Tensor] | None = None,
    c_local: dict[str, torch.Tensor] | None = None,
    bn_local_sd: dict[str, torch.Tensor] | None = None,
    show_progress: bool = True,
) -> dict[str, Any]:
    """Execute local epochs for one client under FedAvg, FedProx, SCAFFOLD, or FedBN."""
    algo = algorithm.lower()
    train_cfg = cfg["training"]
    local_epochs = int(train_cfg["local_epochs"])
    lr = float(train_cfg["lr"])
    weight_decay = float(train_cfg.get("weight_decay", 1e-5))
    grad_clip = float(train_cfg.get("grad_clip_norm", 1.0))
    use_amp = bool(train_cfg.get("use_amp", True)) and device.type == "cuda"
    proximal_mu = float(train_cfg.get("proximal_mu", 0.0))

    seed = int(cfg["seed"]) + server_round * 100 + int(client_id.lstrip("C"))
    set_fl_seeds(seed)

    if device.type == "cuda":
        torch.cuda.init()
        torch.cuda.reset_peak_memory_stats(device)

    # For FedBN, inject client-specific local BatchNorm state before local training.
    bn_keys = get_bn_parameter_keys(model) if algo == "fedbn" else []
    if algo == "fedbn" and bn_local_sd is not None:
        current_non_bn, _ = split_fedbn_state_dict(model.state_dict(), bn_keys)
        merged = merge_fedbn_state_dict(current_non_bn, bn_local_sd)
        model.load_state_dict(merged, strict=True)

    model = model.to(device)
    criterion = build_loss(cfg["loss"]).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)

    use_bf16 = use_amp and torch.cuda.is_bf16_supported()
    amp_dtype = torch.bfloat16 if use_bf16 else torch.float16
    scaler = torch.amp.GradScaler("cuda", enabled=(use_amp and not use_bf16))

    # Prepare FedProx global parameter snapshot in float32 on device.
    global_params_gpu: dict[str, torch.Tensor] = {}
    if algo == "fedprox":
        for name, param in model.named_parameters():
            if param.requires_grad:
                global_params_gpu[name] = param.detach().float().clone().to(device)

    # Prepare SCAFFOLD control variates on device + gradient accumulator on CPU.
    trainable_names = get_trainable_param_names(model)
    c_server_gpu: dict[str, torch.Tensor] = {}
    c_local_gpu: dict[str, torch.Tensor] = {}
    grad_sum_cpu: dict[str, torch.Tensor] = {}
    if algo == "scaffold":
        if c_server is None or c_local is None:
            raise ValueError("SCAFFOLD requires c_server and c_local control variates.")
        for name in trainable_names:
            c_server_gpu[name] = c_server[name].to(device=device, dtype=torch.float32)
            c_local_gpu[name] = c_local[name].to(device=device, dtype=torch.float32)
            grad_sum_cpu[name] = torch.zeros_like(c_local[name], dtype=torch.float32, device="cpu")

    t0 = time.time()
    total_task_loss = 0.0
    total_obj_loss = 0.0
    total_prox_loss = 0.0
    total_steps = 0

    model.train()
    for ep in range(1, local_epochs + 1):
        if train_ds is not None:
            train_ds.set_epoch(server_round * 100 + ep)

        iterator = (
            tqdm(
                train_loader,
                desc=f"[R{server_round} {algo.upper()} {client_id} Ep {ep}/{local_epochs}]",
                unit="batch",
                leave=False,
                dynamic_ncols=True,
            )
            if show_progress
            else train_loader
        )

        for batch in iterator:
            imgs = batch["image"].to(device, non_blocking=True)
            segs = batch["seg"].to(device, non_blocking=True)

            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_amp):
                logits = model(imgs)
            task_loss = criterion(logits.float(), segs)

            if algo == "fedprox" and proximal_mu > 0.0:
                prox_term = compute_proximal_term(model, global_params_gpu)
                loss = task_loss + proximal_mu * prox_term
                prox_val = float((proximal_mu * prox_term).detach().item())
            else:
                loss = task_loss
                prox_val = 0.0

            if not torch.isfinite(loss):
                raise FloatingPointError(
                    f"{algo} {client_id} R{server_round} ep{ep}: non-finite loss {loss.item()}"
                )

            if scaler.is_enabled():
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
            else:
                loss.backward()

            if algo == "scaffold":
                for name, param in model.named_parameters():
                    if param.requires_grad and param.grad is not None:
                        grad_sum_cpu[name].add_(param.grad.detach().float().cpu())
                        param.grad.data.add_(
                            (c_server_gpu[name] - c_local_gpu[name]).to(param.grad.dtype)
                        )

            if grad_clip > 0.0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=grad_clip)

            if scaler.is_enabled():
                scaler.step(optimizer)
                scaler.update()
            else:
                optimizer.step()

            total_task_loss += float(task_loss.detach().item())
            total_obj_loss += float(loss.detach().item())
            total_prox_loss += prox_val
            total_steps += 1

            if show_progress and isinstance(iterator, tqdm):
                iterator.set_postfix(loss=f"{total_obj_loss / total_steps:.4f}", refresh=False)

    elapsed_sec = time.time() - t0
    peak_vram_gb = (
        torch.cuda.max_memory_allocated(device) / (1024**3) if device.type == "cuda" else 0.0
    )

    full_sd_cpu: OrderedDict[str, torch.Tensor] = OrderedDict(
        (k, v.detach().cpu().clone()) for k, v in model.state_dict().items()
    )

    # Package algorithm-specific return payloads
    new_c_local: dict[str, torch.Tensor] | None = None
    delta_c: dict[str, torch.Tensor] | None = None
    updated_bn_sd: OrderedDict[str, torch.Tensor] | None = None
    upload_sd: OrderedDict[str, torch.Tensor]

    if algo == "fedbn":
        non_bn_sd, updated_bn_sd = split_fedbn_state_dict(full_sd_cpu, bn_keys)
        upload_sd = non_bn_sd
    else:
        upload_sd = full_sd_cpu

    if algo == "scaffold":
        assert c_local is not None
        new_c_local = {}
        delta_c = {}
        denom = float(max(1, total_steps))
        for name in trainable_names:
            c_new = grad_sum_cpu[name] / denom
            new_c_local[name] = c_new
            delta_c[name] = c_new - c_local[name].cpu()

    num_examples = len(train_ds) if train_ds is not None else total_steps
    metrics = {
        "num-examples": int(num_examples),
        "num_steps": int(total_steps),
        "train_task_loss": round(total_task_loss / max(1, total_steps), 6),
        "train_total_loss": round(total_obj_loss / max(1, total_steps), 6),
        "train_prox_loss": round(total_prox_loss / max(1, total_steps), 6),
        "train_seconds": round(elapsed_sec, 3),
        "peak_vram_gb": round(peak_vram_gb, 4),
    }

    return {
        "upload_state_dict": upload_sd,
        "full_state_dict": full_sd_cpu,
        "bn_state_dict": updated_bn_sd,
        "c_local_new": new_c_local,
        "delta_c": delta_c,
        "metrics": metrics,
    }


def build_client_train_loader(
    client_csv: Path,
    preprocessed_train_dir: Path,
    cfg: dict[str, Any],
    seed: int,
) -> tuple[BraTSNPZDataset, DataLoader]:
    """Create deterministic training DataLoader restricted strictly to one client's CSV."""
    train_cfg = cfg["training"]
    ds = BraTSNPZDataset(
        manifest_csv=client_csv,
        data_dir=preprocessed_train_dir,
        mode="train",
        patch_size=tuple(int(x) for x in train_cfg["patch_size"]),
        patches_per_load=int(train_cfg.get("patches_per_load", 2)),
        tumor_bias_prob=float(train_cfg.get("tumor_bias_prob", 0.70)),
        augment=True,
        seed=seed,
    )
    gen = torch.Generator()
    gen.manual_seed(seed)
    num_workers = int(train_cfg.get("num_workers", 4))
    loader = DataLoader(
        ds,
        batch_size=int(train_cfg.get("batch_size", 1)),
        shuffle=True,
        num_workers=num_workers,
        pin_memory=True,
        persistent_workers=False,  # clean worker teardown between Ray sequential client turns
        collate_fn=collate_patch_batch,
        generator=gen,
    )
    return ds, loader
