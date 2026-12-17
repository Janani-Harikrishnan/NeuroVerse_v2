"""Stage 5: Controlled Local Fine-Tuning Personalization for DDPF-Neuro.

Single clean personalization mechanism on the shared InstanceNorm3d 3D U-Net backbone:
  - Shared parameters (theta): all 12,872,425 parameters (63 keys) trained & aggregated globally.
  - Local personalized parameters (phi_k): client-local copy retained strictly on client k
    (never transmitted; 0 extra communication bytes).
  - Controlled update rule after receiving new global model theta^{t}:
      1. Warm-blend initialization toward global consensus:
         phi_k <- (1 - gamma_sync) * phi_k + gamma_sync * theta^{t}  (or theta^{t} on round 1)
      2. Controlled local fine-tuning for `pers_steps` mini-batches minimizing:
         L_k(phi_k) + (mu_pers / 2) * ||phi_k - theta^{t}||_2^2
         so client k adapts to its local brain tumour distribution without forgetting global features.
"""

from __future__ import annotations

import time
from collections import OrderedDict
from typing import Any

import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from centralized.training.losses import build_loss
from federated.ddpf.state import set_fl_seeds
from federated.training.local_trainer import compute_proximal_term


def synchronize_personalized_state(
    global_sd: dict[str, torch.Tensor],
    prev_personalized_sd: dict[str, torch.Tensor] | None,
    blend_gamma: float = 0.5,
) -> OrderedDict[str, torch.Tensor]:
    """Blend client's previous personalized state with the latest global consensus."""
    if prev_personalized_sd is None:
        return OrderedDict((k, v.detach().cpu().clone()) for k, v in global_sd.items())
    gamma = float(min(1.0, max(0.0, blend_gamma)))
    blended: OrderedDict[str, torch.Tensor] = OrderedDict()
    for k, g_v in global_sd.items():
        if g_v.is_floating_point() and k in prev_personalized_sd:
            p_v = prev_personalized_sd[k].detach().cpu().float()
            mixed = (1.0 - gamma) * p_v + gamma * g_v.detach().cpu().float()
            blended[k] = mixed.to(dtype=g_v.dtype)
        else:
            blended[k] = g_v.detach().cpu().clone()
    return blended


def run_personalized_finetuning(
    model: nn.Module,
    global_anchor_sd: dict[str, torch.Tensor],
    prev_personalized_sd: dict[str, torch.Tensor] | None,
    train_loader: DataLoader,
    cfg: dict[str, Any],
    device: torch.device,
    client_id: str,
    server_round: int,
) -> tuple[OrderedDict[str, torch.Tensor], dict[str, float]]:
    """Run controlled proximal local fine-tuning starting from synchronized phi_k."""
    pers_cfg = cfg.get("personalization", {})
    if not bool(pers_cfg.get("enabled", True)):
        sd = OrderedDict((k, v.detach().cpu().clone()) for k, v in global_anchor_sd.items())
        return sd, {"pers_loss": 0.0, "pers_steps": 0, "pers_seconds": 0.0}

    pers_steps = int(pers_cfg.get("local_steps", 15))
    pers_lr = float(pers_cfg.get("lr", 2.5e-4))
    mu_pers = float(pers_cfg.get("proximal_mu", 0.05))
    blend_gamma = float(pers_cfg.get("blend_gamma", 0.5))
    grad_clip = float(cfg["training"].get("grad_clip_norm", 1.0))
    use_amp = bool(cfg["training"].get("use_amp", True)) and device.type == "cuda"

    seed = int(cfg["seed"]) + server_round * 1000 + int(client_id.lstrip("C")) + 77
    set_fl_seeds(seed)

    init_phi = synchronize_personalized_state(
        global_sd=global_anchor_sd,
        prev_personalized_sd=prev_personalized_sd,
        blend_gamma=blend_gamma,
    )
    model.load_state_dict(init_phi, strict=True)
    model = model.to(device)

    anchor_params: dict[str, torch.Tensor] = {}
    for name, param in model.named_parameters():
        if param.requires_grad:
            anchor_params[name] = global_anchor_sd[name].detach().float().to(device)

    criterion = build_loss(cfg["loss"]).to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=pers_lr,
        weight_decay=float(cfg["training"].get("weight_decay", 1e-5)),
    )
    use_bf16 = use_amp and torch.cuda.is_bf16_supported()
    amp_dtype = torch.bfloat16 if use_bf16 else torch.float16
    scaler = torch.amp.GradScaler("cuda", enabled=(use_amp and not use_bf16))

    model.train()
    t0 = time.time()
    loss_acc = 0.0
    steps_done = 0

    for batch in train_loader:
        if steps_done >= pers_steps:
            break
        imgs = batch["image"].to(device, non_blocking=True)
        segs = batch["seg"].to(device, non_blocking=True)

        optimizer.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_amp):
            logits = model(imgs)
        task_loss = criterion(logits.float(), segs)
        if mu_pers > 0.0:
            prox = compute_proximal_term(model, anchor_params)
            loss = task_loss + mu_pers * prox
        else:
            loss = task_loss

        if not torch.isfinite(loss):
            raise FloatingPointError(
                f"DDPF personalization {client_id} R{server_round}: non-finite loss {loss.item()}"
            )

        if scaler.is_enabled():
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
        else:
            loss.backward()

        if grad_clip > 0.0:
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=grad_clip)

        if scaler.is_enabled():
            scaler.step(optimizer)
            scaler.update()
        else:
            optimizer.step()

        loss_acc += float(loss.detach().item())
        steps_done += 1

    elapsed = time.time() - t0
    phi_out = OrderedDict((k, v.detach().cpu().clone()) for k, v in model.state_dict().items())
    return phi_out, {
        "pers_loss": round(loss_acc / max(1, steps_done), 6),
        "pers_steps": int(steps_done),
        "pers_seconds": round(elapsed, 3),
    }
