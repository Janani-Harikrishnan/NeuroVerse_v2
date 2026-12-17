"""Component D: Reliability-gated Difficulty- and Diversity-Aware Aggregation for DDPF-Neuro.

Aggregation formulation:
  Given valid reliable clients V^t (where R_k^t >= tau_rel and is_valid=True):
    1. Sample-count prior:   p_k = n_k / sum_{j in V^t} n_j
    2. Difficulty share:     d_hat_k = (D_k^t + eps0) / sum_{j in V^t} (D_j^t + eps0)
    3. Diversity share:      psi_hat_k = (Psi_k^t + eps0) / sum_{j in V^t} (Psi_j^t + eps0)
    4. Reliability gate:     g(R_k^t) = clip((R_k^t - tau_rel) / (1 - tau_rel), 0, 1)
    5. Additive mixture:     m_k^t = g(R_k^t) * [(1 - alpha_D - alpha_Psi) * p_k
                                                 + alpha_D * d_hat_k
                                                 + alpha_Psi * psi_hat_k]
    6. Simplex projection:   w^t = project_bounded_simplex(m^t / sum(m^t), w_min, w_max)
    7. Global server step:   theta^{t+1} = theta^t + eta_g * sum_{k in V^t} w_k^t * Delta_k^t

Notice why this formulation separates difficulty from reliability cleanly:
  - Difficulty (d_hat_k) and Diversity (psi_hat_k) combine ADDITIVELY with p_k, never
    multiplied together, so neither rare-case difficult clients nor unique clients collapse.
  - Reliability g(R_k^t) gates solely on numerical stability and update alignment,
    never penalizing high training difficulty.
"""

from __future__ import annotations

from collections import OrderedDict
from typing import Any

import numpy as np
import torch

from federated.ddpf.state import project_bounded_simplex

_EPS = 1e-12


def compute_ddpf_weights(
    client_ids: list[str],
    num_examples: dict[str, int],
    difficulty_scores: dict[str, float],
    reliability_info: dict[str, dict[str, float | bool]],
    diversity_scores: dict[str, float],
    agg_cfg: dict[str, Any] | None = None,
) -> dict[str, dict[str, float]]:
    """Compute final normalized DDPF-Neuro aggregation weights w_k^t per client."""
    cfg = agg_cfg or {}
    cids = sorted(client_ids)
    n = len(cids)
    if n == 0:
        return {}

    use_diff = bool(cfg.get("use_difficulty", True))
    use_rel = bool(cfg.get("use_reliability", True))
    use_div = bool(cfg.get("use_diversity", True))

    alpha_d = float(cfg.get("alpha_difficulty", 0.25)) if use_diff else 0.0
    alpha_psi = float(cfg.get("alpha_diversity", 0.20)) if use_div else 0.0
    if alpha_d + alpha_psi > 0.90:
        scale = 0.90 / (alpha_d + alpha_psi)
        alpha_d *= scale
        alpha_psi *= scale
    alpha_n = max(0.0, 1.0 - alpha_d - alpha_psi)

    tau_rel = float(cfg.get("reliability_threshold", 0.25))
    w_min = float(cfg.get("min_client_weight", 0.05))
    w_max = float(cfg.get("max_client_weight", 0.45))
    eps0 = float(cfg.get("share_smoothing", 0.05))

    # Numerically valid clients
    valid_mask = np.array(
        [bool(reliability_info.get(c, {}).get("is_valid", False)) and int(num_examples.get(c, 0)) > 0 for c in cids],
        dtype=bool,
    )
    if not np.any(valid_mask):
        return {c: {"weight": 0.0, "gate": 0.0, "sample_prior": 0.0} for c in cids}

    r_vals = np.array(
        [float(reliability_info.get(c, {}).get("reliability_score", 1.0 if valid_mask[i] else 0.0)) for i, c in enumerate(cids)],
        dtype=np.float64,
    )
    if use_rel:
        gates = np.where(
            valid_mask,
            np.clip((r_vals - tau_rel) / max(_EPS, 1.0 - tau_rel), 0.0, 1.0),
            0.0,
        )
        reliable_mask = valid_mask & (gates > 0.0)
        # Fallback if strict threshold rejected every valid client: retain valid clients uniformly by gate=1
        if not np.any(reliable_mask):
            reliable_mask = valid_mask.copy()
            gates = np.where(valid_mask, 1.0, 0.0)
    else:
        reliable_mask = valid_mask.copy()
        gates = np.where(valid_mask, 1.0, 0.0)

    active_idx = np.where(reliable_mask)[0]
    n_active = len(active_idx)

    n_arr = np.array([max(0.0, float(num_examples.get(cids[i], 0))) for i in active_idx], dtype=np.float64)
    p_k = n_arr / max(_EPS, float(np.sum(n_arr)))

    d_arr = np.array([max(0.0, float(difficulty_scores.get(cids[i], 0.5))) + eps0 for i in active_idx], dtype=np.float64)
    d_hat = d_arr / max(_EPS, float(np.sum(d_arr)))

    psi_arr = np.array([max(0.0, float(diversity_scores.get(cids[i], 0.5))) + eps0 for i in active_idx], dtype=np.float64)
    psi_hat = psi_arr / max(_EPS, float(np.sum(psi_arr)))

    g_act = gates[active_idx]
    mode = str(cfg.get("mode", "additive")).lower()
    if mode == "multiplicative":
        # Multiplicative baseline ablation: directly multiply prior * (eps0 + D) * (eps0 + Psi) * gate
        m_act = g_act * p_k * d_arr * psi_arr
    else:
        m_act = g_act * (alpha_n * p_k + alpha_d * d_hat + alpha_psi * psi_hat)
    if float(np.sum(m_act)) <= _EPS:
        m_act = p_k.copy()

    # Apply floor/ceiling simplex bounds only when all components aren't purely disabled (pure FedAvg mode)
    apply_bounds = use_diff or use_rel or use_div
    if apply_bounds and n_active >= 2 and mode != "multiplicative":
        w_act = project_bounded_simplex(m_act / np.sum(m_act), w_min=w_min, w_max=w_max)
    else:
        w_act = m_act / np.sum(m_act)

    result: dict[str, dict[str, float]] = {
        c: {"weight": 0.0, "gate": 0.0, "sample_prior": 0.0, "diff_share": 0.0, "div_share": 0.0}
        for c in cids
    }
    for pos, orig_i in enumerate(active_idx):
        cid = cids[orig_i]
        result[cid] = {
            "weight": round(float(w_act[pos]), 6),
            "gate": round(float(g_act[pos]), 6),
            "sample_prior": round(float(p_k[pos]), 6),
            "diff_share": round(float(d_hat[pos]), 6),
            "div_share": round(float(psi_hat[pos]), 6),
        }
    return result


def aggregate_ddpf_updates(
    global_ref_sd: dict[str, torch.Tensor],
    client_deltas: dict[str, dict[str, torch.Tensor]],
    weight_info: dict[str, dict[str, float]],
    server_lr: float = 1.0,
) -> OrderedDict[str, torch.Tensor]:
    """Compute updated global state dict theta^{t+1} = theta^t + server_lr * sum_k w_k Delta_k^t."""
    new_sd: OrderedDict[str, torch.Tensor] = OrderedDict()
    active_cids = [c for c, info in sorted(weight_info.items()) if info["weight"] > 0.0 and c in client_deltas]
    if not active_cids:
        return OrderedDict((k, v.detach().cpu().clone()) for k, v in global_ref_sd.items())

    total_w = sum(float(weight_info[c]["weight"]) for c in active_cids)
    norm_weights = {c: float(weight_info[c]["weight"]) / total_w for c in active_cids}

    for k, ref_v in global_ref_sd.items():
        if ref_v.is_floating_point():
            acc = torch.zeros_like(ref_v, dtype=torch.float32, device="cpu")
            for cid in active_cids:
                acc.add_(client_deltas[cid][k].detach().cpu().float(), alpha=norm_weights[cid])
            updated = ref_v.detach().cpu().float() + float(server_lr) * acc
            new_sd[k] = updated.to(dtype=ref_v.dtype)
        else:
            new_sd[k] = ref_v.detach().cpu().clone()
    return new_sd
