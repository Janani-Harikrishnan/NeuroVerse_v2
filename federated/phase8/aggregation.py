"""Phase 8 aggregation mechanisms: DDPF-Lite and DDPF-Neuro v2 R1.

Isolated from federated/ddpf/aggregation.py so Phases 5-6 code and behavior remain
byte-for-byte unchanged.

Formulations:
  1. DDPF-Lite (FedAvg x Reliability Gate):
       m_k^t = g(R_k^t) * p_k
       w_k^t = m_k^t / sum_{j in V^t} m_j^t
     No DDPF bounded simplex clamping ([0.08, 0.40]) is applied. Exact sample prior
     p_k = n_k / sum_j n_j is preserved whenever all active clients are reliable.

  2. DDPF-Neuro v2 R1 (Mean-Centered Residual Uplift + Relaxed Bounded Simplex):
       d_bar^t   = mean_{j in V^t}(D_j^t)
       psi_bar^t = mean_{j in V^t}(Psi_j^t)
       m_k^t = g(R_k^t) * p_k * max(eps_floor, 1 + beta_D * (D_k^t - d_bar^t)
                                                + beta_Psi * (Psi_k^t - psi_bar^t))
       w^t   = project_bounded_simplex(m^t / sum(m^t), w_min=0.02, w_max=0.70)

Mathematical assumptions for DDPF-Neuro v2 R1:
  - Active reliable set V^t excludes clients with non-finite/zero-norm deltas, n_k <= 0,
    or reliability gate g(R_k^t) <= 0 (fallback to numerically valid clients if all fail gate).
  - Centering (D_k - d_bar) and (Psi_k - psi_bar) over active reliable clients makes neutral
    or missing diagnostics (constant 0.5) produce exact zero shift, gracefully reverting to
    FedAvg x Reliability Gate.
  - Because eps_floor > 0 (default 0.10) and g(R_k^t) >= 0, all raw scores m_k^t >= 0 and
    finite. Relaxed bounds [0.02, 0.70] satisfy K * 0.02 <= 1 <= K * 0.70 for K >= 2.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from federated.ddpf.aggregation import aggregate_ddpf_updates
from federated.ddpf.state import project_bounded_simplex

_EPS = 1e-12


def _resolve_active_clients(
    cids: list[str],
    num_examples: dict[str, int],
    reliability_info: dict[str, dict[str, float | bool]],
    tau_rel: float,
    use_reliability: bool = True,
) -> tuple[np.ndarray, np.ndarray]:
    """Identify active reliable client indices and compute g(R_k^t) in [0, 1]."""
    valid_mask = np.array(
        [
            bool(reliability_info.get(c, {}).get("is_valid", False))
            and int(num_examples.get(c, 0)) > 0
            for c in cids
        ],
        dtype=bool,
    )
    if not np.any(valid_mask):
        return np.zeros(0, dtype=np.int64), np.zeros(len(cids), dtype=np.float64)

    r_vals = np.array(
        [
            float(
                reliability_info.get(c, {}).get(
                    "reliability_score", 1.0 if valid_mask[i] else 0.0
                )
            )
            for i, c in enumerate(cids)
        ],
        dtype=np.float64,
    )
    r_vals = np.where(np.isfinite(r_vals), np.clip(r_vals, 0.0, 1.0), 0.0)

    if use_reliability:
        gates = np.where(
            valid_mask,
            np.clip((r_vals - tau_rel) / max(_EPS, 1.0 - tau_rel), 0.0, 1.0),
            0.0,
        )
        active_mask = valid_mask & (gates > 0.0)
        if not np.any(active_mask):
            active_mask = valid_mask.copy()
            gates = np.where(valid_mask, 1.0, 0.0)
    else:
        active_mask = valid_mask.copy()
        gates = np.where(valid_mask, 1.0, 0.0)

    return np.where(active_mask)[0], gates


def _finalize_weight_records(
    cids: list[str],
    active_idx: np.ndarray,
    w_act: np.ndarray,
    p_k: np.ndarray,
    g_act: np.ndarray,
    d_act: np.ndarray,
    psi_act: np.ndarray,
) -> dict[str, dict[str, float]]:
    """Validate weight invariants (finite, >=0, sum==1) and format per-client output."""
    if len(active_idx) == 0:
        return {
            c: {
                "weight": 0.0,
                "gate": 0.0,
                "sample_prior": 0.0,
                "diff_score": 0.0,
                "div_score": 0.0,
            }
            for c in cids
        }

    w_clean = np.asarray(w_act, dtype=np.float64)
    if not np.all(np.isfinite(w_clean)) or np.any(w_clean < -1e-12):
        raise ValueError(f"Invalid non-finite or negative Phase 8 weights: {w_clean}")
    w_clean = np.maximum(w_clean, 0.0)
    total = float(np.sum(w_clean))
    if total <= _EPS:
        raise ValueError("Phase 8 aggregation weights summed to zero.")
    w_clean = w_clean / total

    result: dict[str, dict[str, float]] = {
        c: {
            "weight": 0.0,
            "gate": 0.0,
            "sample_prior": 0.0,
            "diff_score": 0.0,
            "div_score": 0.0,
        }
        for c in cids
    }
    for pos, orig_i in enumerate(active_idx):
        cid = cids[int(orig_i)]
        result[cid] = {
            "weight": float(w_clean[pos]),
            "gate": float(g_act[pos]),
            "sample_prior": float(p_k[pos]),
            "diff_score": float(d_act[pos]),
            "div_score": float(psi_act[pos]),
        }
    return result


def compute_ddpf_lite_weights(
    client_ids: list[str],
    num_examples: dict[str, int],
    reliability_info: dict[str, dict[str, float | bool]],
    agg_cfg: dict[str, Any] | None = None,
) -> dict[str, dict[str, float]]:
    """Compute exact DDPF-Lite weights: FedAvg sample prior multiplied by Reliability Gate.

    Explicitly omits DDPF-Neuro [w_min, w_max] bounded simplex clamping.
    """
    cfg = agg_cfg or {}
    cids = sorted(client_ids)
    if not cids:
        return {}

    tau_rel = float(cfg.get("reliability_threshold", 0.25))
    use_rel = bool(cfg.get("use_reliability", True))

    active_idx, gates = _resolve_active_clients(
        cids=cids,
        num_examples=num_examples,
        reliability_info=reliability_info,
        tau_rel=tau_rel,
        use_reliability=use_rel,
    )
    if len(active_idx) == 0:
        return _finalize_weight_records(
            cids, active_idx, np.empty(0), np.empty(0), np.empty(0), np.empty(0), np.empty(0)
        )

    n_arr = np.array(
        [max(0.0, float(num_examples.get(cids[int(i)], 0))) for i in active_idx],
        dtype=np.float64,
    )
    p_k = n_arr / max(_EPS, float(np.sum(n_arr)))
    g_act = gates[active_idx]

    m_act = g_act * p_k
    if float(np.sum(m_act)) <= _EPS:
        m_act = p_k.copy()
    w_act = m_act / float(np.sum(m_act))

    neutral = np.full(len(active_idx), 0.5, dtype=np.float64)
    return _finalize_weight_records(cids, active_idx, w_act, p_k, g_act, neutral, neutral)


def compute_ddpf_v2_r1_weights(
    client_ids: list[str],
    num_examples: dict[str, int],
    difficulty_scores: dict[str, float] | None,
    reliability_info: dict[str, dict[str, float | bool]],
    diversity_scores: dict[str, float] | None,
    agg_cfg: dict[str, Any] | None = None,
) -> dict[str, dict[str, float]]:
    """Compute DDPF-Neuro v2 R1 weights with mean-centered residual uplift around p_k."""
    cfg = agg_cfg or {}
    cids = sorted(client_ids)
    if not cids:
        return {}

    tau_rel = float(cfg.get("reliability_threshold", 0.25))
    use_rel = bool(cfg.get("use_reliability", True))
    use_diff = bool(cfg.get("use_difficulty", True))
    use_div = bool(cfg.get("use_diversity", True))
    beta_d = float(cfg.get("beta_difficulty", 0.15)) if use_diff else 0.0
    beta_psi = float(cfg.get("beta_diversity", 0.15)) if use_div else 0.0
    uplift_floor = max(1e-4, float(cfg.get("uplift_floor", 0.10)))
    w_min = float(cfg.get("min_client_weight", 0.02))
    w_max = float(cfg.get("max_client_weight", 0.70))

    active_idx, gates = _resolve_active_clients(
        cids=cids,
        num_examples=num_examples,
        reliability_info=reliability_info,
        tau_rel=tau_rel,
        use_reliability=use_rel,
    )
    if len(active_idx) == 0:
        return _finalize_weight_records(
            cids, active_idx, np.empty(0), np.empty(0), np.empty(0), np.empty(0), np.empty(0)
        )

    n_arr = np.array(
        [max(0.0, float(num_examples.get(cids[int(i)], 0))) for i in active_idx],
        dtype=np.float64,
    )
    p_k = n_arr / max(_EPS, float(np.sum(n_arr)))
    g_act = gates[active_idx]

    d_map = difficulty_scores or {}
    psi_map = diversity_scores or {}

    def _safe_diag(vals_map: dict[str, float]) -> np.ndarray:
        arr = []
        for idx in active_idx:
            raw = vals_map.get(cids[int(idx)], 0.5)
            try:
                f = float(raw)
                arr.append(float(np.clip(f, 0.0, 1.0)) if np.isfinite(f) else 0.5)
            except (TypeError, ValueError):
                arr.append(0.5)
        return np.asarray(arr, dtype=np.float64)

    d_act = _safe_diag(d_map)
    psi_act = _safe_diag(psi_map)

    d_mean = float(np.mean(d_act))
    psi_mean = float(np.mean(psi_act))

    multiplier = np.maximum(
        uplift_floor,
        1.0 + beta_d * (d_act - d_mean) + beta_psi * (psi_act - psi_mean),
    )
    m_act = g_act * p_k * multiplier
    if float(np.sum(m_act)) <= _EPS:
        m_act = p_k.copy()

    w_raw = m_act / float(np.sum(m_act))
    if len(active_idx) >= 2:
        w_act = project_bounded_simplex(w_raw, w_min=w_min, w_max=w_max)
    else:
        w_act = w_raw

    return _finalize_weight_records(cids, active_idx, w_act, p_k, g_act, d_act, psi_act)


def compute_phase8_weights(
    mode: str,
    client_ids: list[str],
    num_examples: dict[str, int],
    reliability_info: dict[str, dict[str, float | bool]],
    difficulty_scores: dict[str, float] | None = None,
    diversity_scores: dict[str, float] | None = None,
    agg_cfg: dict[str, Any] | None = None,
) -> dict[str, dict[str, float]]:
    """Dispatch Phase 8 aggregation weights by explicit algorithm mode."""
    m = mode.lower().strip()
    if m == "ddpf_lite":
        return compute_ddpf_lite_weights(
            client_ids=client_ids,
            num_examples=num_examples,
            reliability_info=reliability_info,
            agg_cfg=agg_cfg,
        )
    if m == "ddpf_v2_r1":
        return compute_ddpf_v2_r1_weights(
            client_ids=client_ids,
            num_examples=num_examples,
            difficulty_scores=difficulty_scores,
            reliability_info=reliability_info,
            diversity_scores=diversity_scores,
            agg_cfg=agg_cfg,
        )
    raise ValueError(f"Unsupported Phase 8 aggregation mode '{mode}'. Expected 'ddpf_lite' or 'ddpf_v2_r1'.")


__all__ = [
    "aggregate_ddpf_updates",
    "compute_ddpf_lite_weights",
    "compute_ddpf_v2_r1_weights",
    "compute_phase8_weights",
]
