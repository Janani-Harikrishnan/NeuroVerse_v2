"""Component C: Distributional Diversity estimation for DDPF-Neuro.

Quantifies the complementary non-redundant information each valid client update provides
strictly from server-observed decoder/representation parameter updates (and optional
privacy-safe client bottleneck feature moment summaries), with zero access to raw MRI
volumes or the held-out test set.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import torch

from federated.ddpf.state import extract_representation_vector

_EPS = 1e-12


def _minmax_norm(vals: np.ndarray) -> np.ndarray:
    if len(vals) == 0:
        return vals
    vmin = float(np.min(vals))
    vmax = float(np.max(vals))
    if (vmax - vmin) < 1e-8:
        return np.full_like(vals, 0.5, dtype=np.float64)
    return np.clip((vals - vmin) / (vmax - vmin), 0.0, 1.0)


def compute_client_diversity(
    client_deltas: dict[str, dict[str, torch.Tensor]],
    client_num_examples: dict[str, int],
    valid_clients: list[str] | set[str],
    latent_moments: dict[str, tuple[np.ndarray, np.ndarray]] | None = None,
    diversity_cfg: dict[str, Any] | None = None,
) -> dict[str, dict[str, float]]:
    """Compute distributional diversity score Psi_k in [0, 1] for each client.

    For a valid client k:
      psi_upd(k) = 1 - sum_{j != k} n_j * max(0, cos(delta_rep_k, delta_rep_j)) / sum_{j != k} n_j
    If privacy-safe bottleneck latent moments (mu_k, std_k) are provided, optionally
    blends sample-weighted squared 2-Wasserstein feature summary distance.
    """
    cfg = diversity_cfg or {}
    enabled = bool(cfg.get("enabled", True))
    w_upd = float(cfg.get("weight_update_diversity", 0.70))
    w_feat = float(cfg.get("weight_feature_diversity", 0.30))

    cids = sorted(client_deltas.keys())
    valid_set = set(valid_clients)
    valid_list = [c for c in cids if c in valid_set]

    if not enabled or len(valid_list) <= 1:
        return {
            cid: {
                "diversity_score": 0.5 if cid in valid_set else 0.0,
                "raw_update_diversity": 0.5 if cid in valid_set else 0.0,
                "raw_feature_diversity": 0.0,
            }
            for cid in cids
        }

    rep_vecs: dict[str, torch.Tensor] = {}
    for cid in valid_list:
        v = extract_representation_vector(client_deltas[cid])
        nrm = float(torch.linalg.vector_norm(v).item()) if v.numel() > 0 else 0.0
        rep_vecs[cid] = (v / max(_EPS, nrm)) if nrm > _EPS else v

    raw_upd_div: dict[str, float] = {}
    for cid in valid_list:
        others = [o for o in valid_list if o != cid]
        weights_other = np.array([max(1.0, float(client_num_examples.get(o, 1))) for o in others], dtype=np.float64)
        pos_sims = []
        for o in others:
            cos_ij = float(torch.dot(rep_vecs[cid], rep_vecs[o]).item())
            pos_sims.append(max(0.0, min(1.0, cos_ij)))
        redundancy = float(np.sum(weights_other * np.asarray(pos_sims)) / max(_EPS, float(np.sum(weights_other))))
        raw_upd_div[cid] = float(np.clip(1.0 - redundancy, 0.0, 1.0))

    # Optional feature-space moment W2 summary distance
    has_moments = (
        latent_moments is not None
        and all(c in latent_moments for c in valid_list)
        and w_feat > 0.0
    )
    raw_feat_div: dict[str, float] = {c: 0.0 for c in valid_list}
    if has_moments and latent_moments is not None:
        for cid in valid_list:
            mu_k, std_k = latent_moments[cid]
            others = [o for o in valid_list if o != cid]
            weights_other = np.array([max(1.0, float(client_num_examples.get(o, 1))) for o in others], dtype=np.float64)
            dists = []
            for o in others:
                mu_j, std_j = latent_moments[o]
                w2_sq = float(np.mean((mu_k - mu_j) ** 2 + (std_k - std_j) ** 2))
                dists.append(w2_sq)
            raw_feat_div[cid] = float(np.sum(weights_other * np.asarray(dists)) / max(_EPS, float(np.sum(weights_other))))

    upd_vec = _minmax_norm(np.array([raw_upd_div[c] for c in valid_list], dtype=np.float64))
    if has_moments:
        feat_vec = _minmax_norm(np.array([raw_feat_div[c] for c in valid_list], dtype=np.float64))
        blend = (w_upd * upd_vec + w_feat * feat_vec) / max(_EPS, w_upd + w_feat)
    else:
        blend = upd_vec
    psi_norm = _minmax_norm(blend)

    out: dict[str, dict[str, float]] = {}
    valid_idx = {c: i for i, c in enumerate(valid_list)}
    for cid in cids:
        if cid not in valid_idx:
            out[cid] = {
                "diversity_score": 0.0,
                "raw_update_diversity": 0.0,
                "raw_feature_diversity": 0.0,
            }
        else:
            idx = valid_idx[cid]
            out[cid] = {
                "diversity_score": round(float(psi_norm[idx]), 6),
                "raw_update_diversity": round(raw_upd_div[cid], 6),
                "raw_feature_diversity": round(raw_feat_div[cid], 6),
            }
    return out
