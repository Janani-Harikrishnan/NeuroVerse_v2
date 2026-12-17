"""Flower 1.30.0 Strategy for Phase 8 (DDPF-Lite and DDPF-Neuro v2 R1).

Keeps DDPF-Lite and DDPF-Neuro v2 R1 independently selectable and preserves full
per-client round aggregation & reliability diagnostics cleanly.
"""

from __future__ import annotations

from collections import OrderedDict
from collections.abc import Iterable
from typing import Any

import numpy as np
import torch
from flwr.app import ArrayRecord, ConfigRecord, Message, MetricRecord
from flwr.serverapp import Grid
from flwr.serverapp.strategy import FedAvg

from federated.ddpf.difficulty import normalize_cohort_difficulty
from federated.ddpf.diversity import compute_client_diversity
from federated.ddpf.reliability import compute_client_reliability
from federated.ddpf.state import compute_model_delta
from federated.phase8.aggregation import aggregate_ddpf_updates, compute_phase8_weights
from federated.strategies.algorithms import CommTrackingMixin


class Phase8DDPFStrategy(CommTrackingMixin, FedAvg):
    """Isolated Phase 8 Server Strategy supporting `ddpf_lite` and `ddpf_v2_r1`."""

    def __init__(
        self,
        initial_global_sd: dict[str, torch.Tensor],
        mode: str,
        ddpf_cfg: dict[str, Any] | None = None,
        **kwargs: Any,
    ) -> None:
        m = mode.lower().strip()
        if m not in ("ddpf_lite", "ddpf_v2_r1"):
            raise ValueError(f"Invalid Phase8DDPFStrategy mode '{mode}'")
        super().__init__(**kwargs)
        self._init_comm_tracking()
        self.mode = m
        self.ddpf_cfg = ddpf_cfg or {}
        self.global_ref_sd: OrderedDict[str, torch.Tensor] = OrderedDict(
            (k, v.detach().cpu().clone()) for k, v in initial_global_sd.items()
        )
        self.prev_delta_vecs: dict[str, torch.Tensor] = {}
        self.round_client_diagnostics: dict[int, list[dict[str, Any]]] = {}

    def configure_train(
        self, server_round: int, arrays: ArrayRecord, config: ConfigRecord, grid: Grid
    ) -> Iterable[Message]:
        self.global_ref_sd = OrderedDict(
            (k, v.detach().cpu().clone()) for k, v in arrays.to_torch_state_dict().items()
        )
        cfg = ConfigRecord(dict(config))
        cfg["server-round"] = int(server_round)
        msgs = list(super().configure_train(server_round, arrays, cfg, grid))
        self._record_downlink(server_round, msgs)
        return msgs

    def aggregate_train(
        self, server_round: int, replies: Iterable[Message]
    ) -> tuple[ArrayRecord | None, MetricRecord | None]:
        reply_list = list(replies)
        self._record_uplink(server_round, reply_list)

        extracted_moments: dict[int, tuple[np.ndarray, np.ndarray]] = {}
        for idx, msg in enumerate(reply_list):
            if not msg.has_error() and "latent_moments" in msg.content:
                rec = msg.content.pop("latent_moments")
                sd = rec.to_torch_state_dict()
                if "mu" in sd and "std" in sd:
                    extracted_moments[idx] = (
                        sd["mu"].detach().cpu().numpy().astype(np.float64),
                        sd["std"].detach().cpu().numpy().astype(np.float64),
                    )

        valid_replies, _ = self._check_and_log_replies(reply_list, is_train=True)
        if not valid_replies:
            return None, None

        client_deltas: dict[str, dict[str, torch.Tensor]] = {}
        client_num_examples: dict[str, int] = {}
        client_raw_signals: dict[str, dict[str, float]] = {}
        client_metrics: dict[str, dict[str, Any]] = {}
        latent_moments: dict[str, tuple[np.ndarray, np.ndarray]] = {}
        reply_to_moment: dict[int, tuple[np.ndarray, np.ndarray]] = {
            id(reply_list[i]): m for i, m in extracted_moments.items()
        }

        for msg in valid_replies:
            mrec = dict(msg.content["metrics"])
            cid = f"C{int(mrec.get('client_num', 0))}" if "client_num" in mrec else f"node_{msg.metadata.src_node_id}"
            client_num_examples[cid] = int(mrec.get(self.weighted_by_key, 0))
            client_metrics[cid] = mrec
            client_sd = msg.content["arrays"].to_torch_state_dict()
            client_deltas[cid] = compute_model_delta(client_sd, self.global_ref_sd)

            client_raw_signals[cid] = {
                "raw_mc_uncertainty": float(mrec.get("raw_mc_uncertainty", 0.0)),
                "raw_mc_mi": float(mrec.get("raw_mc_mi", 0.0)),
                "raw_task_loss": float(mrec.get("train_task_loss", 0.0)),
                "raw_hard_region_complexity": float(mrec.get("raw_hard_region_complexity", 0.5)),
            }
            if id(msg) in reply_to_moment:
                latent_moments[cid] = reply_to_moment[id(msg)]

        rel_info, curr_vecs = compute_client_reliability(
            client_deltas=client_deltas,
            client_num_examples=client_num_examples,
            prev_delta_vecs=self.prev_delta_vecs,
            reliability_cfg=self.ddpf_cfg.get("reliability", {}),
        )
        valid_cids = [c for c, info in rel_info.items() if bool(info["is_valid"])]

        diff_info: dict[str, dict[str, float]] = {}
        div_info: dict[str, dict[str, float]] = {}
        if self.mode == "ddpf_v2_r1":
            valid_signals = {c: client_raw_signals[c] for c in valid_cids} if valid_cids else client_raw_signals
            diff_info = normalize_cohort_difficulty(
                client_signals=valid_signals,
                difficulty_cfg=self.ddpf_cfg.get("difficulty", {}),
            )
            div_info = compute_client_diversity(
                client_deltas=client_deltas,
                client_num_examples=client_num_examples,
                valid_clients=valid_cids,
                latent_moments=latent_moments if len(latent_moments) == len(valid_cids) and len(valid_cids) > 0 else None,
                diversity_cfg=self.ddpf_cfg.get("diversity", {}),
            )

        diff_scores = {
            c: float(diff_info.get(c, {}).get("difficulty_score", 0.5))
            for c in client_deltas
        }
        div_scores = {
            c: float(div_info.get(c, {}).get("diversity_score", 0.5))
            for c in client_deltas
        }

        weight_info = compute_phase8_weights(
            mode=self.mode,
            client_ids=list(client_deltas.keys()),
            num_examples=client_num_examples,
            reliability_info=rel_info,
            difficulty_scores=diff_scores,
            diversity_scores=div_scores,
            agg_cfg=self.ddpf_cfg.get("aggregation", {}),
        )

        server_lr = float(self.ddpf_cfg.get("aggregation", {}).get("server_lr", 1.0))
        new_global_sd = aggregate_ddpf_updates(
            global_ref_sd=self.global_ref_sd,
            client_deltas=client_deltas,
            weight_info=weight_info,
            server_lr=server_lr,
        )
        self.global_ref_sd = new_global_sd
        self.prev_delta_vecs.update(curr_vecs)

        diag_rows: list[dict[str, Any]] = []
        for cid in sorted(client_deltas.keys()):
            r_in = rel_info.get(cid, {})
            d_in = diff_info.get(cid, {"difficulty_score": 0.5, "u_norm": 0.5, "loss_norm": 0.5, "region_norm": 0.5})
            v_in = div_info.get(cid, {"diversity_score": 0.5, "raw_update_diversity": 0.0, "raw_feature_diversity": 0.0})
            w_in = weight_info.get(cid, {"weight": 0.0, "gate": 0.0, "sample_prior": 0.0})
            cm = client_metrics[cid]
            diag_rows.append(
                {
                    "round": int(server_round),
                    "mode": self.mode,
                    "client_id": cid,
                    "num_examples": int(client_num_examples[cid]),
                    "is_valid": bool(r_in.get("is_valid", False)),
                    "aggregation_weight": round(float(w_in.get("weight", 0.0)), 6),
                    "sample_prior": round(float(w_in.get("sample_prior", 0.0)), 6),
                    "reliability_gate": round(float(w_in.get("gate", 0.0)), 6),
                    "reliability_score": float(r_in.get("reliability_score", 0.0)),
                    "cos_to_median": float(r_in.get("cos_to_median", 0.0)),
                    "norm_l2": float(r_in.get("norm_l2", 0.0)),
                    "norm_ratio": float(r_in.get("norm_ratio", 0.0)),
                    "temporal_score": float(r_in.get("temporal_score", 0.0)),
                    "difficulty_score": float(d_in.get("difficulty_score", 0.5)),
                    "diversity_score": float(v_in.get("diversity_score", 0.5)),
                    "raw_mc_uncertainty": float(cm.get("raw_mc_uncertainty", 0.0)),
                    "raw_hard_region_complexity": float(cm.get("raw_hard_region_complexity", 0.5)),
                    "train_task_loss": float(cm.get("train_task_loss", 0.0)),
                    "mc_seconds": float(cm.get("mc_seconds", 0.0)),
                    "peak_vram_gb": float(cm.get("peak_vram_gb", 0.0)),
                }
            )
        self.round_client_diagnostics[int(server_round)] = diag_rows

        cleaned_contents = [msg.content for msg in valid_replies]
        agg_metrics = self.train_metrics_aggr_fn(cleaned_contents, self.weighted_by_key)
        return ArrayRecord(new_global_sd), agg_metrics
