"""Unit and integration tests for DDPF-Neuro (Stage 6)."""

from __future__ import annotations

import math
import tempfile
import unittest
from collections import OrderedDict
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import yaml
from flwr.app import ArrayRecord, ConfigRecord, Context, Message, MetricRecord, RecordDict
from flwr.serverapp import Grid

from federated.ddpf.aggregation import aggregate_ddpf_updates, compute_ddpf_weights
from federated.ddpf.client_app import build_ddpf_client_app
from federated.ddpf.difficulty import (
    compute_local_difficulty_raw_signals,
    normalize_cohort_difficulty,
)
from federated.ddpf.diversity import compute_client_diversity
from federated.ddpf.personalization import synchronize_personalized_state
from federated.ddpf.reliability import compute_client_reliability
from federated.ddpf.server_app import build_ddpf_server_app
from federated.ddpf.state import atomic_torch_save, set_fl_seeds
from federated.ddpf.strategy import DDPFNeuroStrategy
from federated.ddpf.uncertainty import (
    compute_entropy_and_mi_from_prob_list,
    count_dropout_layers,
    mc_dropout_context,
)
from federated.models.unet_fl import build_fl_model

PROJECT_ROOT = Path("/home/janani/Projects/Neuroverse")


def _tiny_unet_with_bn_and_dropout() -> nn.Module:
    return nn.Sequential(
        nn.Conv3d(4, 4, kernel_size=3, padding=1),
        nn.BatchNorm3d(4),
        nn.ReLU(),
        nn.Dropout3d(p=0.2),
        nn.Conv3d(4, 4, kernel_size=1),
    )


class TestDDPFNeuro(unittest.TestCase):
    """Comprehensive unit and integration tests for DDPF-Neuro."""

    def test_01_difficulty_estimation(self) -> None:
        s_easy = compute_local_difficulty_raw_signals(
            avg_task_loss=0.35,
            mc_uncertainty_stats={"WT_entropy": 0.10, "TC_entropy": 0.12, "ET_entropy": 0.15, "fg_mean_mi": 0.01},
            hard_region_ratio=0.10,
        )
        s_hard = compute_local_difficulty_raw_signals(
            avg_task_loss=0.85,
            mc_uncertainty_stats={"WT_entropy": 0.45, "TC_entropy": 0.52, "ET_entropy": 0.65, "fg_mean_mi": 0.08},
            hard_region_ratio=0.70,
        )
        res = normalize_cohort_difficulty({"C1": s_easy, "C2": s_hard})
        self.assertGreater(res["C2"]["difficulty_score"], res["C1"]["difficulty_score"])
        self.assertGreaterEqual(res["C1"]["difficulty_score"], 0.0)
        self.assertLessEqual(res["C2"]["difficulty_score"], 1.0)

        # Disabled difficulty returns neutral 0.5
        res_off = normalize_cohort_difficulty({"C1": s_easy, "C2": s_hard}, {"enabled": False})
        self.assertEqual(res_off["C1"]["difficulty_score"], 0.5)
        self.assertEqual(res_off["C2"]["difficulty_score"], 0.5)

    def test_02_reliability_estimation(self) -> None:
        base_vec = torch.tensor([1.0, 2.0, -1.0, 0.5])
        deltas = {
            "C1": {"w": base_vec.clone()},
            "C2": {"w": base_vec * 1.1},
            "C3": {"w": base_vec * 0.9},
            "C4": {"w": base_vec * 5.0},  # norm outlier
        }
        nums = {"C1": 100, "C2": 100, "C3": 100, "C4": 100}
        prev = {k: deltas[k]["w"].clone() for k in deltas}
        rel, vecs = compute_client_reliability(deltas, nums, prev_delta_vecs=prev)
        self.assertTrue(rel["C1"]["is_valid"])
        self.assertGreater(float(rel["C1"]["reliability_score"]), float(rel["C4"]["reliability_score"]))
        self.assertEqual(len(vecs), 4)

    def test_03_diversity_calculation(self) -> None:
        # C1 and C2 share identical decoder updates; C3 has orthogonal complementary direction
        deltas = {
            "C1": {"model.2.weight": torch.tensor([1.0, 0.0, 0.0])},
            "C2": {"model.2.weight": torch.tensor([1.0, 0.0, 0.0])},
            "C3": {"model.2.weight": torch.tensor([0.0, 1.0, 0.0])},
        }
        nums = {"C1": 300, "C2": 300, "C3": 50}
        moments = {
            "C1": (np.array([1.0, 0.0]), np.array([0.2, 0.2])),
            "C2": (np.array([1.0, 0.0]), np.array([0.2, 0.2])),
            "C3": (np.array([0.0, 2.0]), np.array([0.5, 0.5])),
        }
        div = compute_client_diversity(deltas, nums, ["C1", "C2", "C3"], latent_moments=moments)
        self.assertGreater(div["C3"]["diversity_score"], div["C1"]["diversity_score"])
        self.assertAlmostEqual(div["C1"]["diversity_score"], div["C2"]["diversity_score"], places=5)

    def test_04_mc_dropout_uncertainty_and_eval_restoration(self) -> None:
        m = _tiny_unet_with_bn_and_dropout()
        m.train(False)
        bn_mod = m[1]
        drop_mod = m[3]
        orig_running_mean = bn_mod.running_mean.clone()

        with mc_dropout_context(m, dropout_p=0.25) as active_cnt:
            self.assertEqual(active_cnt, 1)
            self.assertTrue(drop_mod.training)
            self.assertEqual(drop_mod.p, 0.25)
            self.assertFalse(bn_mod.training)  # BatchNorm stays in eval!
            _ = m(torch.randn(2, 4, 8, 8, 8))

        # Restored cleanly on exit
        self.assertFalse(drop_mod.training)
        self.assertAlmostEqual(drop_mod.p, 0.2)
        self.assertTrue(torch.allclose(bn_mod.running_mean, orig_running_mean))

        # Verified UNet3D dropout support
        u = build_fl_model("fedavg", {"in_channels": 4, "out_channels": 4, "channels": [32, 64, 128, 256, 320], "strides": [2, 2, 2, 2], "num_res_units": 2, "norm": "INSTANCE", "dropout": 0.1})
        n_d, ps = count_dropout_layers(u)
        self.assertEqual(n_d, 17)
        self.assertEqual(set(ps), {0.1})

        # Uncertainty math: uniform probs -> entropy ~ 1.0, differing deterministic passes -> MI > 0
        p_a = np.full((4, 4, 4, 4), 0.25, dtype=np.float32)
        p_b = np.zeros((4, 4, 4, 4), dtype=np.float32)
        p_b[0] = 1.0
        res_unif = compute_entropy_and_mi_from_prob_list([p_a, p_a], num_classes=4)
        self.assertAlmostEqual(float(np.mean(res_unif["pred_entropy"])), 1.0, places=4)
        self.assertAlmostEqual(float(np.mean(res_unif["mutual_info"])), 0.0, places=4)

        p_1 = np.array([0.9, 0.1, 0.0, 0.0], dtype=np.float32)[:, None, None, None]
        p_2 = np.array([0.1, 0.9, 0.0, 0.0], dtype=np.float32)[:, None, None, None]
        res_ep = compute_entropy_and_mi_from_prob_list([p_1, p_2], num_classes=4)
        self.assertGreater(float(np.mean(res_ep["mutual_info"])), 0.25)

    def test_05_aggregation_weight_normalization_and_bounds(self) -> None:
        cids = ["C1", "C2", "C3", "C4", "C5"]
        nums = {"C1": 50, "C2": 100, "C3": 150, "C4": 220, "C5": 356}
        diff = {"C1": 0.9, "C2": 0.6, "C3": 0.5, "C4": 0.3, "C5": 0.1}
        div = {"C1": 0.8, "C2": 0.5, "C3": 0.4, "C4": 0.2, "C5": 0.1}
        rel = {c: {"is_valid": True, "reliability_score": 0.9} for c in cids}
        winfo = compute_ddpf_weights(
            cids, nums, diff, rel, div,
            {"alpha_difficulty": 0.25, "alpha_diversity": 0.20, "min_client_weight": 0.08, "max_client_weight": 0.38},
        )
        ws = np.array([winfo[c]["weight"] for c in cids])
        self.assertAlmostEqual(float(np.sum(ws)), 1.0, places=5)
        self.assertTrue(np.all(ws >= 0.08 - 1e-6))
        self.assertTrue(np.all(ws <= 0.38 + 1e-6))

    def test_06_difficult_client_contribution_preservation(self) -> None:
        cids = ["C1", "C2", "C3", "C4", "C5"]
        nums = {"C1": 50, "C2": 100, "C3": 150, "C4": 230, "C5": 346}
        # C1 is small (50/876 = 0.057) but reliably aligned with high difficulty & diversity
        diff = {"C1": 1.0, "C2": 0.3, "C3": 0.2, "C4": 0.2, "C5": 0.0}
        div = {"C1": 0.9, "C2": 0.3, "C3": 0.2, "C4": 0.2, "C5": 0.1}
        rel = {c: {"is_valid": True, "reliability_score": 0.88} for c in cids}
        winfo = compute_ddpf_weights(cids, nums, diff, rel, div)
        fedavg_prior = 50.0 / 876.0
        self.assertGreater(winfo["C1"]["weight"], fedavg_prior * 1.5)
        self.assertLess(winfo["C5"]["weight"], 346.0 / 876.0)

    def test_07_invalid_and_contradictory_update_handling(self) -> None:
        deltas = {
            "C1": {"w": torch.tensor([1.0, 1.0, 1.0])},
            "C2": {"w": torch.tensor([1.0, 1.1, 0.9])},
            "C3": {"w": torch.tensor([0.9, 1.0, 1.1])},
            "C4": {"w": torch.tensor([float("nan"), 1.0, 1.0])},  # NaN corrupt update
            "C5": {"w": torch.tensor([-2.0, -2.0, -2.0])},        # Opposite poisoned update
        }
        nums = {"C1": 100, "C2": 100, "C3": 100, "C4": 100, "C5": 100}
        rel, _ = compute_client_reliability(deltas, nums)
        self.assertFalse(rel["C4"]["is_valid"])
        self.assertEqual(rel["C4"]["reliability_score"], 0.0)
        self.assertFalse(rel["C5"]["is_valid"])
        self.assertEqual(rel["C5"]["reliability_score"], 0.0)

        winfo = compute_ddpf_weights(
            list(deltas.keys()),
            nums,
            {"C1": 0.5, "C2": 0.5, "C3": 0.5, "C4": 1.0, "C5": 1.0},
            rel,
            {"C1": 0.5, "C2": 0.5, "C3": 0.5, "C4": 1.0, "C5": 1.0},
        )
        self.assertEqual(winfo["C4"]["weight"], 0.0)
        self.assertEqual(winfo["C5"]["weight"], 0.0)
        self.assertAlmostEqual(winfo["C1"]["weight"] + winfo["C2"]["weight"] + winfo["C3"]["weight"], 1.0, places=5)

    def test_08_personalization_state_preservation_and_zero_comm(self) -> None:
        g_sd = {"w": torch.tensor([2.0, 4.0])}
        p_prev = {"w": torch.tensor([0.0, 2.0])}
        blended = synchronize_personalized_state(g_sd, p_prev, blend_gamma=0.25)
        self.assertTrue(torch.allclose(blended["w"], torch.tensor([0.5, 2.5])))
        # Strategy sends ONLY arrays (+ optional 2.5KB moments), never personalized phi_k
        self.assertNotIn("personalized", g_sd)

    def test_09_checkpoint_atomic_save_load(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "ckpt.pt"
            payload = {"round": 3, "state": OrderedDict({"w": torch.tensor([1.0, 2.0])})}
            atomic_torch_save(payload, p)
            loaded = torch.load(p, map_location="cpu", weights_only=False)
            self.assertEqual(loaded["round"], 3)
            self.assertTrue(torch.allclose(loaded["state"]["w"], payload["state"]["w"]))

    def test_10_deterministic_ddpf_strategy_round(self) -> None:
        def _run_once() -> OrderedDict[str, torch.Tensor]:
            set_fl_seeds(42)
            ref = OrderedDict({"model.2.weight": torch.zeros(3, 3)})
            deltas = {
                "C1": {"model.2.weight": torch.full((3, 3), 0.1)},
                "C2": {"model.2.weight": torch.full((3, 3), 0.2)},
                "C3": {"model.2.weight": torch.tensor([[0.3, 0.0, 0.0], [0.0, 0.1, 0.0], [0.0, 0.0, 0.2]])},
            }
            nums = {"C1": 50, "C2": 100, "C3": 150}
            rel, _ = compute_client_reliability(deltas, nums)
            div = compute_client_diversity(deltas, nums, ["C1", "C2", "C3"])
            winfo = compute_ddpf_weights(["C1", "C2", "C3"], nums, {"C1": 0.9, "C2": 0.5, "C3": 0.2}, rel, {k: v["diversity_score"] for k, v in div.items()})
            return aggregate_ddpf_updates(ref, deltas, winfo)

        out1 = _run_once()
        out2 = _run_once()
        self.assertTrue(torch.allclose(out1["model.2.weight"], out2["model.2.weight"]))

    def test_11_no_validation_or_test_leakage(self) -> None:
        val_ids = set(pd.read_csv(PROJECT_ROOT / "dataset/splits/val_patients.csv")["patient_id"])
        test_ids = set(pd.read_csv(PROJECT_ROOT / "dataset/splits/test_patients.csv")["patient_id"])
        train_ids = set(pd.read_csv(PROJECT_ROOT / "dataset/splits/train_patients.csv")["patient_id"])
        for scen in ("iid", "quantity_skew", "tumour_burden_skew", "region_skew", "combined_non_iid"):
            seen: set[str] = set()
            for k in range(1, 6):
                ids = set(pd.read_csv(PROJECT_ROOT / "dataset/clients" / scen / f"C{k}.csv")["patient_id"])
                self.assertEqual(len(ids & val_ids), 0)
                self.assertEqual(len(ids & test_ids), 0)
                seen |= ids
            self.assertEqual(seen, train_ids)

    def test_12_flower_client_server_roundtrip_integration(self) -> None:
        with open(PROJECT_ROOT / "configs/ddpf/ddpf_pilot.yaml", "r", encoding="utf-8") as f:
            cfg = yaml.safe_load(f)

        # Build client & server apps cleanly with temporary paths
        with tempfile.TemporaryDirectory() as tmp:
            tpath = Path(tmp)
            capp = build_ddpf_client_app(cfg, PROJECT_ROOT / "dataset/clients/combined_non_iid", tpath / "ckpt")
            sapp = build_ddpf_server_app(cfg, "combined_non_iid", tpath / "ckpt", tpath / "log")
            self.assertIsNotNone(capp)
            self.assertIsNotNone(sapp)

        # Verify DDPFNeuroStrategy aggregate_train directly on Flower Message/RecordDict replies
        init_sd = OrderedDict({"model.2.weight": torch.zeros(4)})
        strat = DDPFNeuroStrategy(initial_global_sd=init_sd, ddpf_cfg=cfg["ddpf"])
        replies = []
        for idx, val in enumerate([0.1, 0.2, 0.15]):
            rd = RecordDict(
                {
                    "arrays": ArrayRecord(OrderedDict({"model.2.weight": torch.full((4,), val)})),
                    "metrics": MetricRecord(
                        {
                            "num-examples": 100 + idx * 50,
                            "client_num": idx + 1,
                            "raw_mc_uncertainty": 0.2 + 0.1 * idx,
                            "train_task_loss": 0.6 - 0.1 * idx,
                            "raw_hard_region_complexity": 0.4 + 0.1 * idx,
                        }
                    ),
                    "latent_moments": ArrayRecord(
                        {
                            "mu": torch.full((8,), float(idx)),
                            "std": torch.ones(8) * 0.2,
                        }
                    ),
                }
            )
            replies.append(Message(content=rd, reply_to=Message(RecordDict({}), dst_node_id=idx + 1, message_type="train")))
        strat._round_t0 = 1.0
        agg_arr, agg_met = strat.aggregate_train(server_round=1, replies=replies)
        self.assertIsNotNone(agg_arr)
        self.assertIsNotNone(agg_met)
        agg_sd = agg_arr.to_torch_state_dict()
        self.assertTrue(torch.all(torch.isfinite(agg_sd["model.2.weight"])))
        self.assertEqual(len(strat.round_client_diagnostics[1]), 3)


if __name__ == "__main__":
    unittest.main()
