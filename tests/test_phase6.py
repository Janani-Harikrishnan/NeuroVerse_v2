"""Automated tests for Phase 6 components: Corrected SCAFFOLD, Calibration, Stats, Fault Injection."""

from __future__ import annotations

import unittest
from collections import OrderedDict
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from federated.phase6.baselines import (
    apply_simulated_fault_to_state,
    run_corrected_scaffold_local_training,
)
from federated.phase6.calibration import compute_ece_and_brier
from federated.phase6.stats import (
    apply_holm_to_dataframe,
    cliffs_delta,
    holm_bonferroni_adjust,
    paired_comparison_metrics,
    summarize_with_ci,
)
from federated.strategies.algorithms import NeuroverseScaffold
from federated.utils.state import get_trainable_param_names
from flwr.app import ArrayRecord, Message, MetricRecord, RecordDict


class _TinySegLoader:
    def __init__(self) -> None:
        torch.manual_seed(0)
        self.batches = [
            {"image": torch.randn(2, 4, 32, 32, 32), "seg": torch.randint(0, 4, (2, 32, 32, 32))}
        ]

    def __iter__(self):
        return iter(self.batches)

    def __len__(self) -> int:
        return 1


class TestPhase6Evaluation(unittest.TestCase):
    """Verify Phase 6 mathematical fixes, reliability metrics, fault injection, and statistics."""

    def test_01_corrected_scaffold_option_ii_and_adamw(self) -> None:
        from federated.models.unet_fl import build_fl_model

        cfg = {
            "seed": 42,
            "model": {
                "name": "unet3d",
                "in_channels": 4,
                "out_channels": 4,
                "channels": [4, 8],
                "strides": [2],
                "num_res_units": 1,
                "norm": "INSTANCE",
                "dropout": 0.1,
            },
            "loss": {"lambda_dice": 1.0, "lambda_ce": 1.0},
            "training": {"local_epochs": 1, "lr": 5e-4, "use_amp": False, "grad_clip_norm": 1.0},
        }
        m1 = build_fl_model("fedavg", cfg["model"])
        m2 = build_fl_model("fedavg", cfg["model"])
        m2.load_state_dict(m1.state_dict())
        tnames = get_trainable_param_names(m1)
        c_srv = {k: torch.zeros_like(m1.state_dict()[k], dtype=torch.float32) for k in tnames}
        c_loc1 = {k: torch.zeros_like(v) for k, v in c_srv.items()}
        c_loc2 = {k: torch.zeros_like(v) for k, v in c_srv.items()}

        r1 = run_corrected_scaffold_local_training(
            m1, "C1", 1, _TinySegLoader(), None, cfg, torch.device("cpu"), c_srv, c_loc1
        )
        r2 = run_corrected_scaffold_local_training(
            m2, "C2", 1, _TinySegLoader(), None, cfg, torch.device("cpu"), c_srv, c_loc2
        )
        for k in tnames:
            self.assertTrue(torch.all(torch.isfinite(r1["c_local_new"][k])))
            self.assertTrue(torch.allclose(r1["delta_c"][k], r1["c_local_new"][k] - c_loc1[k]))

        strat = NeuroverseScaffold(
            initial_c_server=c_srv, num_total_clients=2, min_train_nodes=2, min_available_nodes=2
        )
        req1 = Message(content=RecordDict(), dst_node_id=1, message_type="train")
        req2 = Message(content=RecordDict(), dst_node_id=2, message_type="train")
        msg1 = Message(
            content=RecordDict(
                {
                    "arrays": ArrayRecord(r1["upload_state_dict"]),
                    "metrics": MetricRecord({"num-examples": 50}),
                    "delta_c": ArrayRecord(r1["delta_c"]),
                }
            ),
            reply_to=req1,
        )
        msg2 = Message(
            content=RecordDict(
                {
                    "arrays": ArrayRecord(r2["upload_state_dict"]),
                    "metrics": MetricRecord({"num-examples": 50}),
                    "delta_c": ArrayRecord(r2["delta_c"]),
                }
            ),
            reply_to=req2,
        )
        agg, _ = strat.aggregate_train(1, [msg1, msg2])
        self.assertIsNotNone(agg)
        for k in tnames:
            exp = 0.5 * (r1["c_local_new"][k] + r2["c_local_new"][k])
            self.assertTrue(torch.allclose(strat.c_server[k], exp, atol=1e-5))

    def test_02_ece_and_brier_bounds(self) -> None:
        # Perfectly confident & correct -> ECE = 0, Brier = 0
        probs = np.zeros((4, 2, 2, 2), dtype=np.float32)
        probs[1] = 1.0
        gt = np.ones((2, 2, 2), dtype=np.uint8)
        sup = np.ones((2, 2, 2), dtype=bool)
        ece_p, brier_p = compute_ece_and_brier(probs, gt, sup)
        self.assertAlmostEqual(ece_p, 0.0, places=5)
        self.assertAlmostEqual(brier_p, 0.0, places=5)

        # Overconfident wrong -> ECE = 1.0, Brier = 2.0
        gt_wrong = np.zeros((2, 2, 2), dtype=np.uint8)
        ece_w, brier_w = compute_ece_and_brier(probs, gt_wrong, sup)
        self.assertAlmostEqual(ece_w, 1.0, places=5)
        self.assertAlmostEqual(brier_w, 2.0, places=5)

    def test_03_fault_injection_corruption_and_dropout(self) -> None:
        ref = {"w": torch.tensor([1.0, 2.0])}
        sd = OrderedDict({"w": torch.tensor([1.5, 2.5])})
        rcfg = {
            "corrupt_clients": ["C4"],
            "corrupt_rounds": [2],
            "corruption_mode": "sign_flip",
            "corruption_scale": 2.0,
            "drop_clients_by_round": {3: ["C1"]},
        }
        mod_sd, drop2 = apply_simulated_fault_to_state(sd, ref, "C4", 2, rcfg, seed=42)
        self.assertFalse(drop2)
        # Delta was +0.5 -> sign_flip * 2 -> ref - 2*(+0.5) = [0.0, 1.0]
        self.assertTrue(torch.allclose(mod_sd["w"], torch.tensor([0.0, 1.0])))

        _, drop3 = apply_simulated_fault_to_state(sd, ref, "C1", 3, rcfg, seed=42)
        self.assertTrue(drop3)

    def test_04_statistical_tests_holm_and_effect_sizes(self) -> None:
        ci = summarize_with_ci([0.78, 0.80, 0.82])
        self.assertEqual(ci["n"], 3)
        self.assertAlmostEqual(ci["mean"], 0.80, places=4)
        self.assertGreater(ci["ci_high"], ci["mean"])

        rng = np.random.default_rng(42)
        a = rng.normal(0.82, 0.05, size=50)
        b = a - 0.04 + rng.normal(0.0, 0.01, size=50)
        pm = paired_comparison_metrics(a, b, seed=42)
        self.assertGreater(pm["mean_diff"], 0.03)
        self.assertLess(pm["wilcoxon_p_value"], 1e-5)
        self.assertGreater(pm["cohens_d_paired"], 1.0)
        self.assertGreater(cliffs_delta(a, b), 0.3)

        adj = holm_bonferroni_adjust([0.001, 0.04, 0.02])
        self.assertAlmostEqual(adj[0], 0.003, places=5)
        self.assertAlmostEqual(adj[2], 0.04, places=5)
        self.assertAlmostEqual(adj[1], 0.04, places=5)
        df_adj = apply_holm_to_dataframe(pd.DataFrame({"wilcoxon_p_value": [0.001, 0.03]}))
        self.assertIn("wilcoxon_p_value_holm", df_adj.columns)

    def test_05_matched_model_backbone_identity(self) -> None:
        from federated.models.unet_fl import build_fl_model

        m_cfg = {
            "in_channels": 4,
            "out_channels": 4,
            "channels": [32, 64, 128, 256, 320],
            "strides": [2, 2, 2, 2],
            "num_res_units": 2,
            "norm": "INSTANCE",
            "dropout": 0.1,
        }
        m1 = build_fl_model("fedavg", m_cfg)
        m2 = build_fl_model("fedprox", m_cfg)
        m3 = build_fl_model("scaffold", m_cfg)
        self.assertEqual(list(m1.state_dict().keys()), list(m2.state_dict().keys()))
        self.assertEqual(list(m1.state_dict().keys()), list(m3.state_dict().keys()))
        self.assertEqual(sum(p.numel() for p in m1.parameters()), 12872425)


if __name__ == "__main__":
    unittest.main()
