"""Unit tests for Phase 4 federated algorithms (FedAvg, FedProx, SCAFFOLD, FedBN)."""

from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

import pandas as pd
import torch
from flwr.app import ArrayRecord, ConfigRecord, Message, MetricRecord, RecordDict
from flwr.common import Metadata
from torch.utils.data import DataLoader, TensorDataset

PROJECT_ROOT = Path("/home/janani/Projects/Neuroverse")
sys.path.insert(0, str(PROJECT_ROOT))

from federated.models.unet_fl import build_fl_model  # noqa: E402
from federated.strategies.algorithms import (  # noqa: E402
    NeuroverseFedAvg,
    NeuroverseFedProx,
    NeuroverseScaffold,
)
from federated.training.local_trainer import (  # noqa: E402
    compute_proximal_term,
    run_local_training,
)
from federated.utils.state import (  # noqa: E402
    atomic_torch_save,
    get_bn_parameter_keys,
    get_trainable_param_names,
    merge_fedbn_state_dict,
    set_fl_seeds,
    split_fedbn_state_dict,
)


def _dummy_seg_loader() -> DataLoader:
    x = torch.randn(2, 4, 32, 32, 32)
    y = torch.randint(0, 4, (2, 32, 32, 32))

    class _DictLoader:
        def __init__(self) -> None:
            self.batches = [{"image": x, "seg": y}]

        def __iter__(self):
            return iter(self.batches)

        def __len__(self):
            return 1

    return _DictLoader()  # type: ignore[return-value]


def _make_reply_msg(
    sd: dict[str, torch.Tensor], num_examples: int, extra: dict | None = None
) -> Message:
    rd = RecordDict(
        {
            "arrays": ArrayRecord(sd),
            "metrics": MetricRecord({"num-examples": num_examples}),
        }
    )
    if extra:
        for k, v in extra.items():
            rd[k] = v
    req = Message(content=RecordDict(), dst_node_id=1, message_type="train")
    return Message(content=rd, reply_to=req)


class TestFederatedAlgorithms(unittest.TestCase):
    """Verify FedAvg, FedProx, SCAFFOLD, FedBN math, state isolation, and checkpoints."""

    def test_01_fedavg_weighted_aggregation(self) -> None:
        strat = NeuroverseFedAvg(min_train_nodes=2, min_available_nodes=2)
        sd1 = {"w": torch.tensor([1.0, 2.0])}
        sd2 = {"w": torch.tensor([5.0, 6.0])}
        m1 = _make_reply_msg(sd1, 30)
        m2 = _make_reply_msg(sd2, 70)
        agg_rec, _ = strat.aggregate_train(1, [m1, m2])
        self.assertIsNotNone(agg_rec)
        agg_sd = agg_rec.to_torch_state_dict()
        expected = 0.3 * sd1["w"] + 0.7 * sd2["w"]
        self.assertTrue(torch.allclose(agg_sd["w"], expected, atol=1e-6))

    def test_02_fedprox_proximal_term_exact(self) -> None:
        lin = torch.nn.Linear(3, 2, bias=False)
        with torch.no_grad():
            lin.weight.copy_(torch.tensor([[1.0, 2.0, 3.0], [0.0, -1.0, 1.0]]))
        g_ref = {"weight": lin.weight.detach().float().clone()}
        self.assertAlmostEqual(float(compute_proximal_term(lin, g_ref)), 0.0, places=6)

        with torch.no_grad():
            lin.weight.add_(2.0)  # 6 entries shifted by +2 -> sum(diff^2) = 24 -> 0.5*24 = 12
        self.assertAlmostEqual(float(compute_proximal_term(lin, g_ref)), 12.0, places=5)

        prox_strat = NeuroverseFedProx(proximal_mu=0.05)
        self.assertEqual(prox_strat.proximal_mu, 0.05)

    def test_03_scaffold_control_variate_updates_and_invariant(self) -> None:
        tiny_cfg = {
            "seed": 42,
            "model": {"name": "unet3d", "in_channels": 4, "out_channels": 4, "channels": [4, 8], "strides": [2], "num_res_units": 1},
            "loss": {"lambda_dice": 1.0, "lambda_ce": 1.0},
            "training": {"local_epochs": 1, "lr": 1e-3, "use_amp": False, "grad_clip_norm": 1.0},
        }
        m_a = build_fl_model("scaffold", tiny_cfg["model"])
        m_b = build_fl_model("scaffold", tiny_cfg["model"])
        m_b.load_state_dict(m_a.state_dict())

        t_names = get_trainable_param_names(m_a)
        c_srv = {k: torch.zeros_like(m_a.state_dict()[k], dtype=torch.float32) for k in t_names}
        c_loc_a = {k: torch.zeros_like(v) for k, v in c_srv.items()}
        c_loc_b = {k: torch.zeros_like(v) for k, v in c_srv.items()}

        res_a = run_local_training(
            m_a, "scaffold", "C1", 1, _dummy_seg_loader(), None, tiny_cfg, torch.device("cpu"),
            c_server=c_srv, c_local=c_loc_a, show_progress=False,
        )
        res_b = run_local_training(
            m_b, "scaffold", "C2", 1, _dummy_seg_loader(), None, tiny_cfg, torch.device("cpu"),
            c_server=c_srv, c_local=c_loc_b, show_progress=False,
        )

        # Verify delta_c == c_local_new - c_local
        for k in t_names:
            self.assertTrue(torch.allclose(res_a["delta_c"][k], res_a["c_local_new"][k] - c_loc_a[k]))

        strat = NeuroverseScaffold(initial_c_server=c_srv, num_total_clients=2, min_train_nodes=2, min_available_nodes=2)
        msg_a = _make_reply_msg(res_a["upload_state_dict"], 10, {"delta_c": ArrayRecord(res_a["delta_c"])})
        msg_b = _make_reply_msg(res_b["upload_state_dict"], 10, {"delta_c": ArrayRecord(res_b["delta_c"])})
        strat.aggregate_train(1, [msg_a, msg_b])

        # Exact invariant: c_server == mean(c_local_a_new, c_local_b_new)
        for k in t_names:
            expected_c = 0.5 * (res_a["c_local_new"][k] + res_b["c_local_new"][k])
            self.assertTrue(torch.allclose(strat.c_server[k], expected_c, atol=1e-6))

    def test_04_fedbn_local_bn_preservation(self) -> None:
        tiny_cfg = {
            "seed": 42,
            "model": {"name": "unet3d", "in_channels": 4, "out_channels": 4, "channels": [4, 8], "strides": [2], "num_res_units": 1},
            "loss": {"lambda_dice": 1.0, "lambda_ce": 1.0},
            "training": {"local_epochs": 1, "lr": 1e-3, "use_amp": False, "grad_clip_norm": 1.0},
        }
        m = build_fl_model("fedbn", tiny_cfg["model"])
        bn_keys = get_bn_parameter_keys(m)
        self.assertGreater(len(bn_keys), 0)
        non_bn_init, bn_init = split_fedbn_state_dict(m.state_dict(), bn_keys)

        res = run_local_training(
            m, "fedbn", "C1", 1, _dummy_seg_loader(), None, tiny_cfg, torch.device("cpu"),
            bn_local_sd=bn_init, show_progress=False,
        )
        # Upload must contain ONLY non-BN keys
        self.assertEqual(set(res["upload_state_dict"].keys()), set(non_bn_init.keys()))
        for k in bn_keys:
            self.assertNotIn(k, res["upload_state_dict"])
            self.assertIn(k, res["bn_state_dict"])
        # Running stats must update locally
        rm_key = next(k for k in bn_keys if k.endswith("running_mean"))
        self.assertFalse(torch.allclose(res["bn_state_dict"][rm_key], bn_init[rm_key]))

        merged = merge_fedbn_state_dict(res["upload_state_dict"], res["bn_state_dict"])
        self.assertEqual(set(merged.keys()), set(m.state_dict().keys()))

    def test_05_no_val_or_test_leakage_in_fl_clients(self) -> None:
        splits_dir = PROJECT_ROOT / "dataset" / "splits"
        train_ids = set(pd.read_csv(splits_dir / "train_patients.csv")["patient_id"])
        val_ids = set(pd.read_csv(splits_dir / "val_patients.csv")["patient_id"])
        test_ids = set(pd.read_csv(splits_dir / "test_patients.csv")["patient_id"])
        for scen in ("iid", "quantity_skew", "tumour_burden_skew", "region_skew", "combined_non_iid"):
            seen = set()
            for k in range(1, 6):
                ids = set(pd.read_csv(PROJECT_ROOT / "dataset" / "clients" / scen / f"C{k}.csv")["patient_id"])
                self.assertEqual(len(ids & val_ids), 0)
                self.assertEqual(len(ids & test_ids), 0)
                self.assertEqual(len(seen & ids), 0)
                seen |= ids
            self.assertEqual(seen, train_ids)

    def test_06_checkpoint_atomic_save_load_and_determinism(self) -> None:
        set_fl_seeds(42)
        t1 = torch.randn(3, 3)
        set_fl_seeds(42)
        t2 = torch.randn(3, 3)
        self.assertTrue(torch.equal(t1, t2))
        with tempfile.TemporaryDirectory() as tmpdir:
            p = Path(tmpdir) / "ckpt.pt"
            atomic_torch_save({"tensor": t1, "round": 3}, p)
            loaded = torch.load(p, map_location="cpu", weights_only=True)
            self.assertTrue(torch.equal(t1, loaded["tensor"]))
            self.assertEqual(loaded["round"], 3)


if __name__ == "__main__":
    unittest.main()
