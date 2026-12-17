"""Unit tests for Phase 3 centralized models, losses, and BraTS region metrics."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np
import torch

PROJECT_ROOT = Path("/home/janani/Projects/Neuroverse")
sys.path.insert(0, str(PROJECT_ROOT))

from centralized.evaluation.metrics import (  # noqa: E402
    compute_binary_region_metrics,
    evaluate_patient_mask,
    labels_to_brats_regions,
)
from centralized.models.architectures import build_model  # noqa: E402
from centralized.training.losses import build_loss  # noqa: E402


class TestCentralizedComponents(unittest.TestCase):
    """Verify architectures, loss formulation, region mapping, and empty-region conventions."""

    def test_unet3d_and_segresnet_forward_shapes(self) -> None:
        x = torch.randn(1, 4, 64, 64, 64)
        for name in ("unet3d", "segresnet"):
            model = build_model({"name": name, "in_channels": 4, "out_channels": 4})
            y = model(x)
            self.assertEqual(y.shape, (1, 4, 64, 64, 64))
            self.assertTrue(torch.isfinite(y).all())

    def test_dice_ce_loss_finite(self) -> None:
        loss_fn = build_loss({"lambda_dice": 1.0, "lambda_ce": 1.0})
        logits = torch.randn(2, 4, 32, 32, 32, requires_grad=True)
        target = torch.randint(0, 4, (2, 32, 32, 32))
        loss = loss_fn(logits, target)
        self.assertTrue(torch.isfinite(loss))
        loss.backward()
        self.assertIsNotNone(logits.grad)

    def test_brats_region_mapping(self) -> None:
        mask = np.array([[[0, 1, 2, 3]]], dtype=np.uint8)
        regs = labels_to_brats_regions(mask)
        self.assertEqual(regs["WT"].astype(int).tolist(), [[[0, 1, 1, 1]]])
        self.assertEqual(regs["TC"].astype(int).tolist(), [[[0, 1, 0, 1]]])
        self.assertEqual(regs["ET"].astype(int).tolist(), [[[0, 0, 0, 1]]])

    def test_empty_region_conventions(self) -> None:
        empty = np.zeros((8, 8, 8), dtype=bool)
        non_empty = np.zeros((8, 8, 8), dtype=bool)
        non_empty[2:4, 2:4, 2:4] = True

        both_empty = compute_binary_region_metrics(empty, empty, compute_hd=True)
        self.assertEqual(both_empty["dice"], 1.0)
        self.assertEqual(both_empty["iou"], 1.0)
        self.assertEqual(both_empty["hd95"], 0.0)

        one_empty = compute_binary_region_metrics(non_empty, empty, compute_hd=True)
        self.assertEqual(one_empty["dice"], 0.0)
        self.assertEqual(one_empty["iou"], 0.0)
        self.assertTrue(np.isnan(one_empty["hd95"]))

    def test_perfect_match_metrics(self) -> None:
        gt = np.zeros((16, 16, 16), dtype=np.uint8)
        gt[3:8, 3:8, 3:8] = 2
        gt[4:7, 4:7, 4:7] = 1
        gt[5:6, 5:6, 5:6] = 3
        m = evaluate_patient_mask(gt, gt, compute_hd=True)
        self.assertEqual(m["WT_dice"], 1.0)
        self.assertEqual(m["TC_dice"], 1.0)
        self.assertEqual(m["ET_dice"], 1.0)
        self.assertEqual(m["WT_hd95"], 0.0)
        self.assertEqual(m["mean_dice"], 1.0)

    def test_dataset_and_patch_collate(self) -> None:
        from centralized.training.dataset import BraTSNPZDataset, collate_patch_batch

        ds = BraTSNPZDataset(
            manifest_csv=PROJECT_ROOT / "dataset" / "splits" / "train_patients.csv",
            data_dir=PROJECT_ROOT / "dataset" / "preprocessed" / "train",
            mode="train",
            patch_size=(96, 96, 96),
            patches_per_load=2,
            seed=42,
        )
        self.assertEqual(len(ds), 876)
        sample = ds[0]
        self.assertEqual(tuple(sample["image"].shape), (2, 4, 96, 96, 96))
        self.assertEqual(tuple(sample["seg"].shape), (2, 96, 96, 96))
        batch = collate_patch_batch([sample])
        self.assertEqual(tuple(batch["image"].shape), (2, 4, 96, 96, 96))
        self.assertEqual(tuple(batch["seg"].shape), (2, 96, 96, 96))


if __name__ == "__main__":
    unittest.main()
