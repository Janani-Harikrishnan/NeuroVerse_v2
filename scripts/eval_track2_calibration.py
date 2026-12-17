#!/usr/bin/env python3
"""Evaluate ECE and Brier calibration on Track 2 six-client models (BraTS-Africa & BraTS21)."""

from __future__ import annotations

import gc
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from monai.inferers import sliding_window_inference
from torch.utils.data import DataLoader
from tqdm import tqdm

PROJECT_ROOT = Path("/home/janani/Projects/Neuroverse")
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from experiments.phase8.run_phase8 import load_phase8_config
from federated.models.unet_fl import build_fl_model
from federated.phase6.calibration import compute_ece_and_brier
from federated.phase8.manifest_dataset import Phase8ManifestDataset


@torch.no_grad()
def eval_cal(ckpt_path: Path, model_cfg: dict[str, Any], manifest_path: Path, device: torch.device, label: str) -> pd.DataFrame:
    ds = Phase8ManifestDataset(manifest_path, mode="eval", require_valid_masks=True, verify_paths_exist=True, seed=42)
    loader = DataLoader(ds, batch_size=1, shuffle=False, num_workers=4, pin_memory=True)
    m = build_fl_model("fedavg", model_cfg).to(device)
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    m.load_state_dict(ckpt["model_state_dict"], strict=True)
    m.eval()
    amp_dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    rows = []
    for batch in tqdm(loader, desc=f"[Cal {label}]", unit="pt", dynamic_ncols=True):
        pid = str(batch["patient_id"][0])
        img = batch["image"].to(device, non_blocking=True)
        gt = batch["seg"].squeeze(0).numpy().astype(np.uint8)
        with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=(device.type == "cuda")):
            logits = sliding_window_inference(img, (96, 96, 96), 4, m, overlap=0.25, mode="gaussian")
            probs = torch.softmax(logits.float(), dim=1).squeeze(0).cpu().numpy().astype(np.float32)
        pred = np.argmax(probs, axis=0).astype(np.uint8)
        ece, brier = compute_ece_and_brier(probs, gt, (gt > 0) | (pred > 0), n_bins=15)
        rows.append({"patient_id": pid, "ece": round(float(ece), 6), "brier_score": round(float(brier), 6)})
    del m, ckpt
    gc.collect()
    torch.cuda.empty_cache()
    return pd.DataFrame(rows)


def main() -> None:
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    cfg = load_phase8_config(PROJECT_ROOT / "configs/phase8/phase8_base.yaml")
    all_cns = PROJECT_ROOT / "dataset/phase8_manifests/africa_test_all_cns.csv"
    glioma_ids = set(pd.read_csv(PROJECT_ROOT / "dataset/phase8_manifests/africa_test_glioma.csv")["patient_id"].astype(str))

    models = [
        ("FedAvg (6C, s42)", PROJECT_ROOT / "results/phase8/checkpoints/phase8_fedavg_combined_non_iid_seed42/best_model.pt"),
        ("FedProx (6C, s42)", PROJECT_ROOT / "results/phase8/checkpoints/phase8_fedprox_combined_non_iid_seed42/best_model.pt"),
        ("SCAFFOLD (6C, s42)", PROJECT_ROOT / "results/phase8/checkpoints/phase8_scaffold_combined_non_iid_seed42/best_model.pt"),
        ("DDPF-Lite (6C, s42)", PROJECT_ROOT / "results/phase8/checkpoints/phase8_ddpf_lite_combined_non_iid_seed42/best_model.pt"),
        ("DDPF-Neuro v2 R1 (6C, s42)", PROJECT_ROOT / "results/phase8/checkpoints/phase8_ddpf_v2_r1_combined_non_iid_seed42/best_model.pt"),
        ("Local-Only C6 (s42)", PROJECT_ROOT / "results/phase8/checkpoints/phase8_local_only_c6_seed42/best_model.pt"),
    ]
    out_rows = []
    for name, ckpt in models:
        df = eval_cal(ckpt, cfg["model"], all_cns, device, name)
        for cohort, sub in (("Glioma_only", df[df["patient_id"].isin(glioma_ids)]), ("All_CNS", df)):
            out_rows.append(
                {
                    "method": name,
                    "cohort": cohort,
                    "n_patients": int(len(sub)),
                    "ece_mean": round(float(sub["ece"].mean()), 4),
                    "ece_std": round(float(sub["ece"].std(ddof=1)), 4),
                    "brier_mean": round(float(sub["brier_score"].mean()), 4),
                    "brier_std": round(float(sub["brier_score"].std(ddof=1)), 4),
                }
            )
    out = pd.DataFrame(out_rows)
    out.to_csv(PROJECT_ROOT / "results/phase8/tables/track2_africa_calibration.csv", index=False)
    print(out.to_string(index=False))


if __name__ == "__main__":
    main()
