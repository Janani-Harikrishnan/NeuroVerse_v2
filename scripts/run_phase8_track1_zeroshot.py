#!/usr/bin/env python3
"""Step 5 (Track 1): Zero-Shot External Evaluation of Frozen Phase 3 & Phase 6 Checkpoints on BraTS-Africa.

Read-only on frozen Phase 3 & Phase 6 checkpoints. Never modifies existing models or runs training.
Runs single-pass sliding-window inference on africa_test_all_cns (n=37, containing africa_test_glioma n=24
as a strict subset), recording WT/TC/ET/mean Dice, IoU, Precision, Recall, HD95, empty mismatches, ECE, and Brier.
"""

from __future__ import annotations

import gc
import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
import yaml
from monai.inferers import sliding_window_inference
from torch.utils.data import DataLoader
from tqdm import tqdm

PROJECT_ROOT = Path("/home/janani/Projects/Neuroverse")
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from centralized.evaluation.metrics import REGIONS, evaluate_patient_mask
from centralized.models.architectures import build_model
from federated.models.unet_fl import build_fl_model
from federated.phase6.calibration import compute_ece_and_brier
from federated.phase8.manifest_dataset import Phase8ManifestDataset


def _summarize_patient_df(df: pd.DataFrame) -> dict[str, Any]:
    out: dict[str, Any] = {"num_patients": int(len(df))}
    for reg in REGIONS:
        for m in ("dice", "iou", "precision", "recall", "hd95"):
            col = f"{reg}_{m}"
            vals = df[col].dropna()
            out[f"{col}_mean"] = round(float(vals.mean()), 4) if len(vals) > 0 else float("nan")
            out[f"{col}_std"] = round(float(vals.std(ddof=1)), 4) if len(vals) > 1 else float("nan")
        out[f"{reg}_hd95_valid_cases"] = int(df[f"{reg}_hd95"].notna().sum())
        out[f"{reg}_empty_mismatch_cases"] = int(df[f"{reg}_empty_mismatch"].sum())
    for col in ("mean_dice", "mean_iou", "mean_precision", "mean_recall", "mean_hd95", "ece", "brier_score"):
        vals = df[col].dropna()
        out[f"{col}_mean"] = round(float(vals.mean()), 4) if len(vals) > 0 else float("nan")
        out[f"{col}_std"] = round(float(vals.std(ddof=1)), 4) if len(vals) > 1 else float("nan")
    return out


def _build_checkpoint_registry() -> list[dict[str, Any]]:
    entries: list[dict[str, Any]] = []
    with open(PROJECT_ROOT / "configs/centralized/unet3d.yaml", "r", encoding="utf-8") as f:
        u_cfg = yaml.safe_load(f)["model"]
    with open(PROJECT_ROOT / "configs/centralized/segresnet.yaml", "r", encoding="utf-8") as f:
        s_cfg = yaml.safe_load(f)["model"]
    with open(PROJECT_ROOT / "configs/phase6/phase6_base.yaml", "r", encoding="utf-8") as f:
        p6_cfg = yaml.safe_load(f)["model"]

    entries.append(
        {
            "model_tag": "phase3_centralized_unet3d_seed42",
            "family": "Centralized_3DUNet",
            "source_phase": "Phase3",
            "source_scenario": "centralized",
            "seed": 42,
            "arch": "unet3d",
            "model_cfg": u_cfg,
            "ckpt_path": PROJECT_ROOT / "results/checkpoints/centralized/unet3d_seed42/best_model.pt",
        }
    )
    entries.append(
        {
            "model_tag": "phase3_centralized_segresnet_seed42",
            "family": "Centralized_SegResNet",
            "source_phase": "Phase3",
            "source_scenario": "centralized",
            "seed": 42,
            "arch": "segresnet",
            "model_cfg": s_cfg,
            "ckpt_path": PROJECT_ROOT / "results/checkpoints/centralized/segresnet_seed42/best_model.pt",
        }
    )

    p6_specs = [
        ("FedAvg", "matched_fedavg", "combined_non_iid", (42, 43, 44)),
        ("FedProx", "matched_fedprox", "combined_non_iid", (42, 43, 44)),
        ("SCAFFOLD", "matched_scaffold_corrected", "combined_non_iid", (42, 43, 44)),
        ("DDPF-Neuro_v1", "matched_ddpf_neuro", "combined_non_iid", (42, 43, 44)),
        ("FedAvg", "matched_fedavg", "iid", (42,)),
        ("FedProx", "matched_fedprox", "iid", (42,)),
        ("SCAFFOLD", "matched_scaffold_corrected", "iid", (42,)),
        ("DDPF-Neuro_v1", "matched_ddpf_neuro", "iid", (42,)),
    ]
    for fam, prefix, sc, seeds in p6_specs:
        for seed in seeds:
            ckpt = PROJECT_ROOT / f"results/phase6/checkpoints/{prefix}_{sc}_seed{seed}/best_model.pt"
            if ckpt.is_file():
                entries.append(
                    {
                        "model_tag": f"phase6_{prefix}_{sc}_seed{seed}",
                        "family": fam,
                        "source_phase": "Phase6",
                        "source_scenario": sc,
                        "seed": seed,
                        "arch": "fl_unet3d",
                        "model_cfg": p6_cfg,
                        "ckpt_path": ckpt,
                    }
                )
    return entries


@torch.no_grad()
def evaluate_single_checkpoint(
    entry: dict[str, Any],
    loader: DataLoader,
    meta_df: pd.DataFrame,
    device: torch.device,
) -> pd.DataFrame:
    if entry["arch"] == "fl_unet3d":
        model = build_fl_model("fedavg", entry["model_cfg"])
    else:
        model = build_model(entry["model_cfg"])

    ckpt = torch.load(entry["ckpt_path"], map_location="cpu", weights_only=False)
    sd = ckpt["model_state_dict"] if isinstance(ckpt, dict) and "model_state_dict" in ckpt else ckpt
    model.load_state_dict(sd, strict=True)
    model = model.to(device)
    model.eval()

    amp_dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    meta_lookup = meta_df.set_index("patient_id")[["centre", "diagnosis"]].to_dict(orient="index")

    rows: list[dict[str, Any]] = []
    for batch in tqdm(loader, desc=f"[Track1 | {entry['model_tag']}]", unit="pt", dynamic_ncols=True):
        pid = str(batch["patient_id"][0])
        img = batch["image"].to(device, non_blocking=True)
        gt_np = batch["seg"].squeeze(0).numpy().astype(np.uint8)

        with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=(device.type == "cuda")):
            logits = sliding_window_inference(
                inputs=img,
                roi_size=(96, 96, 96),
                sw_batch_size=4,
                predictor=model,
                overlap=0.25,
                mode="gaussian",
            )
            probs = torch.softmax(logits.float(), dim=1).squeeze(0).cpu().numpy().astype(np.float32)

        pred_np = np.argmax(probs, axis=0).astype(np.uint8)
        m = evaluate_patient_mask(pred_np, gt_np, compute_hd=True)
        support = (gt_np > 0) | (pred_np > 0)
        ece, brier = compute_ece_and_brier(probs, gt_np, support, n_bins=15)

        m["patient_id"] = pid
        m["centre"] = meta_lookup[pid]["centre"]
        m["diagnosis"] = meta_lookup[pid]["diagnosis"]
        m["ece"] = round(float(ece), 6)
        m["brier_score"] = round(float(brier), 6)
        m["model_tag"] = entry["model_tag"]
        m["family"] = entry["family"]
        m["source_scenario"] = entry["source_scenario"]
        m["seed"] = entry["seed"]
        rows.append(m)

    del model, ckpt, sd
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()

    return pd.DataFrame(rows).sort_values("patient_id").reset_index(drop=True)


def main() -> None:
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU required for Track 1 zero-shot evaluation.")
    device = torch.device("cuda:0")

    out_dir = PROJECT_ROOT / "results/phase8/track1_zeroshot"
    pp_dir = out_dir / "per_patient"
    pp_dir.mkdir(parents=True, exist_ok=True)

    all_cns_manifest = PROJECT_ROOT / "dataset/phase8_manifests/africa_test_all_cns.csv"
    glioma_manifest = PROJECT_ROOT / "dataset/phase8_manifests/africa_test_glioma.csv"
    all_cns_df = pd.read_csv(all_cns_manifest)
    glioma_ids = set(pd.read_csv(glioma_manifest)["patient_id"].astype(str))
    assert glioma_ids.issubset(set(all_cns_df["patient_id"].astype(str)))

    ds = Phase8ManifestDataset(all_cns_manifest, mode="eval", require_valid_masks=True, verify_paths_exist=True, seed=42)
    loader = DataLoader(ds, batch_size=1, shuffle=False, num_workers=4, pin_memory=True, persistent_workers=False)

    registry = _build_checkpoint_registry()
    summary_rows: list[dict[str, Any]] = []
    centre_rows: list[dict[str, Any]] = []

    t0 = time.time()
    for entry in registry:
        tag = entry["model_tag"]
        pp_path = pp_dir / f"{tag}_all_cns.csv"
        if pp_path.exists():
            df = pd.read_csv(pp_path)
        else:
            df = evaluate_single_checkpoint(entry, loader, all_cns_df, device)
            df.to_csv(pp_path, index=False)

        for cohort_name, sub_df in (
            ("Glioma_only", df[df["patient_id"].isin(glioma_ids)]),
            ("All_CNS", df),
            ("OtherNeoplasms", df[~df["patient_id"].isin(glioma_ids)]),
        ):
            s = _summarize_patient_df(sub_df)
            s.update(
                {
                    "model_tag": tag,
                    "family": entry["family"],
                    "source_phase": entry["source_phase"],
                    "source_scenario": entry["source_scenario"],
                    "seed": entry["seed"],
                    "cohort": cohort_name,
                }
            )
            summary_rows.append(s)

        for cohort_name, sub_df in (("Glioma_only", df[df["patient_id"].isin(glioma_ids)]), ("All_CNS", df)):
            for centre_name, cdf in sub_df.groupby("centre"):
                cs = _summarize_patient_df(cdf)
                cs.update(
                    {
                        "model_tag": tag,
                        "family": entry["family"],
                        "source_scenario": entry["source_scenario"],
                        "seed": entry["seed"],
                        "cohort": cohort_name,
                        "centre": centre_name,
                    }
                )
                centre_rows.append(cs)

    summary_df = pd.DataFrame(summary_rows)
    summary_df.to_csv(out_dir / "track1_zeroshot_summary.csv", index=False)
    centre_df = pd.DataFrame(centre_rows)
    centre_df.to_csv(out_dir / "track1_zeroshot_by_centre.csv", index=False)

    # Multi-seed aggregation for Phase 6 combined_non_iid
    p6_comb = summary_df[
        (summary_df["source_phase"] == "Phase6") & (summary_df["source_scenario"] == "combined_non_iid")
    ]
    agg_rows: list[dict[str, Any]] = []
    for (fam, cohort), g in p6_comb.groupby(["family", "cohort"]):
        agg_rows.append(
            {
                "family": fam,
                "cohort": cohort,
                "n_seeds": int(len(g)),
                "mean_dice_mean": round(float(g["mean_dice_mean"].mean()), 4),
                "mean_dice_std": round(float(g["mean_dice_mean"].std(ddof=1)), 4) if len(g) > 1 else float("nan"),
                "WT_dice_mean": round(float(g["WT_dice_mean"].mean()), 4),
                "TC_dice_mean": round(float(g["TC_dice_mean"].mean()), 4),
                "ET_dice_mean": round(float(g["ET_dice_mean"].mean()), 4),
                "mean_hd95_mean": round(float(g["mean_hd95_mean"].mean()), 4),
                "ece_mean": round(float(g["ece_mean"].mean()), 4),
                "brier_mean": round(float(g["brier_score_mean"].mean()), 4),
            }
        )
    agg_df = pd.DataFrame(agg_rows)
    agg_df.to_csv(out_dir / "track1_zeroshot_multiseed_agg.csv", index=False)

    print(f"TRACK 1 ZERO-SHOT COMPLETE in {time.time() - t0:.1f}s ({len(registry)} checkpoints)")
    print(agg_df.to_string(index=False))


if __name__ == "__main__":
    main()
