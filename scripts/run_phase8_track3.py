#!/usr/bin/env python3
"""Step 7 (Track 3): Cross-Domain Heterogeneity & Personalization Matrix (5 Scenarios + C6).

Runs remaining 4 scenarios (iid, quantity_skew, tumour_burden_skew, region_skew)
plus loads combined_non_iid from Track 2, enforcing validate_client_matched_eligibility:
  - Strictly FORBIDS client-matched test_188 subsetting on iid and quantity_skew.
  - Evaluates client-matched Global vs Ditto Personalized cohorts on
    tumour_burden_skew, region_skew, and combined_non_iid, plus C6 Africa test across all scenarios.
"""

from __future__ import annotations

import argparse
import copy
import gc
import json
import shutil
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch

PROJECT_ROOT = Path("/home/janani/Projects/Neuroverse")
for _p in (str(PROJECT_ROOT), str(PROJECT_ROOT / "scripts")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from experiments.phase8.run_phase8 import load_phase8_config
from federated.models.unet_fl import build_fl_model
from federated.phase8.runner import (
    _evaluate_manifest,
    run_phase8_experiment,
    validate_client_matched_eligibility,
)
from run_phase8_track2 import ALGO_CONFIGS, ensure_all_cns_eval


def build_client_matched_test_subcohorts(scenario: str) -> dict[str, pd.DataFrame]:
    """Deterministically assign BraTS21 test_188 to nearest training client feature centroid.

    Strictly checks validate_client_matched_eligibility(scenario) first so IID and
    quantity_skew are rejected programmatically. Uses only training-client centroids.
    """
    validate_client_matched_eligibility(scenario)
    test_raw = pd.read_csv(PROJECT_ROOT / "dataset/splits/test_patients.csv")
    b21_test_man = pd.read_csv(PROJECT_ROOT / "dataset/phase8_manifests/brats21_test.csv")

    # Compute prop_label_1, prop_label_2, prop_label_4, log_tvox on test_raw (purely metadata from Phase 1B)
    tv = np.maximum(test_raw["tumor_voxels"].to_numpy(dtype=np.float64), 1.0)
    test_feats = pd.DataFrame(
        {
            "patient_id": test_raw["patient_id"].astype(str),
            "log_tvox": np.log1p(tv),
            "prop_label_1": test_raw["count_label_1"].to_numpy(dtype=np.float64) / tv,
            "prop_label_2": test_raw["count_label_2"].to_numpy(dtype=np.float64) / tv,
            "prop_label_4": test_raw["count_label_4"].to_numpy(dtype=np.float64) / tv,
        }
    )

    if scenario == "tumour_burden_skew":
        feat_cols = ["log_tvox"]
    elif scenario == "region_skew":
        feat_cols = ["prop_label_1", "prop_label_2", "prop_label_4"]
    else:
        feat_cols = ["log_tvox", "prop_label_1", "prop_label_2", "prop_label_4"]

    tr_dfs = [pd.read_csv(PROJECT_ROOT / "dataset/clients" / scenario / f"C{k}.csv") for k in range(1, 6)]
    tr_all = pd.concat(tr_dfs, ignore_index=True)
    tr_all["log_tvox"] = np.log1p(np.maximum(tr_all["tumor_voxels"].to_numpy(dtype=np.float64), 1.0))

    mu = tr_all[feat_cols].mean()
    sd = tr_all[feat_cols].std().replace(0.0, 1.0)

    centroids = []
    for k, cdf in enumerate(tr_dfs, start=1):
        cdf = cdf.copy()
        cdf["log_tvox"] = np.log1p(np.maximum(cdf["tumor_voxels"].to_numpy(dtype=np.float64), 1.0))
        z = ((cdf[feat_cols] - mu) / sd).mean().to_numpy(dtype=np.float64)
        centroids.append((f"C{k}", z))

    test_z = ((test_feats[feat_cols] - mu) / sd).to_numpy(dtype=np.float64)
    assigned_clients = []
    for vec in test_z:
        best_cid = min(centroids, key=lambda item: float(np.sum((vec - item[1]) ** 2)))[0]
        assigned_clients.append(best_cid)
    test_feats["matched_client"] = assigned_clients

    merged = b21_test_man.merge(test_feats[["patient_id", "matched_client"]], on="patient_id", how="inner")
    out: dict[str, pd.DataFrame] = {}
    for k in range(1, 6):
        cid = f"C{k}"
        out[cid] = merged[merged["matched_client"] == cid].drop(columns=["matched_client"]).reset_index(drop=True)
    return out


def evaluate_client_matched_for_run(
    cfg: dict[str, Any],
    algorithm: str,
    scenario: str,
    seed: int,
    run_name: str,
) -> list[dict[str, Any]]:
    """Evaluate Global vs Personalized on eligible client-matched cohorts (C1..C5 matched + C6 Africa)."""
    validate_client_matched_eligibility(scenario)
    ckpt_root = Path(cfg["paths"]["checkpoint_dir"]) / run_name
    log_root = Path(cfg["paths"]["log_dir"]) / run_name
    cm_csv = log_root / "client_matched_comparison.csv"
    if cm_csv.exists():
        return pd.read_csv(cm_csv).to_dict(orient="records")

    subcohorts = build_client_matched_test_subcohorts(scenario)
    g_b21_df = pd.read_csv(log_root / "global_test_brats2021_per_patient.csv")
    g_afr_df = pd.read_csv(log_root / "global_test_brats_africa_per_patient.csv")
    g_b21_map = g_b21_df.set_index("patient_id")

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    rows: list[dict[str, Any]] = []
    pers_dir = ckpt_root / "best_client_states"

    for k in range(1, 6):
        cid = f"C{k}"
        cdf = subcohorts[cid]
        pids = cdf["patient_id"].astype(str).tolist()
        g_sub = g_b21_map.loc[pids]
        g_dice = round(float(g_sub["mean_dice"].mean()), 4)
        g_hd95 = round(float(g_sub["mean_hd95"].dropna().mean()), 4) if g_sub["mean_hd95"].notna().any() else float("nan")

        p_dice = float("nan")
        p_hd95 = float("nan")
        p_ckpt = pers_dir / f"{cid}_personalized.pt"
        if p_ckpt.is_file() and len(cdf) > 0:
            pm = build_fl_model("fedavg", cfg["model"])
            pm.load_state_dict(torch.load(p_ckpt, map_location="cpu", weights_only=True), strict=True)
            _, psum = _evaluate_manifest(pm, cdf, cfg, device, compute_hd=True, desc=f"[{run_name}] Matched {cid}")
            p_dice = float(psum["mean_dice_mean"])
            p_hd95 = float(psum["mean_hd95_mean"])
            del pm
            gc.collect()
            if device.type == "cuda":
                torch.cuda.empty_cache()

        rows.append(
            {
                "scenario": scenario,
                "algorithm": algorithm,
                "seed": seed,
                "client_id": cid,
                "matched_n": int(len(cdf)),
                "global_matched_dice": g_dice,
                "global_matched_hd95": g_hd95,
                "pers_matched_dice": p_dice,
                "pers_matched_hd95": p_hd95,
                "delta_pers_minus_global": round(p_dice - g_dice, 4) if np.isfinite(p_dice) else float("nan"),
            }
        )

    # C6 Africa test (glioma)
    with open(log_root / "run_summary.json", "r", encoding="utf-8") as f:
        rsum = json.load(f)
    g6_dice = round(float(g_afr_df["mean_dice"].mean()), 4)
    g6_hd95 = round(float(g_afr_df["mean_hd95"].dropna().mean()), 4)
    p6_sum = rsum.get("personalized_results", {}).get("C6_africa", {})
    p6_dice = float(p6_sum.get("mean_dice_mean", float("nan")))
    p6_hd95 = float(p6_sum.get("mean_hd95_mean", float("nan")))
    rows.append(
        {
            "scenario": scenario,
            "algorithm": algorithm,
            "seed": seed,
            "client_id": "C6",
            "matched_n": int(len(g_afr_df)),
            "global_matched_dice": g6_dice,
            "global_matched_hd95": g6_hd95,
            "pers_matched_dice": p6_dice,
            "pers_matched_hd95": p6_hd95,
            "delta_pers_minus_global": round(p6_dice - g6_dice, 4) if np.isfinite(p6_dice) else float("nan"),
        }
    )

    pd.DataFrame(rows).to_csv(cm_csv, index=False)
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description="Execute Phase 8 Track 3 Heterogeneity & Personalization Matrix.")
    parser.add_argument(
        "--scenarios",
        type=str,
        nargs="+",
        default=["iid", "quantity_skew", "tumour_burden_skew", "region_skew", "combined_non_iid"],
    )
    parser.add_argument("--algos", type=str, nargs="+", default=["fedavg", "ddpf_lite", "ddpf_v2_r1"])
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    m_root = PROJECT_ROOT / "dataset/phase8_manifests"
    val_manifests = {
        "brats2021": m_root / "brats21_val.csv",
        "brats_africa": m_root / "africa_val_glioma.csv",
    }
    test_manifests = {
        "brats2021": m_root / "brats21_test.csv",
        "brats_africa": m_root / "africa_test_glioma.csv",
    }

    out_dir = PROJECT_ROOT / "results/phase8/track3"
    out_dir.mkdir(parents=True, exist_ok=True)
    all_rows: list[dict[str, Any]] = []
    matched_rows: list[dict[str, Any]] = []

    for sc in args.scenarios:
        sc_dir = m_root / "scenarios" / sc
        client_manifests = {f"C{k}": sc_dir / f"C{k}.csv" for k in range(1, 7)}
        for algo in args.algos:
            free_gb = shutil.disk_usage(PROJECT_ROOT).free / (1024**3)
            if free_gb < 10.0:
                raise RuntimeError(f"Low disk headroom before {sc}/{algo}: {free_gb:.2f} GB < 10.0 GB")
            cfg = copy.deepcopy(load_phase8_config(PROJECT_ROOT / "configs/phase8" / ALGO_CONFIGS[algo]))
            cfg["seed"] = int(args.seed)
            res = run_phase8_experiment(
                cfg=cfg,
                algorithm=algo,
                scenario=sc,
                client_manifests=client_manifests,
                val_manifests=val_manifests,
                test_manifests=test_manifests,
                force=args.force,
            )
            all_cns_sum = ensure_all_cns_eval(res, cfg, force=args.force)
            b21 = res["global_test_results"]["brats2021"]
            afr = res["global_test_results"]["brats_africa"]
            pers_c6 = res.get("personalized_results", {}).get("C6_africa", {})
            all_rows.append(
                {
                    "scenario": sc,
                    "algorithm": algo,
                    "seed": args.seed,
                    "best_round": res["best_round"],
                    "val_macro_dice": round(float(res["best_val_macro_dice"]), 4),
                    "b21_test_dice": b21["mean_dice_mean"],
                    "b21_test_hd95": b21["mean_hd95_mean"],
                    "africa_glioma_dice": afr["mean_dice_mean"],
                    "africa_glioma_hd95": afr["mean_hd95_mean"],
                    "africa_all_cns_dice": all_cns_sum["mean_dice_mean"],
                    "c6_pers_glioma_dice": pers_c6.get("mean_dice_mean", float("nan")),
                    "c6_pers_glioma_hd95": pers_c6.get("mean_hd95_mean", float("nan")),
                }
            )

            try:
                validate_client_matched_eligibility(sc)
                matched_rows.extend(evaluate_client_matched_for_run(cfg, algo, sc, args.seed, res["run_name"]))
            except ValueError:
                # Forbidden on iid and quantity_skew by design
                pass

    t3_df = pd.DataFrame(all_rows)
    t3_df.to_csv(out_dir / "track3_matrix_summary.csv", index=False)
    if matched_rows:
        cm_df = pd.DataFrame(matched_rows)
        cm_df.to_csv(out_dir / "track3_client_matched_pers.csv", index=False)
        print("\n=== TRACK 3 CLIENT-MATCHED SUMMARY ===")
        print(cm_df.groupby(["scenario", "algorithm"])[["global_matched_dice", "pers_matched_dice", "delta_pers_minus_global"]].mean().round(4).to_string())
    print("\n=== TRACK 3 MATRIX SUMMARY ===")
    print(t3_df.to_string(index=False))


if __name__ == "__main__":
    main()
