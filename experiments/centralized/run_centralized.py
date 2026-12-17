"""Experiment runner for Phase 3 centralized baselines (3D U-Net and SegResNet)."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import yaml

PROJECT_ROOT = Path("/home/janani/Projects/Neuroverse")
sys.path.insert(0, str(PROJECT_ROOT))

from centralized.evaluation.visualize import (  # noqa: E402
    plot_qualitative_overlays,
    plot_training_curves,
)
from centralized.training.trainer import train_and_evaluate_model  # noqa: E402

CONFIG_MAP = {
    "unet3d": PROJECT_ROOT / "configs" / "centralized" / "unet3d.yaml",
    "segresnet": PROJECT_ROOT / "configs" / "centralized" / "segresnet.yaml",
}


def _flatten_run_row(res: dict[str, Any]) -> dict[str, Any]:
    """Flatten run summary into a tabular row."""
    row: dict[str, Any] = {
        "run_name": res["run_name"],
        "architecture": res["architecture"],
        "parameter_count": res["parameter_count"],
        "seed": res["seed"],
        "epochs_completed": res["epochs_completed"],
        "best_epoch": res["best_epoch"],
        "total_train_seconds": res["total_train_seconds"],
        "peak_vram_gb": res["peak_vram_gb"],
    }
    for prefix, metrics in [("val", res["val_metrics"]), ("test", res["test_metrics"])]:
        for k, v in metrics.items():
            row[f"{prefix}_{k}"] = v
    return row


def _build_comparison_table(runs_df: pd.DataFrame) -> pd.DataFrame:
    """Aggregate mean and std across seeds per architecture on held-out test metrics."""
    cols_to_agg = [
        "test_WT_dice_mean",
        "test_TC_dice_mean",
        "test_ET_dice_mean",
        "test_mean_dice_mean",
        "test_WT_iou_mean",
        "test_TC_iou_mean",
        "test_ET_iou_mean",
        "test_WT_precision_mean",
        "test_TC_precision_mean",
        "test_ET_precision_mean",
        "test_WT_recall_mean",
        "test_TC_recall_mean",
        "test_ET_recall_mean",
        "test_WT_hd95_mean",
        "test_TC_hd95_mean",
        "test_ET_hd95_mean",
        "test_mean_hd95_mean",
        "val_mean_dice_mean",
        "total_train_seconds",
        "peak_vram_gb",
    ]
    summary_rows: list[dict[str, Any]] = []
    for arch, grp in runs_df.groupby("architecture", sort=False):
        r: dict[str, Any] = {
            "architecture": arch,
            "num_seeds": int(len(grp)),
            "seeds": json.dumps(grp["seed"].tolist()),
            "parameter_count": int(grp["parameter_count"].iloc[0]),
        }
        for c in cols_to_agg:
            vals = grp[c].dropna().astype(float)
            r[f"{c}_avg"] = round(float(vals.mean()), 4) if len(vals) else float("nan")
            r[f"{c}_std"] = round(float(vals.std(ddof=1)), 4) if len(vals) > 1 else 0.0
        summary_rows.append(r)
    return pd.DataFrame(summary_rows)


def _pick_qualitative_patients(
    test_manifest: Path, unet_metrics_csv: Path, n_cases: int = 4
) -> list[str]:
    """Select representative held-out test patients across burden quartiles."""
    tdf = pd.read_csv(test_manifest)
    mdf = pd.read_csv(unet_metrics_csv)
    merged = pd.merge(tdf, mdf, on="patient_id", how="inner")
    merged = merged[merged["has_label_4"] == True].sort_values("tumor_voxels")  # noqa: E712
    if len(merged) < n_cases:
        merged = pd.merge(tdf, mdf, on="patient_id", how="inner").sort_values("tumor_voxels")
    indices = np.linspace(0, len(merged) - 1, num=n_cases, dtype=int)
    return [str(merged.iloc[int(i)]["patient_id"]) for i in indices]


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Phase 3 centralized baseline experiments.")
    parser.add_argument(
        "--models", nargs="+", default=["unet3d", "segresnet"], choices=list(CONFIG_MAP.keys())
    )
    parser.add_argument("--seeds", type=int, nargs="+", default=None)
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    logs_root = PROJECT_ROOT / "results" / "logs" / "centralized"
    logs_root.mkdir(parents=True, exist_ok=True)

    for model_name in args.models:
        with open(CONFIG_MAP[model_name], "r", encoding="utf-8") as f:
            cfg = yaml.safe_load(f)
        if args.epochs is not None:
            cfg["training"]["epochs"] = int(args.epochs)
        seeds = args.seeds if args.seeds is not None else list(cfg["training"]["seeds"])

        for seed in seeds:
            run_name = f"{model_name}_seed{seed}"
            summary_file = logs_root / run_name / "run_summary.json"
            if summary_file.exists() and not args.force:
                print(f"[{run_name}] Existing run_summary.json found; skipping (use --force to re-run).")
                continue
            train_and_evaluate_model(
                cfg=cfg,
                seed=int(seed),
                run_name=run_name,
                save_val_preds=(int(seed) == 42),
            )

    # Aggregate ALL completed runs present under results/logs/centralized/
    all_run_summaries: list[dict[str, Any]] = []
    history_paths_by_arch: dict[str, list[Path]] = {}
    for arch in ("unet3d", "segresnet"):
        for rdir in sorted(logs_root.glob(f"{arch}_seed*")):
            sfile = rdir / "run_summary.json"
            hfile = rdir / "training_history.csv"
            if sfile.exists() and hfile.exists():
                with open(sfile, "r", encoding="utf-8") as f:
                    all_run_summaries.append(json.load(f))
                history_paths_by_arch.setdefault(arch, []).append(hfile)

    if not all_run_summaries:
        raise RuntimeError("No completed centralized runs found to aggregate.")

    tables_dir = PROJECT_ROOT / "results" / "tables"
    figures_dir = PROJECT_ROOT / "results" / "figures"
    tables_dir.mkdir(parents=True, exist_ok=True)
    figures_dir.mkdir(parents=True, exist_ok=True)

    runs_df = pd.DataFrame([_flatten_run_row(r) for r in all_run_summaries])
    runs_df.to_csv(tables_dir / "centralized_baselines_runs.csv", index=False)

    comp_df = _build_comparison_table(runs_df)
    comp_df.to_csv(tables_dir / "centralized_baselines_comparison.csv", index=False)

    curves_path = plot_training_curves(
        history_paths_by_arch, figures_dir / "centralized_training_curves.png"
    )

    qual_path = None
    unet_pred_run = next(
        (r["run_name"] for r in all_run_summaries if r["architecture"] == "unet3d" and (logs_root / r["run_name"] / "test_predictions").exists()),
        None,
    )
    seg_pred_run = next(
        (r["run_name"] for r in all_run_summaries if r["architecture"] == "segresnet" and (logs_root / r["run_name"] / "test_predictions").exists()),
        None,
    )
    if unet_pred_run and seg_pred_run:
        qual_pids = _pick_qualitative_patients(
            PROJECT_ROOT / "dataset" / "splits" / "test_patients.csv",
            logs_root / unet_pred_run / "test_per_patient_metrics.csv",
            n_cases=4,
        )
        qual_path = plot_qualitative_overlays(
            patient_ids=qual_pids,
            test_data_dir=PROJECT_ROOT / "dataset" / "preprocessed" / "test",
            unet_pred_dir=logs_root / unet_pred_run / "test_predictions",
            segresnet_pred_dir=logs_root / seg_pred_run / "test_predictions",
            out_path=figures_dir / "centralized_qualitative_comparison.png",
        )

    master = {
        "runs": all_run_summaries,
        "comparison_table": comp_df.to_dict(orient="records"),
        "figures": {
            "training_curves": str(curves_path),
            "qualitative_comparison": str(qual_path) if qual_path else None,
        },
    }
    with open(logs_root / "centralized_experiments_summary.json", "w", encoding="utf-8") as f:
        json.dump(master, f, indent=2)

    print(comp_df.to_string(index=False))


if __name__ == "__main__":
    main()
