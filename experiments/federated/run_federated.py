"""Phase 4 federated baselines experiment runner & comparison table builder."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import pandas as pd
import yaml

PROJECT_ROOT = Path("/home/janani/Projects/Neuroverse")
sys.path.insert(0, str(PROJECT_ROOT))

from federated.evaluation.fl_plots import (  # noqa: E402
    ALGO_LABELS,
    SCENARIO_LABELS,
    generate_federated_figures,
)
from federated.simulation.runner import run_federated_experiment  # noqa: E402

ALGORITHMS = ("fedavg", "fedprox", "scaffold", "fedbn")
SCENARIOS = (
    "iid",
    "quantity_skew",
    "tumour_burden_skew",
    "region_skew",
    "combined_non_iid",
)


def _aggregate_completed_runs(cfg: dict[str, Any]) -> None:
    """Aggregate all completed FL runs into CSV tables and comparison figures."""
    logs_root = Path(cfg["paths"]["log_dir"])
    tables_dir = PROJECT_ROOT / "results" / "tables" / "federated"
    figures_dir = PROJECT_ROOT / "results" / "figures" / "federated"
    tables_dir.mkdir(parents=True, exist_ok=True)
    figures_dir.mkdir(parents=True, exist_ok=True)

    runs: list[dict[str, Any]] = []
    round_frames: list[pd.DataFrame] = []
    client_frames: list[pd.DataFrame] = []

    for algo in ALGORITHMS:
        for scen in SCENARIOS:
            rname = f"{algo}_{scen}_seed{cfg['seed']}"
            rdir = logs_root / rname
            sfile = rdir / "run_summary.json"
            hfile = rdir / "round_history.csv"
            cfile = rdir / "per_client_test_metrics.csv"
            if not (sfile.exists() and hfile.exists() and cfile.exists()):
                continue
            with open(sfile, "r", encoding="utf-8") as f:
                runs.append(json.load(f))
            hdf = pd.read_csv(hfile)
            hdf["algorithm"] = algo
            hdf["scenario"] = scen
            round_frames.append(hdf)

            cdf = pd.read_csv(cfile)
            cdf["algorithm"] = algo
            cdf["scenario"] = scen
            client_frames.append(cdf)

    if not runs:
        raise RuntimeError("No completed federated runs found to aggregate.")

    round_df = pd.concat(round_frames, ignore_index=True)
    client_df = pd.concat(client_frames, ignore_index=True)
    round_df.to_csv(tables_dir / "federated_per_round_results.csv", index=False)
    client_df.to_csv(tables_dir / "federated_per_client_results.csv", index=False)

    comp_rows: list[dict[str, Any]] = []
    detailed_rows: list[dict[str, Any]] = []
    for r in runs:
        algo = r["algorithm"]
        scen = r["scenario"]
        gt = r["global_test_metrics"]
        gv = r["global_val_metrics"]
        pc = r["per_client_test_summary"]

        # For FedBN, personalized client-average is the primary algorithm output;
        # we also preserve the BN-averaged global model metrics in detailed_rows.
        test_mean_dice = (
            pc["mean_client_dice"] if algo == "fedbn" else gt["mean_dice_mean"]
        )
        wt_dice = pc["mean_client_WT_dice"] if algo == "fedbn" else gt["WT_dice_mean"]
        tc_dice = pc["mean_client_TC_dice"] if algo == "fedbn" else gt["TC_dice_mean"]
        et_dice = pc["mean_client_ET_dice"] if algo == "fedbn" else gt["ET_dice_mean"]

        comp_rows.append(
            {
                "Algorithm_Key": algo,
                "Scenario_Key": scen,
                "Algorithm": ALGO_LABELS[algo],
                "Scenario": SCENARIO_LABELS[scen],
                "Validation Mean Dice": r["best_val_mean_dice_selection"],
                "Test Mean Dice": test_mean_dice,
                "WT Dice": wt_dice,
                "TC Dice": tc_dice,
                "ET Dice": et_dice,
                "Worst-client Dice": pc["worst_client_dice"],
                "Mean-client Dice": pc["mean_client_dice"],
                "Client Std Dice": pc["std_client_dice"],
                "Training Time (s)": r["simulation_wall_seconds"],
                "Communication Cost (MB)": r["total_comm_mb"],
                "Best Round": r["best_round"],
                "Peak VRAM (GB)": r["peak_client_vram_gb"],
            }
        )
        detailed_rows.append(
            {
                "algorithm": algo,
                "scenario": scen,
                "best_round": r["best_round"],
                "val_mean_dice_selection": r["best_val_mean_dice_selection"],
                "global_val_mean_dice": gv["mean_dice_mean"],
                "global_test_mean_dice": gt["mean_dice_mean"],
                "global_test_WT_dice": gt["WT_dice_mean"],
                "global_test_TC_dice": gt["TC_dice_mean"],
                "global_test_ET_dice": gt["ET_dice_mean"],
                "global_test_WT_iou": gt["WT_iou_mean"],
                "global_test_TC_iou": gt["TC_iou_mean"],
                "global_test_ET_iou": gt["ET_iou_mean"],
                "global_test_mean_iou": gt["mean_iou_mean"],
                "global_test_mean_precision": gt["mean_precision_mean"],
                "global_test_mean_recall": gt["mean_recall_mean"],
                "global_test_WT_hd95": gt["WT_hd95_mean"],
                "global_test_TC_hd95": gt["TC_hd95_mean"],
                "global_test_ET_hd95": gt["ET_hd95_mean"],
                "global_test_mean_hd95": gt["mean_hd95_mean"],
                "mean_client_test_dice": pc["mean_client_dice"],
                "worst_client_id": pc["worst_client_id"],
                "worst_client_test_dice": pc["worst_client_dice"],
                "std_client_test_dice": pc["std_client_dice"],
                "simulation_wall_seconds": r["simulation_wall_seconds"],
                "total_comm_mb": r["total_comm_mb"],
                "peak_client_vram_gb": r["peak_client_vram_gb"],
            }
        )

    comp_df = pd.DataFrame(comp_rows)
    comp_export = comp_df.drop(columns=["Algorithm_Key", "Scenario_Key"]).rename(
        columns={
            "Training Time (s)": "Training Time",
            "Communication Cost (MB)": "Communication Cost",
        }
    )
    comp_export.to_csv(tables_dir / "federated_baselines_comparison.csv", index=False)
    pd.DataFrame(detailed_rows).to_csv(
        tables_dir / "federated_baselines_detailed.csv", index=False
    )

    figs = generate_federated_figures(
        runs=runs,
        round_df=round_df,
        client_df=client_df,
        comp_df=comp_df,
        figures_dir=figures_dir,
    )
    with open(logs_root / "federated_experiments_summary.json", "w", encoding="utf-8") as f:
        json.dump(
            {
                "completed_runs": len(runs),
                "comparison_table": comp_export.to_dict(orient="records"),
                "figures": [str(p) for p in figs],
            },
            f,
            indent=2,
        )
    print(comp_export.to_string(index=False))


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Phase 4 federated learning baselines.")
    parser.add_argument(
        "--config",
        type=Path,
        default=PROJECT_ROOT / "configs" / "federated" / "fl_base.yaml",
    )
    parser.add_argument("--algorithms", nargs="+", default=["fedavg"], choices=list(ALGORITHMS))
    parser.add_argument("--scenarios", nargs="+", default=["iid"], choices=list(SCENARIOS))
    parser.add_argument("--rounds", type=int, default=None)
    parser.add_argument("--val-interval", type=int, default=None)
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--aggregate-only", action="store_true")
    args = parser.parse_args()

    with open(args.config, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    if args.rounds is not None:
        cfg["federated"]["num_rounds"] = int(args.rounds)
    if args.val_interval is not None:
        cfg["federated"]["val_interval"] = int(args.val_interval)

    if not args.aggregate_only:
        for scen in args.scenarios:
            for algo in args.algorithms:
                run_federated_experiment(
                    cfg=cfg, algorithm=algo, scenario=scen, force=args.force
                )

    _aggregate_completed_runs(cfg)


if __name__ == "__main__":
    main()
