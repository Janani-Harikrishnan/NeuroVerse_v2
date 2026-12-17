"""CLI runner for DDPF-Neuro pilot execution, MC uncertainty audit, and report tables."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import pandas as pd
import torch
import yaml
from torch.utils.data import DataLoader

PROJECT_ROOT = Path("/home/janani/Projects/Neuroverse")
sys.path.insert(0, str(PROJECT_ROOT))

from centralized.training.dataset import BraTSNPZDataset  # noqa: E402
from federated.ddpf.plots import generate_ddpf_pilot_figures  # noqa: E402
from federated.ddpf.runner import run_ddpf_experiment  # noqa: E402
from federated.ddpf.uncertainty import evaluate_uncertainty_vs_errors  # noqa: E402
from federated.models.unet_fl import build_fl_model  # noqa: E402


def run_validation_uncertainty_audit(
    cfg: dict[str, Any],
    checkpoint_path: Path,
    max_patients: int | None = None,
) -> dict[str, Any]:
    """Evaluate MC Dropout uncertainty vs segmentation errors on val_patients.csv."""
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    model = build_fl_model("fedavg", cfg["model"])
    ck = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    model.load_state_dict(ck["model_state_dict"], strict=True)

    splits_dir = Path(cfg["paths"]["splits_dir"])
    preproc_dir = Path(cfg["paths"]["preprocessed_dir"])
    ds = BraTSNPZDataset(splits_dir / "val_patients.csv", preproc_dir / "val", mode="eval", seed=int(cfg["seed"]))
    loader = DataLoader(ds, batch_size=1, shuffle=False, num_workers=4, pin_memory=(device.type == "cuda"))

    unc_cfg = cfg["ddpf"].get("uncertainty", {})
    rows, summary = evaluate_uncertainty_vs_errors(
        model=model,
        val_loader=loader,
        device=device,
        mc_samples=int(unc_cfg.get("mc_samples", 5)),
        roi_size=tuple(int(x) for x in cfg["evaluation"]["roi_size"]),
        sw_batch_size=int(cfg["evaluation"]["sw_batch_size"]),
        overlap=float(cfg["evaluation"]["overlap"]),
        dropout_p=float(unc_cfg.get("dropout_p", 0.1)),
        max_patients=max_patients,
        seed=int(cfg["seed"]),
        desc=f"MC Uncertainty Val Audit ({device})",
    )
    if device.type == "cuda":
        summary["peak_vram_gb"] = round(torch.cuda.max_memory_allocated(device) / (1024**3), 4)
    summary["checkpoint"] = str(checkpoint_path)

    tables_dir = Path(cfg["paths"]["tables_dir"])
    tables_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(tables_dir / "val_mc_uncertainty_calibration.csv", index=False)
    with open(tables_dir / "val_mc_uncertainty_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Run DDPF-Neuro experiments and diagnostics.")
    parser.add_argument(
        "--config",
        type=Path,
        default=PROJECT_ROOT / "configs" / "ddpf" / "ddpf_pilot.yaml",
    )
    parser.add_argument("--scenario", type=str, default="combined_non_iid")
    parser.add_argument("--run-name", type=str, default=None)
    parser.add_argument("--rounds", type=int, default=None)
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--uncertainty-audit", action="store_true")
    parser.add_argument("--audit-max-patients", type=int, default=None)
    args = parser.parse_args()

    with open(args.config, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    if args.rounds is not None:
        cfg["federated"]["num_rounds"] = int(args.rounds)

    rname = args.run_name or f"ddpf_neuro_{args.scenario}_pilot_r{cfg['federated']['num_rounds']}_seed{cfg['seed']}"
    summary = run_ddpf_experiment(cfg=cfg, scenario=args.scenario, run_name=rname, force=args.force)

    log_dir = Path(cfg["paths"]["log_dir"]) / rname
    tables_dir = Path(cfg["paths"]["tables_dir"])
    figures_dir = Path(cfg["paths"]["figures_dir"])
    tables_dir.mkdir(parents=True, exist_ok=True)
    figures_dir.mkdir(parents=True, exist_ok=True)

    unc_summary = None
    val_unc_df = None
    if args.uncertainty_audit:
        unc_summary = run_validation_uncertainty_audit(
            cfg=cfg,
            checkpoint_path=Path(summary["best_checkpoint"]),
            max_patients=args.audit_max_patients,
        )
        val_unc_df = pd.read_csv(tables_dir / "val_mc_uncertainty_calibration.csv")

    ddpf_hist = pd.read_csv(log_dir / "round_history.csv")
    ddpf_diag = pd.read_csv(log_dir / "client_round_diagnostics.csv")
    ddpf_pers_test = pd.read_csv(log_dir / "personalized_test_metrics.csv")

    fedavg_hist_path = PROJECT_ROOT / "results" / "logs" / "federated" / f"fedavg_{args.scenario}_seed{cfg['seed']}" / "round_history.csv"
    fedavg_hist = pd.read_csv(fedavg_hist_path) if fedavg_hist_path.exists() else None

    # Save pilot comparison CSV explicitly separating Global vs Personalized metrics
    comp_rows = [
        {
            "Method": "DDPF-Neuro (Pilot Global)",
            "Scenario": args.scenario,
            "Rounds": summary["num_rounds"],
            "Best Round": summary["best_round"],
            "Global Val Mean Dice": summary["global_val_metrics"]["mean_dice_mean"],
            "Global Test Mean Dice": summary["global_test_metrics"]["mean_dice_mean"],
            "Global Test WT Dice": summary["global_test_metrics"]["WT_dice_mean"],
            "Global Test TC Dice": summary["global_test_metrics"]["TC_dice_mean"],
            "Global Test ET Dice": summary["global_test_metrics"]["ET_dice_mean"],
            "Global Test Mean HD95 (mm)": summary["global_test_metrics"]["mean_hd95_mean"],
            "Pers Mean-Client Test Dice": summary["personalized_test_summary"]["mean_client_dice"],
            "Pers Worst-Client Test Dice": summary["personalized_test_summary"]["worst_client_dice"],
            "Pers Client Std": summary["personalized_test_summary"]["std_client_dice"],
            "Wall Time (s)": summary["simulation_wall_seconds"],
            "Comm (MiB)": summary["total_comm_mib"],
            "Comm (MB)": summary["total_comm_mb"],
            "Peak VRAM (GB)": summary["peak_client_vram_gb"],
        }
    ]
    fedavg_sum_path = PROJECT_ROOT / "results" / "logs" / "federated" / f"fedavg_{args.scenario}_seed{cfg['seed']}" / "run_summary.json"
    if fedavg_sum_path.exists():
        with open(fedavg_sum_path, "r", encoding="utf-8") as f:
            fa = json.load(f)
        comp_rows.append(
            {
                "Method": f"FedAvg Reference ({fa['num_rounds']} rounds, Phase 4)",
                "Scenario": args.scenario,
                "Rounds": fa["num_rounds"],
                "Best Round": fa["best_round"],
                "Global Val Mean Dice": fa["global_val_metrics"]["mean_dice_mean"],
                "Global Test Mean Dice": fa["global_test_metrics"]["mean_dice_mean"],
                "Global Test WT Dice": fa["global_test_metrics"]["WT_dice_mean"],
                "Global Test TC Dice": fa["global_test_metrics"]["TC_dice_mean"],
                "Global Test ET Dice": fa["global_test_metrics"]["ET_dice_mean"],
                "Global Test Mean HD95 (mm)": fa["global_test_metrics"]["mean_hd95_mean"],
                "Pers Mean-Client Test Dice": fa["per_client_test_summary"]["mean_client_dice"],
                "Pers Worst-Client Test Dice": fa["per_client_test_summary"]["worst_client_dice"],
                "Pers Client Std": fa["per_client_test_summary"]["std_client_dice"],
                "Wall Time (s)": fa["simulation_wall_seconds"],
                "Comm (MiB)": fa["total_comm_mb"],  # Phase 4 audited MiB unit
                "Comm (MB)": round(float(fa["total_comm_mb"]) * (1024**2) / (1000**2), 3),
                "Peak VRAM (GB)": fa["peak_client_vram_gb"],
            }
        )

    pd.DataFrame(comp_rows).to_csv(tables_dir / "ddpf_pilot_comparison.csv", index=False)
    ddpf_diag.to_csv(tables_dir / "ddpf_pilot_client_diagnostics.csv", index=False)
    ddpf_pers_test.to_csv(tables_dir / "ddpf_pilot_personalized_test.csv", index=False)

    figs = generate_ddpf_pilot_figures(
        ddpf_history=ddpf_hist,
        ddpf_diag=ddpf_diag,
        ddpf_pers_test=ddpf_pers_test,
        fedavg_history=fedavg_hist,
        val_unc_df=val_unc_df,
        figures_dir=figures_dir,
    )
    print(json.dumps({"pilot_summary": summary, "uncertainty_audit": unc_summary, "figures": [str(p) for p in figs]}, indent=2))


if __name__ == "__main__":
    main()
