"""Phase 6 Rigorous Experimental Evaluation Orchestrator."""

from __future__ import annotations

import argparse
import copy
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
import yaml
from torch.utils.data import DataLoader

PROJECT_ROOT = Path("/home/janani/Projects/Neuroverse")
sys.path.insert(0, str(PROJECT_ROOT))

from centralized.training.dataset import BraTSNPZDataset  # noqa: E402
from federated.models.unet_fl import build_fl_model  # noqa: E402
from federated.phase6.baselines import run_phase6_baseline_experiment  # noqa: E402
from federated.phase6.calibration import evaluate_model_calibration_and_reliability  # noqa: E402
from federated.phase6.ddpf_runner import run_phase6_ddpf_experiment  # noqa: E402
from federated.phase6.plots import generate_phase6_figures  # noqa: E402
from federated.phase6.stats import (  # noqa: E402
    apply_holm_to_dataframe,
    paired_comparison_metrics,
    summarize_with_ci,
)

SCENARIOS = (
    "iid",
    "quantity_skew",
    "tumour_burden_skew",
    "region_skew",
    "combined_non_iid",
)
METHODS = ("fedavg", "fedprox", "scaffold_corrected", "ddpf_neuro")
METHOD_LABELS = {
    "fedavg": "FedAvg",
    "fedprox": "FedProx",
    "scaffold_corrected": "Corrected SCAFFOLD",
    "ddpf_neuro": "DDPF-Neuro",
}


def _cfg_for_seed(base_cfg: dict[str, Any], seed: int, rounds: int | None = None, val_interval: int | None = None) -> dict[str, Any]:
    c = copy.deepcopy(base_cfg)
    c["seed"] = int(seed)
    if rounds is not None:
        c["federated"]["num_rounds"] = int(rounds)
    if val_interval is not None:
        c["federated"]["val_interval"] = int(val_interval)
    return c


def _extract_run_row(summary: dict[str, Any], extra: dict[str, Any] | None = None) -> dict[str, Any]:
    gt = summary["global_test_metrics"]
    gv = summary["global_val_metrics"]
    pers_on = bool(summary.get("personalization_enabled", False))
    pers_test = summary.get("personalized_test_summary") or {}
    pers_val = summary.get("personalized_val_summary") or {}
    local_test = summary.get("per_client_test_summary") or {}

    # Strict separation: global metrics come ONLY from global model; client metrics reflect
    # personalized models when personalization is active, otherwise pre-agg local models.
    client_eval_src = pers_test if (pers_on and pers_test) else local_test

    row: dict[str, Any] = {
        "run_name": summary["run_name"],
        "algorithm": summary["algorithm"],
        "algorithm_label": METHOD_LABELS.get(summary["algorithm"], summary["algorithm"]),
        "scenario": summary["scenario"],
        "seed": int(summary["seed"]),
        "rounds": int(summary["num_rounds"]),
        "best_round": int(summary["best_round"]),
        "num_parameters": int(summary.get("num_parameters", 12872425)),
        "global_val_mean_dice": float(gv["mean_dice_mean"]),
        "global_test_mean_dice": float(gt["mean_dice_mean"]),
        "global_test_WT_dice": float(gt["WT_dice_mean"]),
        "global_test_TC_dice": float(gt["TC_dice_mean"]),
        "global_test_ET_dice": float(gt["ET_dice_mean"]),
        "global_test_mean_iou": float(gt["mean_iou_mean"]),
        "global_test_mean_hd95": float(gt["mean_hd95_mean"]),
        "pers_val_mean_dice": float(pers_val["mean_client_dice"]) if pers_val else float("nan"),
        "pers_test_mean_dice": float(pers_test["mean_client_dice"]) if pers_test else float("nan"),
        "pers_test_worst_dice": float(pers_test["worst_client_dice"]) if pers_test else float("nan"),
        "pers_test_std_dice": float(pers_test["std_client_dice"]) if pers_test else float("nan"),
        "local_preagg_mean_dice": float(local_test["mean_client_dice"]) if local_test else float("nan"),
        "local_preagg_worst_dice": float(local_test["worst_client_dice"]) if local_test else float("nan"),
        "client_eval_mean_dice": float(client_eval_src["mean_client_dice"]) if client_eval_src else float("nan"),
        "client_eval_worst_dice": float(client_eval_src["worst_client_dice"]) if client_eval_src else float("nan"),
        "client_eval_std_dice": float(client_eval_src["std_client_dice"]) if client_eval_src else float("nan"),
        "simulation_wall_seconds": float(summary["simulation_wall_seconds"]),
        "mc_overhead_seconds": float(summary.get("mc_overhead_seconds", 0.0)),
        "pers_overhead_seconds": float(summary.get("pers_overhead_seconds", 0.0)),
        "total_comm_bytes": int(summary["total_comm_bytes"]),
        "total_comm_mib": float(summary["total_comm_mib"]),
        "total_comm_mb": float(summary["total_comm_mb"]),
        "peak_client_vram_gb": float(summary["peak_client_vram_gb"]),
    }
    if extra:
        row.update(extra)
    return row


def run_pilot_stage(base_cfg: dict[str, Any]) -> None:
    """Verify Phase 6 Corrected SCAFFOLD and updated DDPF-Neuro on 3-round Combined Non-IID."""
    cfg = _cfg_for_seed(base_cfg, seed=42, rounds=3, val_interval=1)
    r_scaf = run_phase6_baseline_experiment(
        cfg, "scaffold_corrected", "combined_non_iid",
        run_name="pilot_scaffold_corrected_r3_seed42",
    )
    r_ddpf = run_phase6_ddpf_experiment(
        cfg, "combined_non_iid",
        run_name="pilot_ddpf_neuro_r3_seed42",
    )
    print("PILOT CHECK DONE:", json.dumps({
        "corrected_scaffold_val": r_scaf["global_val_metrics"]["mean_dice_mean"],
        "corrected_scaffold_test": r_scaf["global_test_metrics"]["mean_dice_mean"],
        "corrected_scaffold_sec": r_scaf["simulation_wall_seconds"],
        "ddpf_global_val": r_ddpf["global_val_metrics"]["mean_dice_mean"],
        "ddpf_global_test": r_ddpf["global_test_metrics"]["mean_dice_mean"],
        "ddpf_pers_val": r_ddpf["personalized_val_summary"].get("mean_client_dice"),
        "ddpf_pers_test": r_ddpf["personalized_test_summary"].get("mean_client_dice"),
        "ddpf_sec": r_ddpf["simulation_wall_seconds"],
    }, indent=2))


def run_matched_stage(base_cfg: dict[str, Any], scenarios: list[str], methods: list[str], seeds: list[int]) -> None:
    """Execute Stage 2 matched-horizon comparisons."""
    for seed in seeds:
        cfg = _cfg_for_seed(base_cfg, seed=seed)
        for scen in scenarios:
            for algo in methods:
                rname = f"matched_{algo}_{scen}_seed{seed}"
                if algo == "ddpf_neuro":
                    run_phase6_ddpf_experiment(cfg, scen, run_name=rname)
                else:
                    run_phase6_baseline_experiment(cfg, algo, scen, run_name=rname)


def _ablation_specs() -> list[tuple[str, str, dict[str, Any]]]:
    return [
        ("full", "Full DDPF-Neuro", {}),
        ("no_difficulty", "w/o Difficulty (A)", {"difficulty": {"enabled": False}, "aggregation": {"use_difficulty": False}}),
        ("no_reliability", "w/o Reliability (B)", {"reliability": {"enabled": False}, "aggregation": {"use_reliability": False}}),
        ("no_diversity", "w/o Diversity (C)", {"diversity": {"enabled": False}, "aggregation": {"use_diversity": False}}),
        ("no_adaptive_agg", "w/o Adaptive Agg (D)", {
            "difficulty": {"enabled": False},
            "reliability": {"enabled": False},
            "diversity": {"enabled": False},
            "aggregation": {"use_difficulty": False, "use_reliability": False, "use_diversity": False},
        }),
        ("no_personalization", "w/o Personalization", {"personalization": {"enabled": False}}),
        ("multiplicative", "Multiplicative Agg", {"aggregation": {"mode": "multiplicative"}}),
    ]


def _deep_update(dst: dict[str, Any], src: dict[str, Any]) -> dict[str, Any]:
    for k, v in src.items():
        if isinstance(v, dict) and isinstance(dst.get(k), dict):
            _deep_update(dst[k], v)
        else:
            dst[k] = v
    return dst


def run_ablation_stage(base_cfg: dict[str, Any], scenario: str = "combined_non_iid", seeds: list[int] = [42]) -> None:
    """Execute Stage 3 component ablations cleanly on one scenario at a time."""
    for seed in seeds:
        for var_key, _label, patch in _ablation_specs():
            if var_key == "full":
                # Reuse matched run if present, otherwise execute
                rname = f"matched_ddpf_neuro_{scenario}_seed{seed}"
                cfg = _cfg_for_seed(base_cfg, seed=seed)
                run_phase6_ddpf_experiment(cfg, scenario, run_name=rname)
            else:
                cfg = _cfg_for_seed(base_cfg, seed=seed)
                _deep_update(cfg["ddpf"], copy.deepcopy(patch))
                rname = f"ablation_{var_key}_{scenario}_seed{seed}"
                run_phase6_ddpf_experiment(cfg, scenario, run_name=rname)


def _robustness_specs() -> list[tuple[str, str, dict[str, Any], dict[str, Any]]]:
    # Each entry: (key, description, ddpf_patch, robustness_cfg_and_fl_overrides)
    return [
        (
            "sign_flip_c4",
            "Simulated Sign-Flip Poisoning (C4 @ R2,4,6,8)",
            {},
            {"robustness": {"corrupt_clients": ["C4"], "corrupt_rounds": [2, 4, 6, 8], "corruption_mode": "sign_flip", "corruption_scale": 3.0}},
        ),
        (
            "gaussian_noise_c4",
            "Simulated Gaussian Update Noise (C4 @ R2,4,6,8, sigma=0.5)",
            {},
            {"robustness": {"corrupt_clients": ["C4"], "corrupt_rounds": [2, 4, 6, 8], "corruption_mode": "gaussian_noise", "noise_std": 0.5}},
        ),
        (
            "client_outage_c1_c3",
            "Simulated Intermittent Client Failures (C1,C3 offline R2,4,6,8)",
            {},
            {"min_train_nodes": 3, "robustness": {"drop_clients_by_round": {2: ["C1", "C3"], 4: ["C1", "C3"], 6: ["C1", "C3"], 8: ["C1", "C3"]}}},
        ),
        (
            "unequal_participation",
            "Simulated Unequal Participation (fraction_train=0.6)",
            {},
            {"fraction_train": 0.6, "min_train_nodes": 3, "robustness": {"partial_participation": True}},
        ),
    ]


def run_robustness_stage(base_cfg: dict[str, Any], scenario: str = "combined_non_iid", seed: int = 42) -> None:
    """Execute Stage 4 stress tests comparing FedAvg, DDPF w/o Reliability (for corruption), and DDPF Full."""
    for stress_key, _desc, _patch, rspec in _robustness_specs():
        rob_cfg = rspec.get("robustness", {})
        # 1. FedAvg under stress
        c_fa = _cfg_for_seed(base_cfg, seed=seed)
        if "fraction_train" in rspec:
            c_fa["federated"]["fraction_train"] = float(rspec["fraction_train"])
        if "min_train_nodes" in rspec:
            c_fa["federated"]["min_train_nodes"] = int(rspec["min_train_nodes"])
        run_phase6_baseline_experiment(
            c_fa, "fedavg", scenario, run_name=f"robust_{stress_key}_fedavg_{scenario}_seed{seed}", robustness_cfg=rob_cfg
        )

        # 2. DDPF-Neuro w/o Reliability on corruption cases to isolate reliability gate value
        if stress_key in ("sign_flip_c4", "gaussian_noise_c4"):
            c_nr = _cfg_for_seed(base_cfg, seed=seed)
            c_nr["ddpf"]["reliability"]["enabled"] = False
            c_nr["ddpf"]["aggregation"]["use_reliability"] = False
            run_phase6_ddpf_experiment(
                c_nr, scenario, run_name=f"robust_{stress_key}_ddpf_norel_{scenario}_seed{seed}", robustness_cfg=rob_cfg
            )

        # 3. Full DDPF-Neuro under stress
        c_dd = _cfg_for_seed(base_cfg, seed=seed)
        if "fraction_train" in rspec:
            c_dd["federated"]["fraction_train"] = float(rspec["fraction_train"])
        if "min_train_nodes" in rspec:
            c_dd["federated"]["min_train_nodes"] = int(rspec["min_train_nodes"])
        run_phase6_ddpf_experiment(
            c_dd, scenario, run_name=f"robust_{stress_key}_ddpf_neuro_{scenario}_seed{seed}", robustness_cfg=rob_cfg
        )


def run_reliability_stage(base_cfg: dict[str, Any], scenario: str = "combined_non_iid", seed: int = 42) -> None:
    """Evaluate Stage 5 ECE, Brier, Voxel Error-AUROC, and Uncertainty Correlation on frozen global models."""
    tables_dir = Path(base_cfg["paths"]["tables_dir"])
    tables_dir.mkdir(parents=True, exist_ok=True)
    log_dir = Path(base_cfg["paths"]["log_dir"])
    ckpt_dir = Path(base_cfg["paths"]["checkpoint_dir"])

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    splits_dir = Path(base_cfg["paths"]["splits_dir"])
    preproc_dir = Path(base_cfg["paths"]["preprocessed_dir"])
    ds_test = BraTSNPZDataset(splits_dir / "test_patients.csv", preproc_dir / "test", mode="eval", seed=seed)
    loader_test = DataLoader(ds_test, batch_size=1, shuffle=False, num_workers=4, pin_memory=(device.type == "cuda"))

    rel_rows: list[dict[str, Any]] = []
    for algo in METHODS:
        rname = f"matched_{algo}_{scenario}_seed{seed}"
        ckpt_path = ckpt_dir / rname / "best_model.pt"
        if not ckpt_path.exists():
            continue
        out_json = log_dir / rname / "reliability_test_summary.json"
        if out_json.exists():
            with open(out_json, "r", encoding="utf-8") as f:
                rel_sum = json.load(f)
        else:
            model = build_fl_model("fedavg", base_cfg["model"])
            ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
            model.load_state_dict(ck["model_state_dict"], strict=True)
            pt_rows, rel_sum = evaluate_model_calibration_and_reliability(
                model=model,
                loader=loader_test,
                device=device,
                mc_samples=5,
                roi_size=tuple(int(x) for x in base_cfg["evaluation"]["roi_size"]),
                sw_batch_size=int(base_cfg["evaluation"]["sw_batch_size"]),
                overlap=float(base_cfg["evaluation"]["overlap"]),
                dropout_p=0.1,
                seed=seed,
                desc=f"[P6 Calibration Test | {METHOD_LABELS[algo]}]",
            )
            rel_sum["algorithm"] = algo
            rel_sum["method_label"] = METHOD_LABELS[algo]
            rel_sum["scenario"] = scenario
            rel_sum["seed"] = seed
            pd.DataFrame(pt_rows).to_csv(log_dir / rname / "reliability_test_per_patient.csv", index=False)
            with open(out_json, "w", encoding="utf-8") as f:
                json.dump(rel_sum, f, indent=2)
            del model
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        rel_rows.append(rel_sum)

    if rel_rows:
        pd.DataFrame(rel_rows).to_csv(tables_dir / "reliability_calibration.csv", index=False)


def analyze_and_export(base_cfg: dict[str, Any]) -> None:
    """Aggregate all Phase 6 CSV tables, statistical tests, and publication-quality figures."""
    log_dir = Path(base_cfg["paths"]["log_dir"])
    tables_dir = Path(base_cfg["paths"]["tables_dir"])
    figures_dir = Path(base_cfg["paths"]["figures_dir"])
    tables_dir.mkdir(parents=True, exist_ok=True)
    figures_dir.mkdir(parents=True, exist_ok=True)

    # 1. Collect Matched Comparisons
    matched_rows: list[dict[str, Any]] = []
    for p in sorted(log_dir.glob("matched_*/run_summary.json")):
        with open(p, "r", encoding="utf-8") as f:
            s = json.load(f)
        matched_rows.append(_extract_run_row(s))
    matched_df = pd.DataFrame(matched_rows)
    if not matched_df.empty:
        matched_df.to_csv(tables_dir / "matched_comparisons.csv", index=False)

    # 2. Collect Multi-seed Aggregate Summary (Mean, Std, 95% CI)
    ms_rows: list[dict[str, Any]] = []
    if not matched_df.empty:
        for (scen, algo), grp in matched_df.groupby(["scenario", "algorithm"]):
            c_g = summarize_with_ci(grp["global_test_mean_dice"].tolist())
            c_w = summarize_with_ci(grp["client_eval_worst_dice"].tolist())
            c_h = summarize_with_ci(grp["global_test_mean_hd95"].tolist())
            ms_rows.append(
                {
                    "scenario": scen,
                    "algorithm": algo,
                    "algorithm_label": METHOD_LABELS.get(algo, algo),
                    "n_seeds": c_g["n"],
                    "global_dice_mean": c_g["mean"],
                    "global_dice_std": c_g["std"],
                    "global_dice_ci95_low": c_g["ci_low"],
                    "global_dice_ci95_high": c_g["ci_high"],
                    "worst_client_mean": c_w["mean"],
                    "worst_client_std": c_w["std"],
                    "hd95_mean": c_h["mean"],
                    "hd95_std": c_h["std"],
                }
            )
    ms_df = pd.DataFrame(ms_rows)
    if not ms_df.empty:
        ms_df.to_csv(tables_dir / "matched_multiseed_summary.csv", index=False)

    # 3. Collect Ablations (apples-to-apples on combined_non_iid, seed=42)
    ab_rows: list[dict[str, Any]] = []
    ab_specs = _ablation_specs()
    for var_key, var_label, _ in ab_specs:
        rname = "matched_ddpf_neuro_combined_non_iid_seed42" if var_key == "full" else f"ablation_{var_key}_combined_non_iid_seed42"
        sp = log_dir / rname / "run_summary.json"
        if sp.exists():
            with open(sp, "r", encoding="utf-8") as f:
                ab_rows.append(_extract_run_row(json.load(f), {"variant": var_key, "variant_label": var_label}))
    ablation_df = pd.DataFrame(ab_rows)
    if not ablation_df.empty:
        ablation_df.to_csv(tables_dir / "component_ablations.csv", index=False)

    # 4. Collect Robustness Stress Results
    rob_rows: list[dict[str, Any]] = []
    for stress_key, stress_desc, _, _ in _robustness_specs():
        for mkey, mlabel in (
            ("fedavg", "FedAvg"),
            ("ddpf_norel", "DDPF w/o Reliability"),
            ("ddpf_neuro", "DDPF-Neuro"),
        ):
            rname = f"robust_{stress_key}_{mkey}_combined_non_iid_seed42"
            sp = log_dir / rname / "run_summary.json"
            if sp.exists():
                with open(sp, "r", encoding="utf-8") as f:
                    rob_rows.append(
                        _extract_run_row(
                            json.load(f),
                            {"stress_key": stress_key, "stress_case": stress_desc, "method_label": mlabel},
                        )
                    )
    robustness_df = pd.DataFrame(rob_rows)
    if not robustness_df.empty:
        robustness_df.to_csv(tables_dir / "robustness_results.csv", index=False)

    # 5. Paired Statistical Tests on 188 Held-Out Patients (DDPF-Neuro Global vs Baselines, seed 42 + pooled across seeds)
    stat_rows: list[dict[str, Any]] = []
    if not matched_df.empty:
        for scen in SCENARIOS:
            for seed in sorted(matched_df["seed"].unique()):
                ddpf_csv = log_dir / f"matched_ddpf_neuro_{scen}_seed{seed}" / "global_test_per_patient_metrics.csv"
                if not ddpf_csv.exists():
                    continue
                df_d = pd.read_csv(ddpf_csv).sort_values("patient_id").reset_index(drop=True)
                for base_algo in ("fedavg", "fedprox", "scaffold_corrected"):
                    base_csv = log_dir / f"matched_{base_algo}_{scen}_seed{seed}" / "global_test_per_patient_metrics.csv"
                    if not base_csv.exists():
                        continue
                    df_b = pd.read_csv(base_csv).sort_values("patient_id").reset_index(drop=True)
                    assert list(df_d["patient_id"]) == list(df_b["patient_id"])
                    for metric, hib in (("mean_dice", True), ("WT_dice", True), ("TC_dice", True), ("ET_dice", True), ("mean_hd95", False)):
                        pm = paired_comparison_metrics(df_d[metric].to_numpy(), df_b[metric].to_numpy(), higher_is_better=hib, seed=42)
                        stat_rows.append(
                            {
                                "scenario": scen,
                                "seed": int(seed),
                                "comparison": f"DDPF-Neuro vs {METHOD_LABELS[base_algo]}",
                                "metric": metric,
                                **pm,
                            }
                        )
    stat_df = pd.DataFrame(stat_rows)
    if not stat_df.empty:
        # Apply Holm-Bonferroni correction across primary comparisons within each metric
        parts = []
        for mname, sub in stat_df.groupby("metric"):
            parts.append(apply_holm_to_dataframe(sub, p_col="wilcoxon_p_value"))
        stat_df = pd.concat(parts, ignore_index=True)
        stat_df.to_csv(tables_dir / "statistical_comparisons.csv", index=False)

    # 6. Multi-seed (n=3) Paired t-test Summary across seeds 42, 43, 44
    from scipy import stats as scipy_stats

    ms_pair_rows: list[dict[str, Any]] = []
    if not matched_df.empty:
        for scen in SCENARIOS:
            sub_d = matched_df[(matched_df["scenario"] == scen) & (matched_df["algorithm"] == "ddpf_neuro")].sort_values("seed")
            if len(sub_d) < 2:
                continue
            for base_algo in ("fedavg", "fedprox", "scaffold_corrected"):
                sub_b = matched_df[(matched_df["scenario"] == scen) & (matched_df["algorithm"] == base_algo)].sort_values("seed")
                if len(sub_b) != len(sub_d):
                    continue
                for col, mlabel in (
                    ("global_test_mean_dice", "Global Mean Dice"),
                    ("client_eval_mean_dice", "Client/Pers Mean Dice"),
                    ("client_eval_worst_dice", "Worst-Client Dice"),
                    ("global_test_mean_hd95", "Global Mean HD95"),
                ):
                    a = sub_d[col].to_numpy(dtype=np.float64)
                    b = sub_b[col].to_numpy(dtype=np.float64)
                    diff = a - b
                    t_res = scipy_stats.ttest_rel(a, b)
                    sd_d = float(np.std(diff, ddof=1))
                    ms_pair_rows.append(
                        {
                            "scenario": scen,
                            "comparison": f"DDPF-Neuro vs {METHOD_LABELS[base_algo]}",
                            "metric": mlabel,
                            "n_seeds": int(len(a)),
                            "ddpf_mean": round(float(np.mean(a)), 4),
                            "baseline_mean": round(float(np.mean(b)), 4),
                            "mean_diff": round(float(np.mean(diff)), 4),
                            "diff_std": round(sd_d, 4),
                            "paired_t_p": round(float(t_res.pvalue), 6),
                            "cohens_d_z": round(float(np.mean(diff)) / sd_d, 4) if sd_d > 1e-12 else 0.0,
                        }
                    )
    ms_pair_df = pd.DataFrame(ms_pair_rows)
    if not ms_pair_df.empty:
        ms_pair_df = apply_holm_to_dataframe(ms_pair_df, p_col="paired_t_p")
        ms_pair_df.to_csv(tables_dir / "multiseed_paired_tests.csv", index=False)

    rel_csv = tables_dir / "reliability_calibration.csv"
    rel_df = pd.read_csv(rel_csv) if rel_csv.exists() else pd.DataFrame()

    figs = generate_phase6_figures(
        matched_df=matched_df,
        ablation_df=ablation_df,
        robustness_df=robustness_df,
        reliability_df=rel_df,
        figures_dir=figures_dir,
    )
    print(json.dumps({
        "matched_runs": len(matched_df),
        "ablation_runs": len(ablation_df),
        "robustness_runs": len(robustness_df),
        "stat_rows": len(stat_df),
        "reliability_rows": len(rel_df),
        "figures": [str(p) for p in figs],
    }, indent=2))


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Phase 6 DDPF-Neuro evaluation stages.")
    parser.add_argument("--config", type=Path, default=PROJECT_ROOT / "configs/phase6/phase6_base.yaml")
    parser.add_argument(
        "--stage",
        type=str,
        required=True,
        choices=["pilot", "matched", "ablation", "robustness", "reliability", "analyze"],
    )
    parser.add_argument("--scenarios", nargs="+", default=list(SCENARIOS))
    parser.add_argument("--methods", nargs="+", default=list(METHODS))
    parser.add_argument("--seeds", nargs="+", type=int, default=[42])
    args = parser.parse_args()

    with open(args.config, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    if args.stage == "pilot":
        run_pilot_stage(cfg)
    elif args.stage == "matched":
        run_matched_stage(cfg, args.scenarios, args.methods, args.seeds)
    elif args.stage == "ablation":
        run_ablation_stage(cfg, scenario=args.scenarios[0], seeds=args.seeds)
    elif args.stage == "robustness":
        run_robustness_stage(cfg, scenario=args.scenarios[0], seed=args.seeds[0])
    elif args.stage == "reliability":
        run_reliability_stage(cfg, scenario=args.scenarios[0], seed=args.seeds[0])
    elif args.stage == "analyze":
        analyze_and_export(cfg)


if __name__ == "__main__":
    main()
