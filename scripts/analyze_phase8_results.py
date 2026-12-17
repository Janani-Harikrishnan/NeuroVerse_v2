#!/usr/bin/env python3
"""Steps 8, 9 & 10: Complete Phase 8 Diagnostic Audit, Statistical Validation, Tables & Figures.

Reads Track 1, Track 2, and Track 3 CSVs/logs on CPU (zero GPU contention).
Uses patient-level 3-seed averages for independent paired inference (H1, H2)
with Holm-Bonferroni correction, plus multi-seed Student-t 95% CIs.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

PROJECT_ROOT = Path("/home/janani/Projects/Neuroverse")
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from federated.phase6.stats import (
    apply_holm_to_dataframe,
    paired_comparison_metrics,
    summarize_with_ci,
)

TABLES_DIR = PROJECT_ROOT / "results/phase8/tables"
FIGURES_DIR = PROJECT_ROOT / "results/phase8/figures"
LOGS_DIR = PROJECT_ROOT / "results/phase8/logs"
META_ALL = PROJECT_ROOT / "dataset/phase8_manifests/africa_test_all_cns.csv"
META_GLIOMA = PROJECT_ROOT / "dataset/phase8_manifests/africa_test_glioma.csv"


def build_track2_multiseed_table() -> pd.DataFrame:
    df = pd.read_csv(PROJECT_ROOT / "results/phase8/track2/track2_runs_summary.csv")
    rows: list[dict[str, Any]] = []
    algo_labels = {
        "fedavg": "FedAvg (6C)",
        "fedprox": "FedProx (6C, mu=0.01)",
        "scaffold": "Corrected SCAFFOLD (6C)",
        "ddpf_lite": "DDPF-Lite (6C)",
        "ddpf_v2_r1": "DDPF-Neuro v2 R1 (6C)",
        "local_only_c6": "Local-Only C6 (Africa)",
    }
    for algo in ("fedavg", "fedprox", "scaffold", "ddpf_lite", "ddpf_v2_r1", "local_only_c6"):
        sub = df[df["algorithm"] == algo]
        if sub.empty:
            continue
        b21 = summarize_with_ci(sub["b21_mean_dice"].tolist())
        ag = summarize_with_ci(sub["africa_glioma_mean_dice"].tolist())
        ac = summarize_with_ci(sub["africa_all_cns_mean_dice"].tolist())
        cp = summarize_with_ci(sub["c6_pers_glioma_mean_dice"].dropna().tolist())
        rows.append(
            {
                "algorithm": algo,
                "algorithm_label": algo_labels.get(algo, algo),
                "n_seeds": int(len(sub)),
                "b21_mean": b21["mean"],
                "b21_std": b21["std"],
                "b21_ci95_low": b21["ci_low"],
                "b21_ci95_high": b21["ci_high"],
                "b21_hd95_mean": round(float(sub["b21_hd95"].mean()), 4),
                "africa_glioma_mean": ag["mean"],
                "africa_glioma_std": ag["std"],
                "africa_glioma_ci95_low": ag["ci_low"],
                "africa_glioma_ci95_high": ag["ci_high"],
                "africa_glioma_wt": round(float(sub["africa_glioma_wt_dice"].mean()), 4),
                "africa_glioma_tc": round(float(sub["africa_glioma_tc_dice"].mean()), 4),
                "africa_glioma_et": round(float(sub["africa_glioma_et_dice"].mean()), 4),
                "africa_glioma_hd95_mean": round(float(sub["africa_glioma_hd95"].mean()), 4),
                "africa_all_cns_mean": ac["mean"],
                "africa_all_cns_std": ac["std"],
                "africa_all_cns_ci95_low": ac["ci_low"],
                "africa_all_cns_ci95_high": ac["ci_high"],
                "africa_all_cns_hd95_mean": round(float(sub["africa_all_cns_hd95"].mean()), 4),
                "c6_pers_glioma_mean": cp["mean"],
                "c6_pers_glioma_std": cp["std"],
                "c6_pers_glioma_hd95_mean": round(float(sub["c6_pers_glioma_hd95"].dropna().mean()), 4)
                if sub["c6_pers_glioma_hd95"].notna().any()
                else float("nan"),
                "wall_seconds_mean": round(float(sub["wall_seconds"].mean()), 2),
            }
        )
    out = pd.DataFrame(rows)
    out.to_csv(TABLES_DIR / "track2_multiseed_summary.csv", index=False)
    return out


def _load_patient_3seed_mean(run_prefix: str, test_file: str, seeds: tuple[int, ...] = (42, 43, 44)) -> pd.DataFrame:
    dfs = []
    for s in seeds:
        p = LOGS_DIR / f"{run_prefix}_seed{s}" / test_file
        if p.is_file():
            df = pd.read_csv(p)
            df["seed"] = s
            dfs.append(df)
    if not dfs:
        return pd.DataFrame()
    comb = pd.concat(dfs, ignore_index=True)
    return comb.groupby("patient_id", as_index=False)[["mean_dice", "WT_dice", "TC_dice", "ET_dice", "mean_hd95"]].mean()


def build_statistical_comparisons() -> tuple[pd.DataFrame, pd.DataFrame]:
    """Run patient-level paired statistical tests for Primary (H1, H2) and Exploratory comparisons."""
    comparisons = [
        ("H1_primary", "DDPF-Lite vs FedAvg", "phase8_ddpf_lite_combined_non_iid", "phase8_fedavg_combined_non_iid"),
        ("H2_primary", "DDPF-Neuro v2 R1 vs DDPF-Lite", "phase8_ddpf_v2_r1_combined_non_iid", "phase8_ddpf_lite_combined_non_iid"),
        ("Secondary_FL_vs_LocalOnly", "FedAvg (6C) vs Local-Only C6", "phase8_fedavg_combined_non_iid", "phase8_local_only_c6"),
        ("Secondary_DDPFv2_vs_FedAvg", "DDPF-Neuro v2 R1 vs FedAvg", "phase8_ddpf_v2_r1_combined_non_iid", "phase8_fedavg_combined_non_iid"),
        ("Secondary_FedAvg_vs_FedProx", "FedAvg vs FedProx", "phase8_fedavg_combined_non_iid", "phase8_fedprox_combined_non_iid"),
        ("Secondary_FedAvg_vs_SCAFFOLD", "FedAvg vs SCAFFOLD", "phase8_fedavg_combined_non_iid", "phase8_scaffold_combined_non_iid"),
    ]
    domains = [
        ("Africa_Glioma_n24", "global_test_brats_africa_per_patient.csv"),
        ("Africa_AllCNS_n37", "global_test_brats_africa_all_cns_per_patient.csv"),
        ("BraTS21_Test_n188", "global_test_brats2021_per_patient.csv"),
    ]

    all_rows: list[dict[str, Any]] = []
    for dom_name, fname in domains:
        for comp_id, label, pref_a, pref_b in comparisons:
            dfa = _load_patient_3seed_mean(pref_a, fname)
            dfb = _load_patient_3seed_mean(pref_b, fname)
            if dfa.empty or dfb.empty:
                continue
            merged = dfa.merge(dfb, on="patient_id", suffixes=("_a", "_b")).sort_values("patient_id")
            for metric, hib in (("mean_dice", True), ("mean_hd95", False)):
                res = paired_comparison_metrics(
                    merged[f"{metric}_a"].to_numpy(),
                    merged[f"{metric}_b"].to_numpy(),
                    higher_is_better=hib,
                    seed=42,
                )
                all_rows.append(
                    {
                        "domain": dom_name,
                        "comparison_id": comp_id,
                        "comparison": label,
                        "metric": metric,
                        "is_primary_hypothesis": comp_id in ("H1_primary", "H2_primary") and metric == "mean_dice",
                        **res,
                    }
                )

    full_df = pd.DataFrame(all_rows)
    # Apply Holm adjustment strictly within the pre-specified primary hypothesis family per domain (H1, H2 on mean_dice)
    prim_frames = []
    for dom_name, _ in domains:
        sub = full_df[(full_df["domain"] == dom_name) & (full_df["is_primary_hypothesis"])].copy()
        if not sub.empty:
            prim_frames.append(apply_holm_to_dataframe(sub, p_col="wilcoxon_p_value"))
    prim_df = pd.concat(prim_frames, ignore_index=True) if prim_frames else pd.DataFrame()
    prim_df.to_csv(TABLES_DIR / "primary_hypotheses_holm.csv", index=False)

    # Full table with Holm across all comparisons per domain & metric
    adj_frames = []
    for (dom_name, metric), g in full_df.groupby(["domain", "metric"]):
        adj_frames.append(apply_holm_to_dataframe(g.copy(), p_col="wilcoxon_p_value"))
    full_adj = pd.concat(adj_frames, ignore_index=True)
    full_adj.to_csv(TABLES_DIR / "statistical_comparisons_full.csv", index=False)
    return prim_df, full_adj


def build_ddpf_c6_diagnostics() -> pd.DataFrame:
    diag_frames: list[pd.DataFrame] = []
    for d in sorted(LOGS_DIR.glob("phase8_ddpf_*")):
        p = d / "client_round_diagnostics.csv"
        if not p.is_file():
            continue
        df = pd.read_csv(p)
        df["run_name"] = d.name
        parts = d.name.split("_")
        # Extract scenario and seed cleanly
        s_idx = [i for i, tok in enumerate(parts) if tok.startswith("seed")]
        seed = int(parts[s_idx[0]].replace("seed", "")) if s_idx else 42
        algo = "ddpf_v2_r1" if "ddpf_v2_r1" in d.name else "ddpf_lite"
        sc = d.name.replace(f"phase8_{algo}_", "").replace(f"_seed{seed}", "")
        df["algorithm"] = algo
        df["scenario"] = sc
        df["seed"] = seed
        diag_frames.append(df)

    all_diag = pd.concat(diag_frames, ignore_index=True)
    all_diag.to_csv(TABLES_DIR / "ddpf_all_diagnostics_raw.csv", index=False)

    c6_summary = (
        all_diag.groupby(["scenario", "algorithm", "client_id"], as_index=False)[
            [
                "reliability_score",
                "cos_to_median",
                "norm_ratio",
                "temporal_score",
                "difficulty_score",
                "diversity_score",
                "aggregation_weight",
                "sample_prior",
            ]
        ]
        .mean()
        .round(4)
    )
    c6_summary.to_csv(TABLES_DIR / "ddpf_client_diagnostics_summary.csv", index=False)

    # Check if C6 ever tripped R < 0.25 gate anywhere
    c6_only = all_diag[all_diag["client_id"] == "C6"]
    gate_audit = {
        "c6_total_round_records": int(len(c6_only)),
        "c6_min_reliability_score": round(float(c6_only["reliability_score"].min()), 4),
        "c6_max_reliability_score": round(float(c6_only["reliability_score"].max()), 4),
        "c6_min_cos_to_median": round(float(c6_only["cos_to_median"].min()), 4),
        "c6_max_norm_ratio": round(float(c6_only["norm_ratio"].max()), 4),
        "c6_flagged_below_0_25_count": int((c6_only["reliability_score"] < 0.25).sum()),
    }
    with open(TABLES_DIR / "c6_reliability_gate_audit.json", "w", encoding="utf-8") as f:
        json.dump(gate_audit, f, indent=2)
    return all_diag


def build_centre_before_after_table() -> pd.DataFrame:
    meta = pd.read_csv(META_ALL)[["patient_id", "centre", "diagnosis"]]
    glioma_ids = set(pd.read_csv(META_GLIOMA)["patient_id"].astype(str))

    rows: list[dict[str, Any]] = []
    # Phase 6 zero-shot FedAvg combined_non_iid (3-seed patient mean)
    zs_dfs = [
        pd.read_csv(PROJECT_ROOT / f"results/phase8/track1_zeroshot/per_patient/phase6_matched_fedavg_combined_non_iid_seed{s}_all_cns.csv")
        for s in (42, 43, 44)
    ]
    zs = pd.concat(zs_dfs, ignore_index=True).groupby("patient_id", as_index=False)[["mean_dice", "mean_hd95"]].mean()
    zs = zs.merge(meta, on="patient_id")

    sources = [
        ("Phase6_ZeroShot_FedAvg", zs),
    ]
    for label, prefix in (
        ("Phase8_6C_FedAvg", "phase8_fedavg_combined_non_iid"),
        ("Phase8_6C_DDPF_Lite", "phase8_ddpf_lite_combined_non_iid"),
        ("Phase8_6C_DDPF_v2_R1", "phase8_ddpf_v2_r1_combined_non_iid"),
        ("Phase8_LocalOnly_C6", "phase8_local_only_c6"),
    ):
        df = _load_patient_3seed_mean(prefix, "global_test_brats_africa_all_cns_per_patient.csv").merge(meta, on="patient_id")
        sources.append((label, df))

    for src_name, df in sources:
        for cohort, sub in (("Glioma_only", df[df["patient_id"].isin(glioma_ids)]), ("All_CNS", df)):
            for centre, grp in sub.groupby("centre"):
                rows.append(
                    {
                        "method": src_name,
                        "cohort": cohort,
                        "centre": centre,
                        "n_patients": int(len(grp)),
                        "mean_dice": round(float(grp["mean_dice"].mean()), 4),
                        "mean_hd95": round(float(grp["mean_hd95"].dropna().mean()), 4),
                    }
                )
    out = pd.DataFrame(rows)
    out.to_csv(TABLES_DIR / "africa_centre_before_after_fl.csv", index=False)
    return out


def generate_figures(t2_agg: pd.DataFrame, all_diag: pd.DataFrame, centre_df: pd.DataFrame) -> None:
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)

    # 1. Polished Fig 1: Track 1 Zero-Shot Domain Gap (showing MEDHUB full range!)
    t1 = pd.read_csv(TABLES_DIR / "track1_domain_gap_comparison.csv")
    c_df = pd.read_csv(PROJECT_ROOT / "results/phase8/track1_zeroshot/track1_zeroshot_by_centre.csv")
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.4), constrained_layout=True)
    labels = ["Centralized\nSegResNet", "Centralized\n3D U-Net", "Phase 6\nFedAvg", "Phase 6\nSCAFFOLD", "Phase 6\nDDPF-v1", "Phase 6\nFedProx"]
    sub_tags = [
        ("phase3_centralized_segresnet_seed42",),
        ("phase3_centralized_unet3d_seed42",),
        ("phase6_matched_fedavg_combined_non_iid_seed42", "phase6_matched_fedavg_combined_non_iid_seed43", "phase6_matched_fedavg_combined_non_iid_seed44"),
        ("phase6_matched_scaffold_corrected_combined_non_iid_seed42", "phase6_matched_scaffold_corrected_combined_non_iid_seed43", "phase6_matched_scaffold_corrected_combined_non_iid_seed44"),
        ("phase6_matched_ddpf_neuro_combined_non_iid_seed42", "phase6_matched_ddpf_neuro_combined_non_iid_seed43", "phase6_matched_ddpf_neuro_combined_non_iid_seed44"),
        ("phase6_matched_fedprox_combined_non_iid_seed42", "phase6_matched_fedprox_combined_non_iid_seed43", "phase6_matched_fedprox_combined_non_iid_seed44"),
    ]
    x = np.arange(len(labels))
    w = 0.2
    for j, (cname, ckey, col) in enumerate([
        ("BraTS21 Test (n=188)", "b21", "#2b5c8f"),
        ("Africa Glioma (n=24)", "Glioma_only", "#2ca02c"),
        ("Africa All-CNS (n=37)", "All_CNS", "#ff7f0e"),
        ("Africa OtherNeoplasms (n=13)", "OtherNeoplasms", "#d62728"),
    ]):
        vals = []
        for tags in sub_tags:
            if ckey == "b21":
                vals.append(t1[t1["model_tag"].isin(tags)]["b21_internal_mean_dice"].mean())
            else:
                vals.append(t1[(t1["model_tag"].isin(tags)) & (t1["cohort"] == ckey)]["mean_dice_mean"].mean())
        axes[0].bar(x + (j - 1.5) * w, vals, width=w, label=cname, color=col)
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(labels, fontsize=8.5)
    axes[0].set_ylim(0.55, 0.93)
    axes[0].set_ylabel("Mean Dice Score")
    axes[0].set_title("A. Zero-Shot Generalization & Domain Shift (BraTS21 -> BraTS-Africa)")
    axes[0].legend(fontsize=8, loc="lower left")
    axes[0].grid(axis="y", alpha=0.3)

    c_sub = c_df[c_df["source_scenario"] == "combined_non_iid"]
    centres = ["NKDC", "CRV", "LASUTH", "MEDHUB"]
    x2 = np.arange(len(centres))
    for j, (ckey, clab, col) in enumerate([("Glioma_only", "Glioma-only (n=24)", "#2ca02c"), ("All_CNS", "All-CNS (n=37)", "#ff7f0e")]):
        vals = [c_sub[(c_sub["cohort"] == ckey) & (c_sub["centre"] == c)]["mean_dice_mean"].mean() for c in centres]
        bars = axes[1].bar(x2 + (j - 0.5) * 0.34, vals, width=0.34, label=clab, color=col)
        for b, v in zip(bars, vals):
            axes[1].text(b.get_x() + b.get_width() / 2, v + 0.01, f"{v:.3f}", ha="center", va="bottom", fontsize=7.5)
    axes[1].set_xticks(x2)
    axes[1].set_xticklabels(["NKDC\n(Siemens, n=12/22)", "CRV\n(Siemens, n=7/8)", "LASUTH\n(1.5T, n=1/2)", "MEDHUB\n(GE SIGNA, n=4/5)"], fontsize=8.5)
    axes[1].set_ylim(0.35, 0.93)
    axes[1].set_ylabel("Mean Zero-Shot Dice (Phase 6 FL Models)")
    axes[1].set_title("B. Scanner & Centre Stratification on BraTS-Africa Test")
    axes[1].legend(fontsize=8.5)
    axes[1].grid(axis="y", alpha=0.3)
    fig.savefig(FIGURES_DIR / "fig1_track1_zeroshot_domain_gap.png", dpi=180)
    plt.close(fig)

    # 2. Fig 2: Track 2 Cross-Domain Comparison (3-seed mean +/- std)
    fig, ax = plt.subplots(figsize=(11.5, 5.2), constrained_layout=True)
    order = ["fedavg", "ddpf_lite", "ddpf_v2_r1", "scaffold", "fedprox", "local_only_c6"]
    sub2 = t2_agg.set_index("algorithm").loc[[o for o in order if o in t2_agg["algorithm"].values]].reset_index()
    x = np.arange(len(sub2))
    w = 0.24
    for j, (col_m, col_s, lbl, color) in enumerate([
        ("b21_mean", "b21_std", "BraTS21 Test (n=188)", "#2b5c8f"),
        ("africa_glioma_mean", "africa_glioma_std", "Africa Glioma Test (n=24)", "#2ca02c"),
        ("africa_all_cns_mean", "africa_all_cns_std", "Africa All-CNS Test (n=37)", "#ff7f0e"),
    ]):
        bars = ax.bar(x + (j - 1) * w, sub2[col_m], yerr=sub2[col_s], capsize=3, width=w, label=lbl, color=color)
        for b, v in zip(bars, sub2[col_m]):
            ax.text(b.get_x() + b.get_width() / 2, v + 0.012, f"{v:.3f}", ha="center", va="bottom", fontsize=7.5)
    ax.set_xticks(x)
    ax.set_xticklabels(sub2["algorithm_label"], fontsize=8.5)
    ax.set_ylim(0.50, 0.90)
    ax.set_ylabel("Mean Test Dice (3 seeds +/- SD)")
    ax.set_title("Track 2: Six-Client Cross-Domain FL (C1..C5 BraTS21 + C6 BraTS-Africa) vs Local-Only C6")
    ax.legend(fontsize=8.5, loc="lower left")
    ax.grid(axis="y", alpha=0.3)
    fig.savefig(FIGURES_DIR / "fig2_track2_cross_domain_comparison.png", dpi=180)
    plt.close(fig)

    # 3. Fig 3: DDPF C6 Diagnostics across Rounds 1..10 (combined_non_iid, 3 seeds)
    c_comb = all_diag[all_diag["scenario"] == "combined_non_iid"]
    fig, axes = plt.subplots(1, 3, figsize=(14.5, 4.4), constrained_layout=True)
    for algo, col, lbl in (("ddpf_lite", "#1f77b4", "DDPF-Lite"), ("ddpf_v2_r1", "#d62728", "DDPF-Neuro v2 R1")):
        c6 = c_comb[(c_comb["algorithm"] == algo) & (c_comb["client_id"] == "C6")].groupby("round").mean(numeric_only=True)
        axes[0].plot(c6.index, c6["reliability_score"], marker="o", color=col, label=f"{lbl} C6 R_k")
        axes[1].plot(c6.index, c6["cos_to_median"], marker="s", color=col, label=f"{lbl} cos(theta)")
        axes[2].plot(c6.index, c6["aggregation_weight"], marker="^", color=col, label=f"{lbl} w_C6")
    axes[0].axhline(0.25, color="black", ls="--", lw=1.0, label="Gate threshold (0.25)")
    axes[0].set_ylim(0.0, 1.0)
    axes[0].set_title("A. C6 Reliability Score R_k^t")
    axes[0].set_xlabel("Round")
    axes[0].legend(fontsize=8)
    axes[0].grid(alpha=0.3)

    axes[1].axhline(-0.15, color="black", ls="--", lw=1.0, label="Cos floor (-0.15)")
    axes[1].set_title("B. C6 Cosine Similarity to Median Update")
    axes[1].set_xlabel("Round")
    axes[1].legend(fontsize=8)
    axes[1].grid(alpha=0.3)

    axes[2].axhline(0.0611, color="gray", ls="--", lw=1.2, label="Sample prior p_C6 (0.0611)")
    axes[2].set_title("C. C6 Aggregation Weight w_C6 vs Sample Prior")
    axes[2].set_xlabel("Round")
    axes[2].legend(fontsize=8)
    axes[2].grid(alpha=0.3)
    fig.savefig(FIGURES_DIR / "fig3_ddpf_c6_diagnostics.png", dpi=180)
    plt.close(fig)

    # 4. Fig 5: Per-Centre Before vs After 6-Client FL on BraTS-Africa
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8), constrained_layout=True)
    methods = ["Phase6_ZeroShot_FedAvg", "Phase8_6C_FedAvg", "Phase8_6C_DDPF_Lite", "Phase8_6C_DDPF_v2_R1", "Phase8_LocalOnly_C6"]
    m_lbls = ["Zero-Shot\nPhase6 FedAvg", "6C FedAvg", "6C DDPF-Lite", "6C DDPF-v2-R1", "Local-Only C6"]
    cols = ["#7f7f7f", "#2b5c8f", "#2ca02c", "#d62728", "#ff7f0e"]
    for idx_ax, (cohort, title) in enumerate([("Glioma_only", "A. Glioma-only (n=24)"), ("All_CNS", "B. All-CNS (n=37)")]):
        sub_c = centre_df[centre_df["cohort"] == cohort]
        centres = ["NKDC", "CRV", "MEDHUB", "LASUTH"]
        xc = np.arange(len(centres))
        w = 0.16
        for j, (m, ml, ccol) in enumerate(zip(methods, m_lbls, cols)):
            vals = [sub_c[(sub_c["method"] == m) & (sub_c["centre"] == ctr)]["mean_dice"].mean() for ctr in centres]
            axes[idx_ax].bar(xc + (j - 2) * w, vals, width=w, label=ml, color=ccol)
        axes[idx_ax].set_xticks(xc)
        axes[idx_ax].set_xticklabels(centres, fontsize=9)
        axes[idx_ax].set_ylim(0.30, 0.92)
        axes[idx_ax].set_ylabel("Mean Test Dice")
        axes[idx_ax].set_title(title)
        axes[idx_ax].legend(fontsize=7.5, loc="lower left")
        axes[idx_ax].grid(axis="y", alpha=0.3)
    fig.savefig(FIGURES_DIR / "fig5_per_centre_clinical_breakdown.png", dpi=180)
    plt.close(fig)

    # 5. Fig 4: Track 3 Matrix + Client-Matched Personalization (generated if track3 CSV exists)
    t3_path = PROJECT_ROOT / "results/phase8/track3/track3_matrix_summary.csv"
    cm_path = PROJECT_ROOT / "results/phase8/track3/track3_client_matched_pers.csv"
    if t3_path.is_file():
        t3 = pd.read_csv(t3_path)
        fig, axes = plt.subplots(1, 2, figsize=(13.5, 4.8), constrained_layout=True)
        scenarios = ["iid", "quantity_skew", "tumour_burden_skew", "region_skew", "combined_non_iid"]
        sc_present = [s for s in scenarios if s in t3["scenario"].values]
        xs = np.arange(len(sc_present))
        for j, (algo, lbl, col) in enumerate([("fedavg", "FedAvg", "#2b5c8f"), ("ddpf_lite", "DDPF-Lite", "#2ca02c"), ("ddpf_v2_r1", "DDPF-v2-R1", "#d62728")]):
            vals = [t3[(t3["scenario"] == s) & (t3["algorithm"] == algo)]["africa_glioma_dice"].mean() for s in sc_present]
            axes[0].bar(xs + (j - 1) * 0.25, vals, width=0.25, label=lbl, color=col)
        axes[0].set_xticks(xs)
        axes[0].set_xticklabels([s.replace("_", "\n") for s in sc_present], fontsize=8)
        axes[0].set_ylim(0.70, 0.86)
        axes[0].set_ylabel("Africa Glioma Global Dice")
        axes[0].set_title("A. Six-Client Global Africa Performance Across Heterogeneity Scenarios")
        axes[0].legend(fontsize=8)
        axes[0].grid(axis="y", alpha=0.3)

        if cm_path.is_file():
            cm = pd.read_csv(cm_path)
            cm_agg = cm.groupby(["scenario", "algorithm"], as_index=False)[["global_matched_dice", "pers_matched_dice"]].mean()
            pairs = [f"{r['scenario'].replace('_',' ')[:12]}\n{r['algorithm']}" for _, r in cm_agg.iterrows()]
            xp = np.arange(len(cm_agg))
            axes[1].bar(xp - 0.18, cm_agg["global_matched_dice"], width=0.36, label="Global Consensus", color="#2b5c8f")
            axes[1].bar(xp + 0.18, cm_agg["pers_matched_dice"], width=0.36, label="Ditto Personalized", color="#ff7f0e")
            axes[1].set_xticks(xp)
            axes[1].set_xticklabels(pairs, fontsize=7, rotation=20)
            axes[1].set_ylim(0.65, 0.88)
            axes[1].set_ylabel("Mean Client-Matched Dice (C1..C6)")
            axes[1].set_title("B. Client-Matched Global vs Ditto Personalized (Eligible Scenarios Only)")
            axes[1].legend(fontsize=8)
            axes[1].grid(axis="y", alpha=0.3)
        fig.savefig(FIGURES_DIR / "fig4_track3_heterogeneity_personalization.png", dpi=180)
        plt.close(fig)


def main() -> None:
    TABLES_DIR.mkdir(parents=True, exist_ok=True)
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    t2_agg = build_track2_multiseed_table()
    prim_df, full_adj = build_statistical_comparisons()
    all_diag = build_ddpf_c6_diagnostics()
    centre_df = build_centre_before_after_table()
    generate_figures(t2_agg, all_diag, centre_df)

    print("=== TRACK 2 MULTI-SEED SUMMARY ===")
    print(t2_agg[["algorithm_label", "n_seeds", "b21_mean", "b21_std", "africa_glioma_mean", "africa_glioma_std", "africa_all_cns_mean", "c6_pers_glioma_mean"]].to_string(index=False))
    print("\n=== PRIMARY HYPOTHESES (H1, H2) HOLM-ADJUSTED ===")
    print(prim_df[["domain", "comparison", "n", "mean_a", "mean_b", "mean_diff", "ci95_low", "ci95_high", "wilcoxon_p_value", "wilcoxon_p_value_holm", "cohens_d_paired", "cliffs_delta", "significant_holm_0_05"]].to_string(index=False))


if __name__ == "__main__":
    main()
