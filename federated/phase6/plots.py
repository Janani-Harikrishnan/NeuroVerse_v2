"""Publication-quality Phase 6 figures under results/phase6/figures/."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def generate_phase6_figures(
    matched_df: pd.DataFrame,
    ablation_df: pd.DataFrame,
    robustness_df: pd.DataFrame,
    reliability_df: pd.DataFrame,
    figures_dir: Path,
) -> list[Path]:
    """Generate publication-quality Phase 6 charts from verified Phase 6 CSV outputs."""
    figures_dir.mkdir(parents=True, exist_ok=True)
    figs: list[Path] = []
    plt.rcParams.update({"font.size": 10, "axes.grid": True, "grid.alpha": 0.25})

    # 1. Matched-Horizon Comparison across 5 Scenarios (Global Test Mean Dice & Worst-Client)
    if not matched_df.empty:
        df1 = matched_df.copy()
        agg = (
            df1.groupby(["scenario", "algorithm_label"], as_index=False)
            .agg(
                global_mean=("global_test_mean_dice", "mean"),
                global_std=("global_test_mean_dice", "std"),
                worst_mean=("client_eval_worst_dice", "mean"),
                worst_std=("client_eval_worst_dice", "std"),
            )
        )
        scen_order = [
            s
            for s in ("iid", "quantity_skew", "tumour_burden_skew", "region_skew", "combined_non_iid")
            if s in agg["scenario"].values
        ]
        algo_order = [
            a
            for a in ("FedAvg", "FedProx", "Corrected SCAFFOLD", "DDPF-Neuro")
            if a in agg["algorithm_label"].values
        ]

        fig, axes = plt.subplots(1, 2, figsize=(15, 5.5), sharey=True)
        x = np.arange(len(scen_order))
        w = 0.19
        for idx, al in enumerate(algo_order):
            sub = agg[agg["algorithm_label"] == al].set_index("scenario").reindex(scen_order)
            offset = (idx - (len(algo_order) - 1) / 2.0) * w
            axes[0].bar(
                x + offset,
                sub["global_mean"].fillna(0.0),
                w,
                yerr=sub["global_std"].fillna(0.0),
                capsize=3,
                label=al,
            )
            axes[1].bar(
                x + offset,
                sub["worst_mean"].fillna(0.0),
                w,
                yerr=sub["worst_std"].fillna(0.0),
                capsize=3,
                label=al,
            )
        axes[0].set_title("Matched-Horizon Global Held-Out Test Mean Dice")
        axes[1].set_title("Worst-Client Held-Out Test Dice")
        for ax in axes:
            ax.set_xticks(x)
            ax.set_xticklabels(scen_order, rotation=20, ha="right")
            ax.set_ylim(0.50, 0.90)
            ax.set_ylabel("Dice Score (188 Test Patients)")
            ax.legend(fontsize=8)
        fig.suptitle("Phase 6 Matched Comparison (10 Rounds, Matched InstanceNorm3d + Dropout 0.1)", fontweight="bold")
        fig.tight_layout()
        p1 = figures_dir / "phase6_matched_comparison.png"
        fig.savefig(p1, dpi=200, bbox_inches="tight")
        plt.close(fig)
        figs.append(p1)

    # 2. Component Ablation Bar Chart
    if not ablation_df.empty:
        ab = (
            ablation_df.groupby("variant_label", sort=False, as_index=False)
            .agg(
                global_mean=("global_test_mean_dice", "mean"),
                pers_mean=("pers_test_mean_dice", "mean"),
                worst_mean=("client_eval_worst_dice", "mean"),
            )
        )
        fig, ax = plt.subplots(figsize=(11, 5.2))
        x = np.arange(len(ab))
        w = 0.25
        ax.bar(x - w, ab["global_mean"], w, label="Global Test Mean Dice")
        ax.bar(x, ab["pers_mean"].fillna(0.0), w, label="Personalized Mean-Client Dice")
        ax.bar(x + w, ab["worst_mean"], w, label="Worst-Client Dice")
        ax.set_xticks(x)
        ax.set_xticklabels(ab["variant_label"], rotation=22, ha="right")
        ax.set_ylim(0.55, 0.88)
        ax.set_ylabel("Held-Out Test Dice (188 Patients)")
        ax.set_title("Phase 6 Component Ablation Study (Combined Non-IID, 10 Rounds)")
        ax.legend()
        fig.tight_layout()
        p2 = figures_dir / "phase6_component_ablation.png"
        fig.savefig(p2, dpi=200, bbox_inches="tight")
        plt.close(fig)
        figs.append(p2)

    # 3. Robustness Stress Evaluation
    if not robustness_df.empty:
        short_stress = {
            "sign_flip_c4": "Sign-Flip C4",
            "gaussian_noise_c4": "Gaussian Noise C4",
            "client_outage_c1_c3": "Client Outage C1,C3",
            "unequal_participation": "Unequal Part. (0.6)",
        }
        fig, ax = plt.subplots(figsize=(12.5, 5.2))
        x = np.arange(len(robustness_df))
        w = 0.34
        ax.bar(x - w / 2, robustness_df["global_test_mean_dice"], w, label="Global Test Mean Dice")
        ax.bar(x + w / 2, robustness_df["client_eval_worst_dice"], w, label="Worst-Client Dice")
        ax.set_xticks(x)
        ax.set_xticklabels(
            [f"{short_stress.get(r['stress_key'], r['stress_key'])}\n({r['method_label']})" for _, r in robustness_df.iterrows()],
            rotation=22,
            ha="right",
            fontsize=8.5,
        )
        ax.set_ylim(0.50, 0.90)
        ax.set_ylabel("Held-Out Test Dice (188 Patients)")
        ax.set_title("Phase 6 Robustness Under Simulated Client Corruption, Outages & Unequal Participation")
        ax.legend()
        fig.tight_layout()
        p3 = figures_dir / "phase6_robustness_stress.png"
        fig.savefig(p3, dpi=200, bbox_inches="tight")
        plt.close(fig)
        figs.append(p3)

    # 4. Reliability & Calibration Comparison (ECE, Brier, Error-AUROC, ET Spearman)
    if not reliability_df.empty:
        fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.5))
        x = np.arange(len(reliability_df))
        labels = reliability_df["method_label"].tolist()
        axes[0].bar(x, reliability_df["ece_mean"])
        axes[0].set_title("Expected Calibration Error (Lower Better)")
        axes[0].set_ylabel("ECE (15 bins)")

        axes[1].bar(x, reliability_df["brier_mean"], color="tab:orange")
        axes[1].set_title("Multi-Class Brier Score (Lower Better)")
        axes[1].set_ylabel("Brier Score")

        axes[2].bar(x - 0.18, reliability_df["voxel_error_auroc_entropy"], 0.35, label="Error AUROC")
        axes[2].bar(x + 0.18, reliability_df["ET_spearman_entropy_vs_error"], 0.35, label="ET Spearman")
        axes[2].set_title("Error Detection & Uncertainty Correlation")
        axes[2].set_ylim(0.0, 1.0)
        axes[2].legend(fontsize=8)

        for ax in axes:
            ax.set_xticks(x)
            ax.set_xticklabels(labels, rotation=20, ha="right")
        fig.suptitle("Phase 6 Calibration & Uncertainty Reliability (Held-Out Test)", fontweight="bold")
        fig.tight_layout()
        p4 = figures_dir / "phase6_reliability_calibration.png"
        fig.savefig(p4, dpi=200, bbox_inches="tight")
        plt.close(fig)
        figs.append(p4)

    return figs
