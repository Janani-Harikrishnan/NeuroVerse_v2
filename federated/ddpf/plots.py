"""Visualization utilities for DDPF-Neuro pilot diagnostics and uncertainty calibration."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def generate_ddpf_pilot_figures(
    ddpf_history: pd.DataFrame,
    ddpf_diag: pd.DataFrame,
    ddpf_pers_test: pd.DataFrame,
    fedavg_history: pd.DataFrame | None,
    val_unc_df: pd.DataFrame | None,
    figures_dir: Path,
) -> list[Path]:
    """Generate diagnostic plots for the DDPF-Neuro pilot under results/figures/ddpf/."""
    figures_dir.mkdir(parents=True, exist_ok=True)
    generated: list[Path] = []
    plt.rcParams.update({"font.size": 10, "axes.grid": True, "grid.alpha": 0.25})

    # 1. Client Difficulty, Reliability, Diversity & Aggregation Weights across Rounds
    fig, axes = plt.subplots(2, 2, figsize=(13, 9), sharex=True)
    panels = [
        ("difficulty_score", "Component A: Intrinsic Difficulty $D_k^t$"),
        ("reliability_score", "Component B: Update Reliability $R_k^t$"),
        ("diversity_score", "Component C: Distributional Diversity $\\Psi_k^t$"),
        ("aggregation_weight", "Component D: Final Weight $w_k^t$ vs FedAvg Prior"),
    ]
    cids = sorted(ddpf_diag["client_id"].unique())
    for ax, (col, title) in zip(axes.flat, panels):
        for cid in cids:
            sub = ddpf_diag[ddpf_diag["client_id"] == cid].sort_values("round")
            ax.plot(sub["round"], sub[col], marker="o", linewidth=2, label=cid)
            if col == "aggregation_weight":
                ax.axhline(float(sub["sample_prior"].iloc[0]), linestyle="--", alpha=0.35, linewidth=1)
        ax.set_title(title)
        ax.set_ylabel(col)
        ax.set_ylim(-0.02, 1.05 if col != "aggregation_weight" else 0.50)
        ax.legend(ncol=3, fontsize=8)
    axes[1, 0].set_xlabel("Communication Round")
    axes[1, 1].set_xlabel("Communication Round")
    fig.suptitle("DDPF-Neuro Pilot (Combined Non-IID): Client Scores & Aggregation Weights", fontsize=12, fontweight="bold")
    fig.tight_layout()
    p1 = figures_dir / "ddpf_pilot_client_dynamics.png"
    fig.savefig(p1, dpi=180, bbox_inches="tight")
    plt.close(fig)
    generated.append(p1)

    # 2. Global Validation Dice Trajectory: DDPF-Neuro vs FedAvg (rounds 1..5)
    fig, ax = plt.subplots(figsize=(8.5, 5))
    h_val = ddpf_history.dropna(subset=["val_mean_dice"])
    ax.plot(h_val["round"], h_val["val_mean_dice"], marker="o", linewidth=2.4, label="DDPF-Neuro Global Val Mean Dice")
    if fedavg_history is not None:
        f_val = fedavg_history[fedavg_history["round"] <= ddpf_history["round"].max()].dropna(subset=["val_mean_dice"])
        if not f_val.empty:
            ax.plot(f_val["round"], f_val["val_mean_dice"], marker="s", linestyle="--", linewidth=2.0, label="FedAvg (Phase 4 Combined Non-IID, Rounds 2 & 4)")
    ax.set_title("Validation Mean Dice Progression: DDPF-Neuro Pilot vs FedAvg Reference")
    ax.set_xlabel("Communication Round")
    ax.set_ylabel("Validation Mean Dice (187 Patients)")
    ax.set_xticks(sorted(ddpf_history["round"].unique()))
    ax.legend()
    fig.tight_layout()
    p2 = figures_dir / "ddpf_pilot_val_comparison.png"
    fig.savefig(p2, dpi=180, bbox_inches="tight")
    plt.close(fig)
    generated.append(p2)

    # 3. Per-Client Personalized Test Performance (C1..C5)
    fig, ax = plt.subplots(figsize=(9, 5))
    x = np.arange(len(ddpf_pers_test))
    width = 0.22
    ax.bar(x - width, ddpf_pers_test["WT_dice_mean"], width, label="WT Dice")
    ax.bar(x, ddpf_pers_test["TC_dice_mean"], width, label="TC Dice")
    ax.bar(x + width, ddpf_pers_test["ET_dice_mean"], width, label="ET Dice")
    ax.plot(x, ddpf_pers_test["mean_dice_mean"], color="black", marker="D", linewidth=1.8, label="Mean Dice")
    ax.set_xticks(x)
    ax.set_xticklabels(ddpf_pers_test["client_id"])
    ax.set_ylim(0.0, 1.0)
    ax.set_ylabel("Dice Score (188 Held-Out Test Patients)")
    ax.set_title("DDPF-Neuro Pilot: Personalized Client Test Performance Across C1–C5")
    ax.legend()
    fig.tight_layout()
    p3 = figures_dir / "ddpf_pilot_personalized_clients.png"
    fig.savefig(p3, dpi=180, bbox_inches="tight")
    plt.close(fig)
    generated.append(p3)

    # 4. Uncertainty vs Error Validation Calibration (if provided)
    if val_unc_df is not None and not val_unc_df.empty:
        fig, axes = plt.subplots(1, 3, figsize=(14, 4.5))
        for ax, reg in zip(axes, ("WT", "TC", "ET")):
            ax.scatter(val_unc_df[f"{reg}_entropy"], val_unc_df[f"{reg}_error"], alpha=0.65, s=28)
            ax.set_xlabel(f"{reg} Mean Predictive Entropy")
            ax.set_ylabel(f"{reg} Error (1 - Dice)")
            ax.set_title(f"{reg}: Uncertainty vs. Segmentation Error")
        fig.suptitle("MC Dropout Calibration on BraTS 2021 Validation Patients", fontsize=12, fontweight="bold")
        fig.tight_layout()
        p4 = figures_dir / "ddpf_mc_uncertainty_calibration.png"
        fig.savefig(p4, dpi=180, bbox_inches="tight")
        plt.close(fig)
        generated.append(p4)

    return generated
