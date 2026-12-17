"""Stage 6 visualization suite for Phase 4 federated learning baselines."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ALGO_LABELS = {
    "fedavg": "FedAvg",
    "fedprox": "FedProx",
    "scaffold": "SCAFFOLD",
    "fedbn": "FedBN",
}
ALGO_COLORS = {
    "fedavg": "#1f77b4",
    "fedprox": "#ff7f0e",
    "scaffold": "#2ca02c",
    "fedbn": "#9467bd",
}
SCENARIO_LABELS = {
    "iid": "IID",
    "quantity_skew": "Quantity Skew",
    "tumour_burden_skew": "Burden Skew",
    "region_skew": "Region Skew",
    "combined_non_iid": "Combined Non-IID",
}


def generate_federated_figures(
    runs: list[dict[str, Any]],
    round_df: pd.DataFrame,
    client_df: pd.DataFrame,
    comp_df: pd.DataFrame,
    figures_dir: Path,
) -> list[Path]:
    """Generate all 7 required Phase 4 comparison figures."""
    figures_dir.mkdir(parents=True, exist_ok=True)
    saved: list[Path] = []
    scenarios_present = [
        s for s in SCENARIO_LABELS.keys() if s in set(comp_df["Scenario_Key"])
    ]
    algos_present = [
        a for a in ALGO_LABELS.keys() if a in set(comp_df["Algorithm_Key"])
    ]

    # 1. Federated training-loss curves
    n_scen = max(1, len(scenarios_present))
    fig, axes = plt.subplots(1, n_scen, figsize=(4.3 * n_scen, 4.0), dpi=150, sharey=True)
    if n_scen == 1:
        axes = [axes]
    for ax, scen in zip(axes, scenarios_present):
        sub_s = round_df[round_df["scenario"] == scen]
        for algo in algos_present:
            sub_a = sub_s[sub_s["algorithm"] == algo].sort_values("round")
            if not sub_a.empty:
                ax.plot(
                    sub_a["round"],
                    sub_a["train_total_loss"],
                    marker="o",
                    markersize=3,
                    color=ALGO_COLORS[algo],
                    label=ALGO_LABELS[algo],
                )
        ax.set_title(SCENARIO_LABELS[scen], fontsize=10)
        ax.set_xlabel("Communication Round")
        ax.grid(linestyle="--", alpha=0.35)
    axes[0].set_ylabel("Mean Local Training Loss")
    handles, labels = axes[0].get_legend_handles_labels()
    if handles:
        fig.legend(handles, labels, loc="upper center", ncol=len(algos_present), bbox_to_anchor=(0.5, 1.03))
    fig.suptitle("Phase 4: Federated Training Loss vs. Communication Rounds", y=1.09)
    fig.tight_layout()
    p1 = figures_dir / "fl_training_loss_curves.png"
    fig.savefig(p1, bbox_inches="tight")
    plt.close(fig)
    saved.append(p1)

    # 2. Validation Mean Dice vs. communication rounds
    fig, axes = plt.subplots(1, n_scen, figsize=(4.3 * n_scen, 4.0), dpi=150, sharey=True)
    if n_scen == 1:
        axes = [axes]
    for ax, scen in zip(axes, scenarios_present):
        sub_s = round_df[round_df["scenario"] == scen]
        for algo in algos_present:
            sub_a = sub_s[sub_s["algorithm"] == algo].dropna(subset=["val_mean_dice"]).sort_values("round")
            if not sub_a.empty:
                ax.plot(
                    sub_a["round"],
                    sub_a["val_mean_dice"],
                    marker="s",
                    markersize=4,
                    color=ALGO_COLORS[algo],
                    label=ALGO_LABELS[algo],
                )
        ax.axhline(0.8764, color="black", linestyle=":", linewidth=1.0, label="Centralized UNet Val (0.8764)")
        ax.set_title(SCENARIO_LABELS[scen], fontsize=10)
        ax.set_xlabel("Communication Round")
        ax.set_ylim(0.4, 0.95)
        ax.grid(linestyle="--", alpha=0.35)
    axes[0].set_ylabel("Validation Mean Dice")
    handles, labels = axes[0].get_legend_handles_labels()
    if handles:
        fig.legend(handles, labels, loc="upper center", ncol=min(5, len(labels)), bbox_to_anchor=(0.5, 1.04))
    fig.suptitle("Phase 4: Validation Mean Dice vs. Communication Rounds", y=1.10)
    fig.tight_layout()
    p2 = figures_dir / "fl_val_dice_curves.png"
    fig.savefig(p2, bbox_inches="tight")
    plt.close(fig)
    saved.append(p2)

    # 3. WT, TC, ET Dice comparison
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.6), dpi=150, sharey=True)
    x = np.arange(n_scen)
    width = 0.8 / max(1, len(algos_present))
    for ax_i, (reg_col, reg_title) in zip(
        axes, [("WT Dice", "Whole Tumour (WT)"), ("TC Dice", "Tumour Core (TC)"), ("ET Dice", "Enhancing Tumour (ET)")]
    ):
        for j, algo in enumerate(algos_present):
            vals = []
            for scen in scenarios_present:
                row = comp_df[(comp_df["Algorithm_Key"] == algo) & (comp_df["Scenario_Key"] == scen)]
                vals.append(float(row[reg_col].iloc[0]) if not row.empty else np.nan)
            ax_i.bar(x + (j - (len(algos_present) - 1) / 2) * width, vals, width, label=ALGO_LABELS[algo], color=ALGO_COLORS[algo])
        ax_i.set_title(reg_title)
        ax_i.set_xticks(x)
        ax_i.set_xticklabels([SCENARIO_LABELS[s] for s in scenarios_present], rotation=20, ha="right", fontsize=8)
        ax_i.set_ylim(0.5, 0.98)
        ax_i.grid(axis="y", linestyle="--", alpha=0.35)
    axes[0].set_ylabel("Held-Out Test Dice")
    handles, labels = axes[0].get_legend_handles_labels()
    if handles:
        fig.legend(handles, labels, loc="upper center", ncol=len(algos_present), bbox_to_anchor=(0.5, 1.02))
    fig.suptitle("Phase 4: Held-Out Test WT, TC, and ET Dice Comparison", y=1.08)
    fig.tight_layout()
    p3 = figures_dir / "fl_region_dice_comparison.png"
    fig.savefig(p3, bbox_inches="tight")
    plt.close(fig)
    saved.append(p3)

    # 4. Algorithm x Scenario Test Mean Dice heatmap
    mat = np.full((len(algos_present), n_scen), np.nan)
    for i, algo in enumerate(algos_present):
        for j, scen in enumerate(scenarios_present):
            row = comp_df[(comp_df["Algorithm_Key"] == algo) & (comp_df["Scenario_Key"] == scen)]
            if not row.empty:
                mat[i, j] = float(row["Test Mean Dice"].iloc[0])
    fig, ax = plt.subplots(figsize=(max(6.5, 1.7 * n_scen), 4.0), dpi=150)
    im = ax.imshow(mat, cmap="YlGnBu", aspect="auto", vmin=np.nanmin(mat) - 0.02, vmax=min(0.92, np.nanmax(mat) + 0.01))
    ax.set_xticks(np.arange(n_scen))
    ax.set_xticklabels([SCENARIO_LABELS[s] for s in scenarios_present], rotation=15, ha="right")
    ax.set_yticks(np.arange(len(algos_present)))
    ax.set_yticklabels([ALGO_LABELS[a] for a in algos_present])
    for i in range(len(algos_present)):
        for j in range(n_scen):
            if np.isfinite(mat[i, j]):
                ax.text(j, i, f"{mat[i, j]:.4f}", ha="center", va="center", color="black", fontsize=9, fontweight="bold")
    fig.colorbar(im, ax=ax, label="Held-Out Test Mean Dice")
    ax.set_title("Phase 4: Test Mean Dice Across Algorithms and Scenarios\n(Centralized 3D U-Net Ref = 0.8660)")
    fig.tight_layout()
    p4 = figures_dir / "fl_algorithm_scenario_heatmap.png"
    fig.savefig(p4)
    plt.close(fig)
    saved.append(p4)

    # 5. Mean-client vs Worst-client Dice
    fig, ax = plt.subplots(figsize=(max(7.5, 2.2 * n_scen), 4.8), dpi=150)
    x_pos = np.arange(len(comp_df))
    labels_x = [f"{r['Algorithm']}\n({SCENARIO_LABELS[r['Scenario_Key']]})" for _, r in comp_df.iterrows()]
    w = 0.35
    ax.bar(x_pos - w / 2, comp_df["Mean-client Dice"], w, label="Mean-Client Test Dice", color="#3498db")
    ax.bar(x_pos + w / 2, comp_df["Worst-client Dice"], w, label="Worst-Client Test Dice", color="#e74c3c")
    ax.axhline(0.8660, color="black", linestyle="--", linewidth=1.0, label="Centralized 3D U-Net (0.8660)")
    ax.set_xticks(x_pos)
    ax.set_xticklabels(labels_x, rotation=30, ha="right", fontsize=8)
    ax.set_ylabel("Held-Out Test Mean Dice")
    ax.set_ylim(0.4, 0.95)
    ax.set_title("Phase 4: Mean-Client vs. Worst-Client Performance")
    ax.legend()
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    fig.tight_layout()
    p5 = figures_dir / "fl_mean_vs_worst_client.png"
    fig.savefig(p5)
    plt.close(fig)
    saved.append(p5)

    # 6. Per-client C1..C5 Test Mean Dice across scenarios
    fig, axes = plt.subplots(1, n_scen, figsize=(4.3 * n_scen, 4.2), dpi=150, sharey=True)
    if n_scen == 1:
        axes = [axes]
    cids = ["C1", "C2", "C3", "C4", "C5"]
    cx = np.arange(len(cids))
    for ax, scen in zip(axes, scenarios_present):
        sub_s = client_df[client_df["scenario"] == scen]
        for j, algo in enumerate(algos_present):
            sub_a = sub_s[sub_s["algorithm"] == algo]
            vals = [
                float(sub_a[sub_a["client_id"] == c]["mean_dice_mean"].iloc[0])
                if not sub_a[sub_a["client_id"] == c].empty
                else np.nan
                for c in cids
            ]
            ax.plot(cx, vals, marker="o", color=ALGO_COLORS[algo], label=ALGO_LABELS[algo])
        ax.set_xticks(cx)
        ax.set_xticklabels(cids)
        ax.set_title(SCENARIO_LABELS[scen], fontsize=10)
        ax.set_ylim(0.4, 0.95)
        ax.grid(linestyle="--", alpha=0.35)
    axes[0].set_ylabel("Per-Client Held-Out Test Mean Dice")
    handles, labels = axes[0].get_legend_handles_labels()
    if handles:
        fig.legend(handles, labels, loc="upper center", ncol=len(algos_present), bbox_to_anchor=(0.5, 1.03))
    fig.suptitle("Phase 4: Per-Client (C1–C5) Held-Out Test Mean Dice", y=1.09)
    fig.tight_layout()
    p6 = figures_dir / "fl_per_client_performance.png"
    fig.savefig(p6, bbox_inches="tight")
    plt.close(fig)
    saved.append(p6)

    # 7. Communication cost & training time comparison
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5), dpi=150)
    ordered_labels = [ALGO_LABELS[a] for a in algos_present]
    comm_by_algo = comp_df.groupby("Algorithm", sort=False)["Communication Cost (MB)"].mean().reindex(ordered_labels)
    time_by_algo = comp_df.groupby("Algorithm", sort=False)["Training Time (s)"].mean().reindex(ordered_labels)
    algo_cols = [ALGO_COLORS[a] for a in algos_present]
    axes[0].bar(comm_by_algo.index, comm_by_algo.values, color=algo_cols)
    axes[0].set_title("Mean Total Communication Cost (10 Rounds, 5 Clients)")
    axes[0].set_ylabel("Total Payload (MB)")
    axes[0].grid(axis="y", linestyle="--", alpha=0.35)
    for xi, v in enumerate(comm_by_algo.values):
        axes[0].text(xi, v, f"{v:,.0f} MB", ha="center", va="bottom", fontsize=8)

    axes[1].bar(time_by_algo.index, time_by_algo.values / 60.0, color=algo_cols)
    axes[1].set_title("Mean Wall-Clock Simulation Time (10 Rounds)")
    axes[1].set_ylabel("Time (minutes)")
    axes[1].grid(axis="y", linestyle="--", alpha=0.35)
    for xi, v in enumerate(time_by_algo.values / 60.0):
        axes[1].text(xi, v, f"{v:.1f} m", ha="center", va="bottom", fontsize=8)
    fig.suptitle("Phase 4: Communication Cost & Runtime Comparison", y=1.02)
    fig.tight_layout()
    p7 = figures_dir / "fl_comm_and_runtime.png"
    fig.savefig(p7, bbox_inches="tight")
    plt.close(fig)
    saved.append(p7)

    return saved
