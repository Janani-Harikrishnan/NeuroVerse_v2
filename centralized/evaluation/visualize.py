"""Visualization utilities for Phase 3 centralized baselines."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def plot_training_curves(
    run_logs: dict[str, list[Path]], out_path: Path
) -> Path:
    """Plot training loss and validation WT/TC/ET/Mean Dice curves per architecture."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8), dpi=150)

    colors = {"unet3d": "#1f77b4", "segresnet": "#d62728"}
    labels_pretty = {"unet3d": "3D U-Net", "segresnet": "SegResNet"}

    for arch, hist_paths in run_logs.items():
        col = colors.get(arch, "#2ca02c")
        lbl = labels_pretty.get(arch, arch)
        dfs = [pd.read_csv(p) for p in hist_paths]
        # Plot individual seeds faintly and mean prominently
        for i, df in enumerate(dfs):
            axes[0].plot(
                df["epoch"],
                df["train_loss"],
                color=col,
                alpha=0.25 if len(dfs) > 1 else 0.9,
                linewidth=1.2 if len(dfs) > 1 else 2.0,
                label=lbl if (len(dfs) == 1 and i == 0) else None,
            )
            val_df = df.dropna(subset=["val_mean_dice"])
            axes[1].plot(
                val_df["epoch"],
                val_df["val_mean_dice"],
                marker="o",
                markersize=3,
                color=col,
                alpha=0.25 if len(dfs) > 1 else 0.9,
                linewidth=1.2 if len(dfs) > 1 else 2.0,
                label=lbl if (len(dfs) == 1 and i == 0) else None,
            )
        if len(dfs) > 1:
            merged = pd.concat(dfs, ignore_index=True)
            grp = merged.groupby("epoch", as_index=False).mean(numeric_only=True)
            axes[0].plot(grp["epoch"], grp["train_loss"], color=col, linewidth=2.2, label=f"{lbl} (mean)")
            vgrp = grp.dropna(subset=["val_mean_dice"])
            axes[1].plot(
                vgrp["epoch"],
                vgrp["val_mean_dice"],
                marker="o",
                markersize=4,
                color=col,
                linewidth=2.2,
                label=f"{lbl} (mean)",
            )

    axes[0].set_title("Training Loss (Dice + Cross-Entropy)")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Loss")
    axes[0].grid(linestyle="--", alpha=0.35)
    axes[0].legend()

    axes[1].set_title("Validation Mean Dice (WT / TC / ET Average)")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Mean Dice")
    axes[1].set_ylim(0.0, 1.0)
    axes[1].grid(linestyle="--", alpha=0.35)
    axes[1].legend()

    fig.suptitle("Phase 3 Centralized Baselines: Training & Validation Dynamics", y=1.02)
    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    return out_path


def plot_qualitative_overlays(
    patient_ids: list[str],
    test_data_dir: Path,
    unet_pred_dir: Path,
    segresnet_pred_dir: Path,
    out_path: Path,
) -> Path:
    """Create axial-slice qualitative comparisons: FLAIR, T1ce, GT, 3D U-Net, SegResNet."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    n_rows = len(patient_ids)
    fig, axes = plt.subplots(n_rows, 5, figsize=(15, 3.1 * n_rows), dpi=150)
    if n_rows == 1:
        axes = axes[None, :]

    cmap_seg = matplotlib.colors.ListedColormap(
        [(0, 0, 0, 0), (0.95, 0.55, 0.1, 0.75), (0.15, 0.65, 0.95, 0.65), (0.95, 0.15, 0.15, 0.85)]
    )
    norm_seg = matplotlib.colors.BoundaryNorm([-0.5, 0.5, 1.5, 2.5, 3.5], cmap_seg.N)

    col_titles = ["FLAIR", "T1ce", "Ground Truth", "3D U-Net", "SegResNet"]
    for j, t in enumerate(col_titles):
        axes[0, j].set_title(t, fontsize=11, fontweight="bold")

    for i, pid in enumerate(patient_ids):
        with np.load(test_data_dir / f"{pid}.npz", allow_pickle=False) as d:
            img = d["image"]  # [4, D, H, W]
            gt = d["seg"]     # [D, H, W]
        with np.load(unet_pred_dir / f"{pid}_pred.npz", allow_pickle=False) as d:
            pred_u = d["pred"]
        with np.load(segresnet_pred_dir / f"{pid}_pred.npz", allow_pickle=False) as d:
            pred_s = d["pred"]

        # Select axial slice with largest tumour cross-section
        tumor_per_slice = np.sum(gt > 0, axis=(1, 2))
        z_idx = int(np.argmax(tumor_per_slice)) if np.any(tumor_per_slice > 0) else gt.shape[0] // 2

        flair_sl = np.rot90(img[0, z_idx])
        t1ce_sl = np.rot90(img[2, z_idx])
        gt_sl = np.rot90(gt[z_idx])
        pu_sl = np.rot90(pred_u[z_idx])
        ps_sl = np.rot90(pred_s[z_idx])

        axes[i, 0].imshow(flair_sl, cmap="gray")
        axes[i, 0].set_ylabel(f"{pid}\n(z={z_idx})", fontsize=9)
        axes[i, 1].imshow(t1ce_sl, cmap="gray")
        axes[i, 2].imshow(t1ce_sl, cmap="gray")
        axes[i, 2].imshow(gt_sl, cmap=cmap_seg, norm=norm_seg, interpolation="nearest")
        axes[i, 3].imshow(t1ce_sl, cmap="gray")
        axes[i, 3].imshow(pu_sl, cmap=cmap_seg, norm=norm_seg, interpolation="nearest")
        axes[i, 4].imshow(t1ce_sl, cmap="gray")
        axes[i, 4].imshow(ps_sl, cmap=cmap_seg, norm=norm_seg, interpolation="nearest")

        for j in range(5):
            axes[i, j].set_xticks([])
            axes[i, j].set_yticks([])

    fig.suptitle(
        "Qualitative Held-Out Test Comparison (Orange=NCR/NET, Blue=Edema, Red=ET)",
        y=1.01,
        fontsize=12,
    )
    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    return out_path
