"""Manifest-driven PyTorch Dataset for Phase 8 multi-domain NPZ loading.

Supports BraTS 2021 and external BraTS-Africa NPZ files across multiple dataset roots
with explicit patient IDs, domain/centre metadata, split filtering, and strict mask_valid
enforcement, without modifying Phase 1-7 centralized/training/dataset.py.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset

from centralized.training.dataset import (
    _augment_patch,
    _extract_random_patch,
    collate_patch_batch,
)

REQUIRED_MANIFEST_COLUMNS: tuple[str, ...] = (
    "patient_id",
    "npz_path",
    "dataset",
    "domain",
    "centre",
    "split",
    "label_schema",
    "mask_valid",
    "source_checksum",
)


def validate_manifest_dataframe(
    df: pd.DataFrame,
    require_valid_masks: bool = True,
) -> pd.DataFrame:
    """Validate mandatory Phase 8 manifest schema and check mask_valid invariant."""
    missing = [col for col in REQUIRED_MANIFEST_COLUMNS if col not in df.columns]
    if missing:
        raise ValueError(f"Manifest missing required columns: {missing}")

    out = df.copy()
    out["patient_id"] = out["patient_id"].astype(str)
    out["npz_path"] = out["npz_path"].astype(str)
    out["mask_valid"] = out["mask_valid"].astype(bool)

    if out["patient_id"].nunique() != len(out):
        dups = out[out["patient_id"].duplicated()]["patient_id"].tolist()
        raise ValueError(f"Duplicate patient_id entries found in manifest: {dups}")

    if require_valid_masks and not bool(out["mask_valid"].all()):
        bad = out[~out["mask_valid"]]["patient_id"].tolist()
        raise ValueError(
            f"Invalid/quarantined segmentation masks cannot enter supervised manifest loading: {bad}"
        )

    return out.sort_values("patient_id").reset_index(drop=True)


def build_brats2021_manifest_from_split(
    split_csv: Path,
    npz_dir: Path,
    split_name: str,
    centre_name: str = "brats2021_multi",
) -> pd.DataFrame:
    """Adapt an existing Phase 1B/1C BraTS 2021 CSV manifest into the Phase 8 schema cleanly."""
    raw = pd.read_csv(split_csv)
    rows: list[dict[str, Any]] = []
    root = Path(npz_dir)
    for _, r in raw.iterrows():
        pid = str(r["patient_id"])
        npz_p = (root / f"{pid}.npz").resolve()
        rows.append(
            {
                "patient_id": pid,
                "npz_path": str(npz_p),
                "dataset": "brats2021",
                "domain": "brats2021_mixed",
                "centre": str(r.get("centre", centre_name)),
                "split": split_name,
                "label_schema": "brats2021_legacy",
                "mask_valid": True,
                "source_checksum": str(r.get("source_checksum", f"tar_member:{r.get('seg_member', pid)}")),
            }
        )
    return validate_manifest_dataframe(pd.DataFrame(rows), require_valid_masks=True)


class Phase8ManifestDataset(Dataset):
    """Multi-root manifest-driven 3D MRI NPZ dataset preserving deterministic patch sampling."""

    def __init__(
        self,
        manifest: Path | pd.DataFrame,
        mode: str = "train",
        split_filter: str | list[str] | None = None,
        domain_filter: str | list[str] | None = None,
        require_valid_masks: bool = True,
        verify_paths_exist: bool = True,
        patch_size: tuple[int, int, int] = (96, 96, 96),
        patches_per_load: int = 2,
        tumor_bias_prob: float = 0.70,
        augment: bool = True,
        seed: int = 42,
    ) -> None:
        if mode not in ("train", "eval"):
            raise ValueError(f"Invalid mode '{mode}', expected 'train' or 'eval'")

        raw_df = pd.read_csv(manifest) if isinstance(manifest, (str, Path)) else manifest.copy()
        df = validate_manifest_dataframe(raw_df, require_valid_masks=require_valid_masks)

        if split_filter is not None:
            allowed_splits = {split_filter} if isinstance(split_filter, str) else set(split_filter)
            df = df[df["split"].isin(allowed_splits)].reset_index(drop=True)
        if domain_filter is not None:
            allowed_domains = {domain_filter} if isinstance(domain_filter, str) else set(domain_filter)
            df = df[df["domain"].isin(allowed_domains)].reset_index(drop=True)

        if len(df) == 0:
            raise ValueError("Phase8ManifestDataset resolved to 0 patients after filtering.")

        if verify_paths_exist:
            missing_files = [p for p in df["npz_path"].tolist() if not Path(p).is_file()]
            if missing_files:
                raise FileNotFoundError(
                    f"Missing NPZ files referenced in manifest (first 3): {missing_files[:3]}"
                )

        self.df = df.sort_values("patient_id").reset_index(drop=True)
        self.patient_ids = self.df["patient_id"].tolist()
        self.npz_paths = [Path(p) for p in self.df["npz_path"].tolist()]
        self.mode = mode
        self.patch_size = tuple(int(x) for x in patch_size)
        self.patches_per_load = int(patches_per_load) if mode == "train" else 1
        self.tumor_bias_prob = float(tumor_bias_prob)
        self.augment = bool(augment) and (mode == "train")
        self.base_seed = int(seed)
        self.epoch = 0

    def set_epoch(self, epoch: int) -> None:
        self.epoch = int(epoch)

    def __len__(self) -> int:
        return len(self.patient_ids)

    def __getitem__(self, index: int) -> dict[str, Any]:
        row = self.df.iloc[index]
        pid = str(row["patient_id"])
        npz_path = Path(row["npz_path"])

        with np.load(npz_path, allow_pickle=False) as d:
            img = d["image"].astype(np.float32, copy=False)
            seg = d["seg"].astype(np.int64, copy=False)

        if self.mode == "eval":
            return {
                "image": torch.from_numpy(np.ascontiguousarray(img)),
                "seg": torch.from_numpy(np.ascontiguousarray(seg)),
                "patient_id": pid,
                "dataset": str(row["dataset"]),
                "domain": str(row["domain"]),
                "centre": str(row["centre"]),
            }

        rng = np.random.Generator(np.random.PCG64([self.base_seed, self.epoch, index]))
        p_imgs: list[torch.Tensor] = []
        p_segs: list[torch.Tensor] = []
        for _ in range(self.patches_per_load):
            p_img, p_seg = _extract_random_patch(
                img,
                seg,
                patch_size=self.patch_size,
                rng=rng,
                tumor_bias_prob=self.tumor_bias_prob,
            )
            if self.augment:
                p_img, p_seg = _augment_patch(p_img, p_seg, rng)
            p_imgs.append(torch.from_numpy(np.ascontiguousarray(p_img)))
            p_segs.append(torch.from_numpy(np.ascontiguousarray(p_seg)))

        return {
            "image": torch.stack(p_imgs, dim=0),
            "seg": torch.stack(p_segs, dim=0),
            "patient_id": pid,
            "dataset": str(row["dataset"]),
            "domain": str(row["domain"]),
            "centre": str(row["centre"]),
        }


__all__ = [
    "Phase8ManifestDataset",
    "REQUIRED_MANIFEST_COLUMNS",
    "build_brats2021_manifest_from_split",
    "collate_patch_batch",
    "validate_manifest_dataframe",
]
