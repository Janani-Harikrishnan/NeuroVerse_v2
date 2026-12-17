"""PyTorch Datasets for preprocessed BraTS 2021 NPZ volumes."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset


def _pad_if_needed(
    img: np.ndarray, seg: np.ndarray, target_size: tuple[int, int, int]
) -> tuple[np.ndarray, np.ndarray]:
    """Zero-pad [4, D, H, W] and [D, H, W] if any axis is smaller than target_size."""
    _, d, h, w = img.shape
    td, th, tw = target_size
    pd_ = max(0, td - d)
    ph_ = max(0, th - h)
    pw_ = max(0, tw - w)
    if pd_ == 0 and ph_ == 0 and pw_ == 0:
        return img, seg
    pad_img = ((0, 0), (0, pd_), (0, ph_), (0, pw_))
    pad_seg = ((0, pd_), (0, ph_), (0, pw_))
    return np.pad(img, pad_img, mode="constant", constant_values=0.0), np.pad(
        seg, pad_seg, mode="constant", constant_values=0
    )


def _extract_random_patch(
    img: np.ndarray,
    seg: np.ndarray,
    patch_size: tuple[int, int, int],
    rng: np.random.Generator,
    tumor_bias_prob: float = 0.70,
) -> tuple[np.ndarray, np.ndarray]:
    """Extract a 3D patch [4, pd, ph, pw] & [pd, ph, pw] biased toward tumour voxels."""
    img, seg = _pad_if_needed(img, seg, patch_size)
    _, d, h, w = img.shape
    pd_, ph_, pw_ = patch_size

    use_tumor = float(rng.random()) < tumor_bias_prob
    if use_tumor:
        fg_coords = np.argwhere(seg > 0)
        if len(fg_coords) > 0:
            cz, cy, cx = fg_coords[int(rng.integers(0, len(fg_coords)))]
            z0 = int(np.clip(cz - pd_ // 2, 0, d - pd_))
            y0 = int(np.clip(cy - ph_ // 2, 0, h - ph_))
            x0 = int(np.clip(cx - pw_ // 2, 0, w - pw_))
            return (
                img[:, z0 : z0 + pd_, y0 : y0 + ph_, x0 : x0 + pw_],
                seg[z0 : z0 + pd_, y0 : y0 + ph_, x0 : x0 + pw_],
            )

    z0 = int(rng.integers(0, d - pd_ + 1))
    y0 = int(rng.integers(0, h - ph_ + 1))
    x0 = int(rng.integers(0, w - pw_ + 1))
    return (
        img[:, z0 : z0 + pd_, y0 : y0 + ph_, x0 : x0 + pw_],
        seg[z0 : z0 + pd_, y0 : y0 + ph_, x0 : x0 + pw_],
    )


def _augment_patch(
    img: np.ndarray, seg: np.ndarray, rng: np.random.Generator
) -> tuple[np.ndarray, np.ndarray]:
    """Apply deterministic-seeded 3D flips and slight foreground intensity jitter."""
    img = img.copy()
    seg = seg.copy()
    for axis_spatial in (0, 1, 2):
        if float(rng.random()) < 0.5:
            img = np.flip(img, axis=axis_spatial + 1)
            seg = np.flip(seg, axis=axis_spatial)

    # Slight intensity scale/shift on nonzero foreground voxels only.
    if float(rng.random()) < 0.5:
        for c in range(img.shape[0]):
            fg = img[c] != 0.0
            if np.any(fg):
                scale = float(rng.uniform(0.92, 1.08))
                shift = float(rng.uniform(-0.08, 0.08))
                img[c, fg] = img[c, fg] * scale + shift

    return np.ascontiguousarray(img), np.ascontiguousarray(seg)


class BraTSNPZDataset(Dataset):
    """Dataset reading preprocessed per-patient .npz volumes from split directories."""

    def __init__(
        self,
        manifest_csv: Path,
        data_dir: Path,
        mode: str = "train",
        patch_size: tuple[int, int, int] = (96, 96, 96),
        patches_per_load: int = 2,
        tumor_bias_prob: float = 0.70,
        augment: bool = True,
        seed: int = 42,
    ) -> None:
        if mode not in ("train", "eval"):
            raise ValueError(f"Invalid mode '{mode}', expected 'train' or 'eval'")
        self.df = pd.read_csv(manifest_csv).sort_values("patient_id").reset_index(drop=True)
        self.patient_ids = self.df["patient_id"].astype(str).tolist()
        self.data_dir = Path(data_dir)
        self.mode = mode
        self.patch_size = tuple(int(x) for x in patch_size)
        self.patches_per_load = int(patches_per_load) if mode == "train" else 1
        self.tumor_bias_prob = float(tumor_bias_prob)
        self.augment = bool(augment) and (mode == "train")
        self.base_seed = int(seed)
        self.epoch = 0

    def set_epoch(self, epoch: int) -> None:
        """Update epoch index for reproducible per-epoch patch sampling."""
        self.epoch = int(epoch)

    def __len__(self) -> int:
        return len(self.patient_ids)

    def __getitem__(self, index: int) -> dict[str, Any]:
        pid = self.patient_ids[index]
        npz_path = self.data_dir / f"{pid}.npz"

        with np.load(npz_path, allow_pickle=False) as d:
            img = d["image"].astype(np.float32, copy=False)
            seg = d["seg"].astype(np.int64, copy=False)

        if self.mode == "eval":
            return {
                "image": torch.from_numpy(np.ascontiguousarray(img)),
                "seg": torch.from_numpy(np.ascontiguousarray(seg)),
                "patient_id": pid,
            }

        rng = np.random.Generator(
            np.random.PCG64([self.base_seed, self.epoch, index])
        )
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
        }


def collate_patch_batch(batch: list[dict[str, Any]]) -> dict[str, Any]:
    """Flatten [B, P, 4, D, H, W] patient-patch samples into [B*P, 4, D, H, W]."""
    imgs = torch.cat([b["image"] for b in batch], dim=0)
    segs = torch.cat([b["seg"] for b in batch], dim=0)
    pids = [b["patient_id"] for b in batch]
    return {"image": imgs, "seg": segs, "patient_id": pids}
