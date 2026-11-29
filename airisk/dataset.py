"""Training / validation dataset: one CT + mask patch per scan, with PFS event and time."""
from __future__ import annotations

from pathlib import Path

import pandas as pd
import torch
from torch.utils.data import Dataset

from airisk.augment import resolve_augment_config
from airisk.config import CROP_JITTER, PATCH_SIZE
from airisk.preprocess import load_ct_patch, to_tensor


class PfsCoxDataset(Dataset):
    def __init__(
        self,
        manifest_csv: str | Path,
        split: str | None = None,
        training: bool = True,
        crop_jitter: int = CROP_JITTER,
        augment: str | None = "none",
    ):
        df = pd.read_csv(manifest_csv)
        if split is not None:
            df = df[df["split"] == split]
        if df.empty:
            raise ValueError(f"No rows found for split={split} in {manifest_csv}")
        self.df = df.reset_index(drop=True)
        self.training = training
        self.crop_jitter = crop_jitter
        self.augment_cfg = resolve_augment_config(augment or "none")
        self.patch_size = PATCH_SIZE

    def __len__(self) -> int:
        return len(self.df)

    def __getitem__(self, idx: int) -> dict:
        row = self.df.iloc[idx]
        image = load_ct_patch(
            row["image_path"],
            row["seg_path"],
            self.patch_size,
            training=self.training,
            crop_jitter=self.crop_jitter,
            augment=self.augment_cfg if self.training else None,
            cohort=str(row["cohort"]),
            patient_id=str(row["patient_id"]),
        )
        return {
            "image": to_tensor(image),
            "event": torch.tensor(row["event"], dtype=torch.float32),
            "time": torch.tensor(row["time"], dtype=torch.float32),
            "patient_id": row["patient_id"],
            "scan_id": row["scan_id"],
            "cohort": row["cohort"],
        }


def collate_batch(batch: list[dict]) -> dict:
    return {
        "image": torch.stack([b["image"] for b in batch]),
        "event": torch.stack([b["event"] for b in batch]),
        "time": torch.stack([b["time"] for b in batch]),
        "patient_id": [b["patient_id"] for b in batch],
        "scan_id": [b["scan_id"] for b in batch],
        "cohort": [b["cohort"] for b in batch],
    }
