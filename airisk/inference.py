"""Network score of a CT scan: xy centre + z sliding windows (external cohorts), or one central patch (RADCURE)."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import torch

from airisk.config import PATCH_SIZE, SLIDE_Z_STRIDE
from airisk.cox import survival_c_index
from airisk.model import NnUNetCoxSurvival
from airisk.preprocess import (
    central_patch,
    get_xy_center_start,
    get_z_sliding_starts,
    load_full_volume_channels,
    pad_volume_to_min_shape,
)


@torch.no_grad()
def predict_volume_center_crop(
    model: NnUNetCoxSurvival,
    volume: np.ndarray,
    device: torch.device,
    patch_size: tuple[int, int, int] = PATCH_SIZE,
) -> float:
    """One central patch of volume [C, Z, Y, X] (as in the validation during training)."""
    patch = central_patch(volume, patch_size, training=False)
    batch_t = torch.from_numpy(np.ascontiguousarray(patch[None, ...])).float().to(device)
    return float(model(batch_t).detach().cpu().item())


@torch.no_grad()
def predict_volume_sliding_window_z(
    model: NnUNetCoxSurvival,
    volume: np.ndarray,
    device: torch.device,
    patch_size: tuple[int, int, int] = PATCH_SIZE,
    z_stride: int = SLIDE_Z_STRIDE,
    batch_size: int = 1,
) -> float:
    """volume [C, Z, Y, X]: xy central crop, windows along z every z_stride slices; mean score over windows."""
    volume = np.stack([pad_volume_to_min_shape(volume[i], patch_size) for i in range(volume.shape[0])], axis=0)
    _, z_dim, y_dim, x_dim = volume.shape
    y0, x0 = get_xy_center_start((z_dim, y_dim, x_dim), patch_size)
    patches = [volume[:, z0 : z0 + patch_size[0], y0 : y0 + patch_size[1], x0 : x0 + patch_size[2]]
               for z0 in get_z_sliding_starts((z_dim, y_dim, x_dim), patch_size, z_stride)]
    risks: list[float] = []
    for i in range(0, len(patches), batch_size):
        batch_t = torch.from_numpy(np.ascontiguousarray(np.stack(patches[i : i + batch_size]))).float().to(device)
        risks.extend(model(batch_t).detach().cpu().numpy().tolist())
    return float(np.mean(risks))


def evaluate_manifest(
    model: NnUNetCoxSurvival,
    manifest_csv: str | Path,
    device: torch.device,
    split: str | None = None,
    cohort: str | None = None,
    patch_size: tuple[int, int, int] = PATCH_SIZE,
    z_stride: int = SLIDE_Z_STRIDE,
    inference_batch_size: int = 1,
    center_crop: bool = False,
) -> dict:
    """Score every CT of the manifest (rows filtered by split / cohort)."""
    df = pd.read_csv(manifest_csv)
    if split is not None:
        df = df[df["split"] == split]
    if cohort is not None:
        df = df[df["cohort"] == cohort]
    if df.empty:
        raise ValueError(f"No rows for split={split}, cohort={cohort}")
    model.eval()
    predictions: list[dict] = []
    label = cohort or split or "all"
    n_total = len(df)
    for scan_idx, (_, row) in enumerate(df.iterrows(), start=1):
        volume = load_full_volume_channels(row["image_path"], row["seg_path"], cohort=str(row["cohort"]),
                                           patient_id=str(row["patient_id"]))
        if center_crop:
            risk = predict_volume_center_crop(model, volume, device, patch_size=patch_size)
        else:
            risk = predict_volume_sliding_window_z(model, volume, device, patch_size=patch_size, z_stride=z_stride,
                                                   batch_size=inference_batch_size)
        predictions.append({
            "cohort": row["cohort"],
            "patient_id": str(row["patient_id"]),
            "scan_id": str(row["scan_id"]),
            "risk_score": risk,
            "event": float(row["event"]),
            "time": float(row["time"]),
        })
        if scan_idx == 1 or scan_idx % 10 == 0 or scan_idx == n_total:
            print(f"  [{label}] scan {scan_idx}/{n_total}", flush=True)
    return metrics_from_predictions(predictions)


def metrics_from_predictions(predictions: list[dict]) -> dict:
    """C-index of the patient-level (mean over scans) network score; event counts per patient."""
    if not predictions:
        return {"c_index": float("nan"), "n_scans": 0, "n_patients": 0, "n_events": 0, "predictions": []}
    scan_risks = np.array([p["risk_score"] for p in predictions], dtype=np.float64)
    events = np.array([p["event"] for p in predictions], dtype=np.float64)
    times = np.array([p["time"] for p in predictions], dtype=np.float64)
    patient_ids = [p["patient_id"] for p in predictions]
    return {
        "c_index": survival_c_index(scan_risks, events, times, patient_ids=patient_ids),
        "n_scans": len(predictions),
        "n_patients": len(set(patient_ids)),
        "n_events": int(sum(dict(zip(patient_ids, events)).values())),
        "predictions": predictions,
    }
