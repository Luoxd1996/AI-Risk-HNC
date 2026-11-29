"""Balanced sampling of the training set (HPV-positive OPC weighted up) and a DDP-safe weighted sampler."""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Sampler

from airisk.config import CROP_DATA

# pt_id, primary_site, hpv_p16, pack_years (scripts/build_radcure_tables.py)
HARMONIZED_CLINICAL = CROP_DATA / "radcure_sampling_clinical.csv"

OPC_HPV_LOW_PY_WEIGHT = 2.0
OPC_HPV_WEIGHT = 1.5
DEFAULT_WEIGHT = 1.0


def _is_oropharynx(site: object) -> bool:
    if site is None or (isinstance(site, float) and pd.isna(site)):
        return False
    s = str(site).strip().lower()
    return any(
        k in s
        for k in (
            "oropharynx",
            "tonsil",
            "base of tongue",
            "soft palate",
            "vallecula",
            "pharyngeal",
        )
    )


def _hpv_positive(val: object) -> bool:
    if val is None or (isinstance(val, float) and pd.isna(val)):
        return False
    return str(val).strip().lower() == "positive"


def phenotype_group(opc: bool, hpv_pos: bool, pack_years: float | None) -> str:
    if opc and hpv_pos and pack_years is not None and pack_years <= 10:
        return "opc_hpv_low_py"
    if opc and hpv_pos:
        return "opc_hpv"
    return "other"


def balanced_sampling_weights(manifest_df: pd.DataFrame) -> tuple[np.ndarray, pd.Series]:
    """Per-row weights aligned to manifest_df. Missing clinical -> weight 1."""
    clin = pd.read_csv(HARMONIZED_CLINICAL)
    clin["patient_id"] = clin["pt_id"].astype(str)
    clin = clin.drop_duplicates("patient_id")
    look = clin.set_index("patient_id")

    weights = np.full(len(manifest_df), DEFAULT_WEIGHT, dtype=np.float64)
    groups: list[str] = []
    for pos, (_, row) in enumerate(manifest_df.iterrows()):
        pid = str(row["patient_id"])
        if pid not in look.index:
            groups.append("other")
            continue
        c = look.loc[pid]
        if isinstance(c, pd.DataFrame):
            c = c.iloc[0]
        opc = _is_oropharynx(c.get("primary_site"))
        hpv = _hpv_positive(c.get("hpv_p16"))
        py_raw = pd.to_numeric(c.get("pack_years"), errors="coerce")
        py = None if pd.isna(py_raw) else float(py_raw)
        g = phenotype_group(opc, hpv, py)
        groups.append(g)
        if g == "opc_hpv_low_py":
            weights[pos] = OPC_HPV_LOW_PY_WEIGHT
        elif g == "opc_hpv":
            weights[pos] = OPC_HPV_WEIGHT
    return weights, pd.Series(groups, index=manifest_df.index)


class DistributedWeightedRandomSampler(Sampler[int]):
    """Same multinomial draw on every rank (seed+epoch), then stride-shard."""

    def __init__(
        self,
        weights: np.ndarray | torch.Tensor,
        num_replicas: int,
        rank: int,
        *,
        replacement: bool = True,
        seed: int = 0,
    ) -> None:
        if num_replicas <= 0:
            raise ValueError("num_replicas must be > 0")
        if rank < 0 or rank >= num_replicas:
            raise ValueError(f"invalid rank {rank} for {num_replicas} replicas")
        self.weights = torch.as_tensor(weights, dtype=torch.double)
        if self.weights.ndim != 1 or len(self.weights) == 0:
            raise ValueError("weights must be a non-empty 1D vector")
        self.num_replicas = num_replicas
        self.rank = rank
        self.replacement = replacement
        self.seed = int(seed)
        self.epoch = 0
        self.num_samples = math.ceil(len(self.weights) / num_replicas)
        self.total_size = self.num_samples * num_replicas

    def __iter__(self):
        g = torch.Generator()
        g.manual_seed(self.seed + self.epoch)
        indices = torch.multinomial(
            self.weights, self.total_size, replacement=self.replacement, generator=g
        )
        indices = indices[self.rank : self.total_size : self.num_replicas]
        if len(indices) != self.num_samples:
            raise RuntimeError("sharded sampler length mismatch")
        return iter(indices.tolist())

    def __len__(self) -> int:
        return self.num_samples

    def set_epoch(self, epoch: int) -> None:
        self.epoch = int(epoch)


def build_weighted_sampler(
    train_df: pd.DataFrame,
    *,
    strategy: str,
    num_replicas: int,
    rank: int,
    seed: int,
) -> Sampler[int]:
    if strategy != "balanced":
        raise ValueError(f"Unknown sample strategy: {strategy!r}")
    weights, _groups = balanced_sampling_weights(train_df)
    return DistributedWeightedRandomSampler(
        weights, num_replicas=num_replicas, rank=rank, replacement=True, seed=seed
    )


def summarize_sample_weights(train_df: pd.DataFrame, strategy: str) -> dict[str, Any]:
    if strategy in (None, "none"):
        return {"strategy": "none"}
    weights, groups = balanced_sampling_weights(train_df)
    counts = groups.value_counts().to_dict()
    wmean = float(weights.mean())
    expected = {
        g: float((groups == g).sum() * (OPC_HPV_LOW_PY_WEIGHT if g == "opc_hpv_low_py" else OPC_HPV_WEIGHT if g == "opc_hpv" else DEFAULT_WEIGHT) / weights.sum())
        for g in ("opc_hpv_low_py", "opc_hpv", "other")
    }
    return {
        "strategy": strategy,
        "n": int(len(weights)),
        "counts": {str(k): int(v) for k, v in counts.items()},
        "mean_weight": wmean,
        "expected_draw_frac": expected,
        "weights": {"opc_hpv_low_py": OPC_HPV_LOW_PY_WEIGHT, "opc_hpv": OPC_HPV_WEIGHT, "other": DEFAULT_WEIGHT},
    }
