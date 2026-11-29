"""Optional z flip of scans stored upside down (head toward the start of the z axis instead of the end, as in RADCURE).

List them in $AIRISK_DATA/z_flip_list.csv (columns cohort, patient_id, apply_z_flip_at_load = 1); the CT and its
mask are flipped when loaded. No scan of RADCURE or MDACC needs it.
"""
from __future__ import annotations

from functools import lru_cache

import pandas as pd

from airisk.config import Z_FLIP_TABLE


@lru_cache(maxsize=1)
def _flip_lookup() -> dict[tuple[str, str], bool]:
    if not Z_FLIP_TABLE.exists():
        return {}
    df = pd.read_csv(Z_FLIP_TABLE)
    return {(str(r.cohort), str(r.patient_id)): bool(int(r.apply_z_flip_at_load)) for r in df.itertuples()}


def resolve_flip_z(cohort: str | None, patient_id: str | None) -> bool:
    """Whether to flip the volume along z after loading."""
    if cohort is None or patient_id is None:
        return False
    return _flip_lookup().get((str(cohort), str(patient_id)), False)
