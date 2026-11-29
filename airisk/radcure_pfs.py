"""RADCURE composite PFS from the TCIA clinical file (RADCURE_Clinical_v04_20241219.xlsx), all primary sites.

- Time origin: RT Start.
- Event: first of local, regional or distant failure (Yes or Persistent) or death from any cause; second primaries
  are not events. Patients with a 'Possible' failure are excluded.
- Censoring at Last FU; an event dated after Last FU is censored at Last FU. Rows with PFS <= 0 years are excluded.
Output (scripts/build_radcure_tables.py): radcure_all_pfs_corrected.csv (n = 3,250 with CT; 1,203 events) and
radcure_all_pfs_excluded.csv.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

_POSITIVE_FAILURE = frozenset({"yes", "persistent"})
_OUTCOME_COLS = ("Local", "Regional", "Distant")
_DATE_COLS = {
    "Local": "Date Local",
    "Regional": "Date Regional",
    "Distant": "Date Distant",
}


def _is_positive_failure(value: object) -> bool:
    if pd.isna(value):
        return False
    return str(value).strip().lower() in _POSITIVE_FAILURE


def _is_possible(value: object) -> bool:
    return pd.notna(value) and str(value).strip().lower() == "possible"


def _has_any_possible(row: pd.Series) -> bool:
    return any(_is_possible(row[c]) for c in _OUTCOME_COLS)


def _is_dead(status: object) -> bool:
    return str(status).strip().lower() == "dead"


def _composite_pfs_row(row: pd.Series) -> tuple[int, pd.Timestamp | pd.NaT, str, str | None]:
    """Return (pfs, event_date, event_type, qc_flag)."""
    component_dates: dict[str, pd.Timestamp] = {}

    if _is_positive_failure(row["Local"]) and pd.notna(row["Date Local"]):
        component_dates["local"] = pd.Timestamp(row["Date Local"])
    if _is_positive_failure(row["Regional"]) and pd.notna(row["Date Regional"]):
        component_dates["regional"] = pd.Timestamp(row["Date Regional"])
    if _is_positive_failure(row["Distant"]) and pd.notna(row["Date Distant"]):
        component_dates["distant"] = pd.Timestamp(row["Date Distant"])
    if _is_dead(row["Status"]) and pd.notna(row["Date of Death"]):
        component_dates["death"] = pd.Timestamp(row["Date of Death"])

    has_positive_flag = (
        _is_positive_failure(row["Local"])
        or _is_positive_failure(row["Regional"])
        or _is_positive_failure(row["Distant"])
        or _is_dead(row["Status"])
    )

    if component_dates:
        event_type, event_date = min(component_dates.items(), key=lambda item: item[1])
        return 1, event_date, event_type, None

    if has_positive_flag:
        return 0, pd.NaT, "censored", "positive_flag_missing_date"

    return 0, pd.NaT, "censored", None


def _audit_event_dates(row: pd.Series) -> list[str]:
    """Date consistency checks for flowchart / excluded table."""
    flags: list[str] = []
    rt = row["RT Start"]
    last_fu = row["Last FU"]

    if pd.isna(rt):
        flags.append("missing_rt_start")

    for outcome in _OUTCOME_COLS:
        val = row[outcome]
        date_col = _DATE_COLS[outcome]
        if _is_possible(val):
            flags.append(f"possible_{outcome.lower()}")
        if str(val).strip().lower() == "persistent":
            if pd.isna(row[date_col]):
                flags.append(f"persistent_missing_{date_col.replace(' ', '_').lower()}")
        if _is_positive_failure(val) and pd.isna(row[date_col]):
            flags.append(f"positive_missing_{date_col.replace(' ', '_').lower()}")

    if _is_dead(row["Status"]) and pd.isna(row["Date of Death"]):
        flags.append("dead_missing_date_of_death")

    if row["pfs"] == 1 and pd.notna(row["event_date"]) and pd.notna(rt):
        if row["event_date"] < rt:
            flags.append("event_date_before_rt_start")
        if pd.notna(last_fu) and row["event_date"] > last_fu:
            flags.append("event_date_after_last_fu")

    if pd.notna(row.get("pfs_years")) and row["pfs_years"] <= 0:
        flags.append("pfs_years_leq_zero")

    return flags


def apply_radcure_pfs_correction(df: pd.DataFrame) -> pd.DataFrame:
    """Follow-up times from Last FU.

    - Censored: follow-up from RT Start to Last FU (not the Length FU column).
    - Event dated after Last FU: treat as censored at Last FU and flag in audit_flags.
    """
    out = df.copy()
    rt = pd.to_datetime(out["time_origin"], errors="coerce")
    last_fu = pd.to_datetime(out["last_fu"], errors="coerce")
    event_date = pd.to_datetime(out["event_date"], errors="coerce")

    fu_from_last = (last_fu - rt).dt.days / 365.25
    fu_from_event = (event_date - rt).dt.days / 365.25

    censored = out["pfs"] == 0
    out.loc[censored, "pfs_years"] = fu_from_last.loc[censored]

    after_last_fu = (
        (out["pfs"] == 1)
        & event_date.notna()
        & last_fu.notna()
        & (event_date > last_fu)
    )
    if after_last_fu.any():
        for idx in out.index[after_last_fu]:
            event_type = str(out.at[idx, "pfs_event_type"])
            flag = f"{event_type}_after_last_fu_excluded"
            existing = str(out.at[idx, "audit_flags"] or "").strip()
            out.at[idx, "audit_flags"] = f"{existing};{flag}" if existing else flag
            out.at[idx, "pfs"] = 0
            out.at[idx, "pfs_years"] = float(fu_from_last.at[idx])
            out.at[idx, "pfs_event_type"] = "censored"
            out.at[idx, "event_date"] = pd.NaT

    event_ok = (out["pfs"] == 1) & ~after_last_fu
    out.loc[event_ok, "pfs_years"] = fu_from_event.loc[event_ok]

    out = out.dropna(subset=["pfs", "pfs_years"])
    out = out[out["pfs_years"] > 0]
    return out.sort_values("pt_id").reset_index(drop=True)


def build_radcure_pfs(xlsx: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    """(PFS table before the follow-up correction, excluded patients). All primary sites."""
    clin = pd.read_excel(xlsx, sheet_name="RADCURE_TCIA_Clinical_r2_offset")

    possible_mask = clin.apply(_has_any_possible, axis=1)
    possible_ids = clin.loc[possible_mask, "patient_id"].astype(str).tolist()
    clin = clin.loc[~possible_mask].copy()

    date_cols = (
        "RT Start",
        "Last FU",
        "Date Local",
        "Date Regional",
        "Date Distant",
        "Date of Death",
    )
    for col in date_cols:
        clin[col] = pd.to_datetime(clin[col], errors="coerce")

    composite = clin.apply(_composite_pfs_row, axis=1, result_type="expand")
    clin["pfs"] = composite[0].astype(int)
    clin["event_date"] = composite[1]
    clin["pfs_event_type"] = composite[2]
    clin["pfs_qc_flag"] = composite[3]

    clin["pfs_years"] = np.where(
        clin["pfs"] == 1,
        (clin["event_date"] - clin["RT Start"]).dt.days / 365.25,
        clin["Length FU"].astype(float),
    )

    clin["audit_flags"] = clin.apply(_audit_event_dates, axis=1)
    clin["audit_flags_str"] = clin["audit_flags"].apply(
        lambda xs: ";".join(xs) if xs else ""
    )

    excluded_rows: list[dict] = [
        {
            "pt_id": pid,
            "exclusion_reason": "any_possible_flag",
            "audit_flags": "possible_local_or_regional_or_distant",
        }
        for pid in possible_ids
    ]

    missing_rt = clin["RT Start"].isna()
    missing_event_date = clin["pfs_qc_flag"] == "positive_flag_missing_date"
    time_leq_zero = clin["pfs_years"] <= 0

    def _append_exclusion(mask: pd.Series, reason: str, extra_cols: tuple[str, ...] = ()) -> None:
        if not mask.any():
            return
        cols = ["patient_id", "audit_flags_str", *extra_cols]
        for _, row in clin.loc[mask, cols].iterrows():
            rec = {
                "pt_id": str(row["patient_id"]),
                "exclusion_reason": reason,
                "audit_flags": row["audit_flags_str"],
            }
            for c in extra_cols:
                rec[c] = row[c]
            excluded_rows.append(rec)

    _append_exclusion(missing_rt, "missing_rt_start")
    _append_exclusion(
        missing_event_date & ~missing_rt,
        "positive_flag_missing_date",
    )
    if (time_leq_zero & ~missing_rt & ~missing_event_date).any():
        sub = clin.loc[time_leq_zero & ~missing_rt & ~missing_event_date]
        for _, row in sub.iterrows():
            excluded_rows.append(
                {
                    "pt_id": str(row["patient_id"]),
                    "exclusion_reason": "pfs_years_leq_zero",
                    "audit_flags": row["audit_flags_str"],
                    "pfs": int(row["pfs"]),
                    "pfs_years": float(row["pfs_years"]),
                    "pfs_event_type": row["pfs_event_type"],
                    "rt_start": row["RT Start"],
                    "event_date": row["event_date"],
                }
            )

    keep_mask = ~(missing_rt | missing_event_date | time_leq_zero)
    kept = clin.loc[keep_mask].copy()

    kept["radcure_challenge"] = kept["RADCURE-challenge"].astype(str).str.strip().str.lower()
    kept.loc[kept["radcure_challenge"] == "0", "radcure_challenge"] = "excluded"

    out = pd.DataFrame(
        {
            "pt_id": kept["patient_id"].astype(str),
            "pfs": kept["pfs"],
            "pfs_years": kept["pfs_years"],
            "pfs_event_type": kept["pfs_event_type"],
            "time_origin": kept["RT Start"],
            "event_date": kept["event_date"],
            "last_fu": kept["Last FU"],
            "length_fu_years": kept["Length FU"],
            "audit_flags": kept["audit_flags_str"],
            "age": kept["Age"],
            "sex": kept["Sex"],
            "ecog_ps": kept["ECOG PS"],
            "hpv": kept["HPV"],
            "primary_site": kept["Ds Site"],
            "subsite": kept["Subsite"],
            "t_stage": kept["T"],
            "n_stage": kept["N"],
            "m_stage": kept["M "],
            "stage": kept["Stage"],
            "tx_modality": kept["Tx Modality"],
            "chemo": kept["Chemo"],
            "contrast_enhanced": kept["ContrastEnhanced"],
            "radcure_challenge": kept["radcure_challenge"],
            "status": kept["Status"],
            "local": kept["Local"],
            "regional": kept["Regional"],
            "distant": kept["Distant"],
        }
    )

    out = out.dropna(subset=["pfs", "pfs_years"])
    out = out[out["pfs_years"] > 0].sort_values("pt_id").reset_index(drop=True)
    excluded_df = pd.DataFrame(excluded_rows)

    return out, excluded_df
