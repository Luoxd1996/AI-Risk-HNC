"""AI-Risk: the network score combined with the AI-segmented primary tumor volume (locked model).

AI-Risk = b1 * z + b2 * log2(1 + GTVp)
  z     network output standardized with the RADCURE training mean and SD (patient level; scans averaged)
  GTVp  volume (mL) of label 1 of the nnU-Net segmentation, in the segmentation's native spacing (label 2 = GTVn);
        patients with several scans: mean over scans
Coefficients b1, b2 were fitted by Cox regression on the RADCURE training cohort; high risk = AI-Risk >= the median
AI-Risk of the RADCURE validation cohort. All values are in configs/ai_risk_model.json.

python -m airisk.ai_risk --scan-scores outputs/mdacc/hnscc_risk_scores.csv --manifest manifests/mdacc.csv \
    --out outputs/mdacc/hnscc_ai_risk.csv [--outcomes data/mdacc/mdacc_pfs.csv]
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import SimpleITK as sitk

REPO = Path(__file__).resolve().parents[1]
PARAMS = REPO / "configs" / "ai_risk_model.json"


def gtv_volumes(seg_path: str | Path) -> tuple[float, float]:
    """(GTVp mL, GTVn mL): voxel counts of labels 1 and 2 times the voxel volume."""
    im = sitk.ReadImage(str(seg_path))
    a = sitk.GetArrayViewFromImage(im)
    ml = float(np.prod(im.GetSpacing())) / 1000.0
    return float((a == 1).sum()) * ml, float((a == 2).sum()) * ml


def ai_risk(network_score: np.ndarray, gtvp_ml: np.ndarray, params: dict) -> np.ndarray:
    z = (np.asarray(network_score, float) - params["network_score_mean"]) / params["network_score_sd_ddof0"]
    return params["beta_network_z"] * z + params["beta_log2_1p_gtvp_ml"] * np.log2(1.0 + np.asarray(gtvp_ml, float))


def patient_table(scan_scores: pd.DataFrame, manifest: pd.DataFrame, params: dict) -> pd.DataFrame:
    """scan_scores: patient_id, scan_id, risk_score (network output). manifest: scan_id, seg_path."""
    s = scan_scores.merge(manifest[["scan_id", "seg_path"]], on="scan_id", how="left", validate="1:1")
    assert s.seg_path.notna().all(), "scans without a segmentation in the manifest"
    vols = [gtv_volumes(p) for p in s.seg_path]
    s["gtvp_ml"], s["gtvn_ml"] = [v[0] for v in vols], [v[1] for v in vols]
    p = s.groupby("patient_id", as_index=False).agg(network_score=("risk_score", "mean"), gtvp_ml=("gtvp_ml", "mean"),
                                                    gtvn_ml=("gtvn_ml", "mean"), n_scans=("scan_id", "size"))
    p["ai_risk"] = ai_risk(p.network_score, p.gtvp_ml, params)
    p["risk_group"] = np.where(p.ai_risk >= params["cutoff"], "high", "low")
    return p


def evaluate(p: pd.DataFrame, outcomes: pd.DataFrame) -> dict:
    from lifelines import CoxPHFitter
    from lifelines.statistics import logrank_test
    from lifelines.utils import concordance_index
    d = p.merge(outcomes, on="patient_id", how="inner", validate="1:1")
    high = (d.risk_group == "high").astype(int)
    cph = CoxPHFitter().fit(pd.DataFrame({"time": d.pfs_years, "event": d.event, "high": high}), "time", "event")
    s = cph.summary.loc["high"]
    lr = logrank_test(d.pfs_years[high == 1], d.pfs_years[high == 0], d.event[high == 1], d.event[high == 0])
    return {"n": len(d), "events": int(d.event.sum()), "n_high": int(high.sum()),
            "c_index": float(concordance_index(d.pfs_years, -d.ai_risk, d.event)),
            "hr_high_v_low": float(s["exp(coef)"]), "hr_lo": float(s["exp(coef) lower 95%"]),
            "hr_hi": float(s["exp(coef) upper 95%"]), "logrank_p": float(lr.p_value)}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--scan-scores", type=Path, required=True, help="scan-level network scores (airisk.evaluate)")
    ap.add_argument("--manifest", type=Path, required=True, help="manifest with scan_id and seg_path")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--outcomes", type=Path, help="optional patient_id, event, pfs_years: prints C-index and HR")
    ap.add_argument("--params", type=Path, default=PARAMS)
    a = ap.parse_args()
    params = json.loads(a.params.read_text())
    p = patient_table(pd.read_csv(a.scan_scores, dtype={"patient_id": str}), pd.read_csv(a.manifest), params)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    p.to_csv(a.out, index=False)
    print(f"{len(p)} patients, {int((p.risk_group == 'high').sum())} high risk -> {a.out}")
    if a.outcomes:
        print(json.dumps(evaluate(p, pd.read_csv(a.outcomes, dtype={"patient_id": str})), indent=2))


if __name__ == "__main__":
    main()
