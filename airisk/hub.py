"""AI-Risk from the Hugging Face Hub: tumor segmentation only, or segmentation + AI-Risk, from a planning CT.

    from airisk import AIRiskPipeline

    # access on request: https://huggingface.co/luoxd96/AI-Risk-HNC, then `hf auth login` once
    pipe = AIRiskPipeline.from_pretrained("luoxd96/AI-Risk-HNC")   # downloads the two models once (cached)
    pipe.segment("ct.nii.gz", "ct_gtv.nii.gz")                       # GTVp (1) / GTVn (2) on the full CT
    result = pipe.predict("ct.nii.gz")                               # network score, GTV volumes, AI-Risk, group
    result = pipe.predict_preprocessed("crop.nii.gz", "crop_pred.nii.gz")  # head and neck crop + its segmentation

predict() runs the preprocessing of the paper (docs/preprocessing.md) and the locked model:
  1. air (-1024 HU) outside the body, TotalSegmentator "body" (airfill=False to skip it, as for RADCURE)
  2. nnU-Net v2 GTVp/GTVn segmentation of the full CT (3d_fullres, fold 0, checkpoint_final, mirroring)
  3. TotalSegmentator C1-C7 on the original CT; z crop of CT and segmentation from 20 mm above C1 to 30 mm below C7
     (at least 60 slices), RAS orientation
  4. network score: xy centre, sliding windows of 48 slices along z (stride 24), mean (external cohorts in the paper)
  5. AI-Risk = locked Cox model of the network score and log2(1 + GTVp mL); high risk if AI-Risk >= 0.0513
Patients with several CTs: average the per-CT results with AIRiskPipeline.patient_level (as in the paper).

The model repository holds
  segmentation/nnUNetTrainer__nnUNetPlans__3d_fullres/   nnU-Net model (plans.json, dataset.json, fold_0/checkpoint_final.pth)
  ai_risk_network/ai_risk_network_epoch100.pth           3D Deep Cox network (epoch 100)
  ai_risk_network/nnunet_plans.json                      encoder architecture of the network
  ai_risk_model.json                                     locked AI-Risk model (standardization, coefficients, cutoff)
Input CTs: NIfTI in Hounsfield units (any DICOM converter that keeps HU and geometry, e.g. dcm2niix).
"""
from __future__ import annotations

import contextlib
import json
import shutil
import sys
import tempfile
from pathlib import Path

import nibabel as nib
import numpy as np
import torch

HF_REPO = "luoxd96/AI-Risk-HNC"
SEG_MODEL = "segmentation/nnUNetTrainer__nnUNetPlans__3d_fullres"
SEG_CHECKPOINT = "checkpoint_final.pth"
NETWORK = "ai_risk_network/ai_risk_network_epoch100.pth"
NETWORK_PLANS = "ai_risk_network/nnunet_plans.json"
PARAMS = "ai_risk_model.json"


def case_name(path: str | Path) -> str:
    name = Path(path).name
    for ext in (".nii.gz", ".nii"):
        if name.endswith(ext):
            return name[: -len(ext)]
    return Path(path).stem


def _ts_device(device: str) -> str:
    """torch device (cuda, cuda:1, cpu) -> TotalSegmentator device (gpu, gpu:1, cpu)."""
    return "cpu" if device == "cpu" else device.replace("cuda", "gpu")


def _ts_binary() -> str:
    exe = Path(sys.executable).parent / "TotalSegmentator"
    return shutil.which("TotalSegmentator") or str(exe)


@contextlib.contextmanager
def _workdir(path: str | Path | None):
    if path is not None:
        p = Path(path)
        p.mkdir(parents=True, exist_ok=True)
        yield p
    else:
        with tempfile.TemporaryDirectory(prefix="airisk_") as tmp:
            yield Path(tmp)


class AIRiskPipeline:
    """Segmentation (nnU-Net) and AI-Risk (3D Deep Cox network + locked Cox model) of planning CTs."""

    def __init__(self, model_dir: str | Path, device: str | None = None):
        self.model_dir = Path(model_dir)
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.params = json.loads((self.model_dir / PARAMS).read_text())
        self._network = None
        self._segmenter = None

    @classmethod
    def from_pretrained(cls, repo_id_or_path: str | Path = HF_REPO, *, revision: str | None = None,
                        device: str | None = None, cache_dir: str | Path | None = None, token: str | None = None,
                        segmentation_only: bool = False) -> "AIRiskPipeline":
        """Model repository on the Hugging Face Hub (repo id) or a local copy of it (folder).
        The repository is gated: request access on its page, then log in once (`hf auth login`) or pass token.
        segmentation_only: download only the nnU-Net model."""
        p = Path(repo_id_or_path)
        if p.is_dir():
            return cls(p, device)
        from huggingface_hub import snapshot_download
        from huggingface_hub.errors import GatedRepoError, RepositoryNotFoundError

        allow = ["segmentation/*", "*.json", "*.md"] if segmentation_only else None
        try:
            local = snapshot_download(str(repo_id_or_path), revision=revision, cache_dir=cache_dir, token=token,
                                      allow_patterns=allow)
        except (GatedRepoError, RepositoryNotFoundError) as e:
            raise RuntimeError(
                f"No access to the models: request access at https://huggingface.co/{repo_id_or_path} (approved by "
                "the authors), then log in with a token of that account: `hf auth login`") from e
        return cls(local, device)

    # models, loaded on first use
    def network(self):
        if self._network is None:
            from airisk.evaluate import load_model
            self._network = load_model(self.model_dir / NETWORK, self.model_dir / NETWORK_PLANS,
                                       torch.device(self.device))
        return self._network

    def segmenter(self):
        if self._segmenter is None:
            from nnunetv2.inference.predict_from_raw_data import nnUNetPredictor
            pred = nnUNetPredictor(tile_step_size=0.5, use_gaussian=True, use_mirroring=True,
                                   perform_everything_on_device=self.device.startswith("cuda"),
                                   device=torch.device(self.device), verbose=False, verbose_preprocessing=False,
                                   allow_tqdm=False)
            pred.initialize_from_trained_model_folder(str(self.model_dir / SEG_MODEL), use_folds=(0,),
                                                      checkpoint_name=SEG_CHECKPOINT)
            self._segmenter = pred
        return self._segmenter

    # steps
    def airfill(self, ct: str | Path, out: str | Path) -> Path:
        """Step 1: air outside the body."""
        from airisk.airfill import body_airfill
        body_airfill(Path(ct), Path(out), device=_ts_device(self.device))
        return Path(out)

    def _nnunet(self, ct: Path, out: Path, work: Path) -> Path:
        trunc = work / "nnunet" / case_name(ct)
        trunc.parent.mkdir(parents=True, exist_ok=True)
        self.segmenter().predict_from_files_sequential([[str(ct)]], [str(trunc)], save_probabilities=False,
                                                       overwrite=True)
        out.parent.mkdir(parents=True, exist_ok=True)
        shutil.move(str(trunc) + ".nii.gz", str(out))
        return out

    def segment(self, ct: str | Path, out: str | Path | None = None, *, airfill: bool = True,
                work_dir: str | Path | None = None) -> Path:
        """Steps 1-2: GTVp (label 1) and GTVn (label 2) of the full CT, on the grid of the CT.
        out: mask file (default <CT folder>/<case>_pred.nii.gz). work_dir: keep the air-filled CT there.
        AI-Risk (predict) uses the volumes within the head and neck crop, which can be smaller than on the full CT."""
        ct = Path(ct)
        out = Path(out) if out else ct.parent / f"{case_name(ct)}_pred.nii.gz"
        with _workdir(work_dir) as w:
            src = self.airfill(ct, w / f"{case_name(ct)}_airfill.nii.gz") if airfill else ct
            return self._nnunet(src, out, w)

    def predict(self, ct: str | Path, *, out_dir: str | Path | None = None, airfill: bool = True,
                center_crop: bool = False) -> dict:
        """Steps 1-5 for one planning CT. out_dir: keep the intermediate files (air-filled CT, segmentation of
        the full CT, TotalSegmentator, head and neck crop <case>.nii.gz + <case>_pred.nii.gz) and result.json."""
        from airisk.hn_crop import crop_case, run_totalsegmentator, z_crop_bounds

        ct = Path(ct)
        case = case_name(ct)
        with _workdir(out_dir) as w:
            src = self.airfill(ct, w / f"{case}_airfill.nii.gz") if airfill else ct
            full = self._nnunet(src, w / f"{case}_full_pred.nii.gz", w)
            ts = w / "totalseg_roi_subset"
            run_totalsegmentator(ct, ts, device=_ts_device(self.device), ts_binary=_ts_binary(), quiet=True)
            rec = z_crop_bounds(nib.load(str(ct)), ts)
            if rec["status"] not in ("ok", "ok_fallback"):
                raise RuntimeError(f"{case}: head and neck crop failed ({rec['status']}; C1-C7 not found)")
            crop_ct, crop_seg = w / "crop" / f"{case}.nii.gz", w / "crop" / f"{case}_pred.nii.gz"
            crop_case(src, full, rec["k_bottom"], rec["k_top"], crop_ct, crop_seg)
            res = {"case_id": case, **self.predict_preprocessed(crop_ct, crop_seg, center_crop=center_crop),
                   "crop_k_bottom": int(rec["k_bottom"]), "crop_k_top": int(rec["k_top"]),
                   "crop_status": rec["status"], "airfill": airfill}
            if out_dir is not None:
                (w / "result.json").write_text(json.dumps(res, indent=2))
        return res

    @torch.no_grad()
    def predict_preprocessed(self, crop_ct: str | Path, crop_seg: str | Path, *, center_crop: bool = False) -> dict:
        """Steps 4-5 for a head and neck crop and its segmentation (e.g. the processed MDACC data).
        center_crop: one central patch (RADCURE scores of the paper) instead of z sliding windows."""
        from airisk.ai_risk import gtv_volumes
        from airisk.inference import predict_volume_center_crop, predict_volume_sliding_window_z
        from airisk.preprocess import load_full_volume_channels

        vol = load_full_volume_channels(crop_ct, crop_seg)
        dev = torch.device(self.device)
        f = predict_volume_center_crop if center_crop else predict_volume_sliding_window_z
        score = f(self.network(), vol, dev)
        gtvp, gtvn = gtv_volumes(crop_seg)
        return {"network_score": float(score), "gtvp_ml": gtvp, "gtvn_ml": gtvn, **self.risk(score, gtvp)}

    def risk(self, network_score: float, gtvp_ml: float) -> dict:
        """AI-Risk and risk group from the network score and the GTVp volume (locked model)."""
        from airisk.ai_risk import ai_risk
        r = float(ai_risk(np.array([network_score]), np.array([gtvp_ml]), self.params)[0])
        return {"ai_risk": r, "risk_group": "high" if r >= self.params["cutoff"] else "low"}

    def patient_level(self, results: list[dict]) -> dict:
        """Several CTs of one patient: mean network score and GTV volumes, then AI-Risk (as in the paper)."""
        s = float(np.mean([r["network_score"] for r in results]))
        p = float(np.mean([r["gtvp_ml"] for r in results]))
        n = float(np.mean([r["gtvn_ml"] for r in results]))
        return {"network_score": s, "gtvp_ml": p, "gtvn_ml": n, "n_scans": len(results), **self.risk(s, p)}
