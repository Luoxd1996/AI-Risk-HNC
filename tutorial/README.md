# Tutorial: AI-Risk in the MDACC cohort

This walk-through scores the 205 MDACC patients (TCIA HNSCC collection) with the released model and reproduces the
external validation reported in the paper. Everything used here is public.

Expected results: 205 patients, 88 PFS events; 84 high risk; C-index 0.691;
HR, high v low risk, 2.80 (95% CI, 1.82 to 4.31).

The same steps, with figures and the outputs of a full run, are in the notebook
[mdacc_tutorial.ipynb](mdacc_tutorial.ipynb).

## 0. Models and data

The two models are on Hugging Face (access on request: request it on
https://huggingface.co/luoxd96/AI-Risk-HNC, then `hf auth login`). From the repository root:

```bash
hf download luoxd96/AI-Risk-HNC --local-dir models
```

The processed MDACC data of the paper (head and neck crops `<case>.nii.gz` and segmentations `<case>_pred.nii.gz` of
the 207 planning CTs listed in `data/mdacc/mdacc_scans.csv`; one CT per patient, one patient has three; 1.3 GB) are the
input of this tutorial. Download them from
[Google Drive](https://drive.google.com/drive/folders/1Q183DMU2mTeFnef1_6tYvKXgqA6aoUlB?usp=sharing) or Hugging Face
(`hf download luoxd96/AI-Risk-HNC-MDACC --repo-type dataset --local-dir mdacc`, folder `mdacc/processed/HNSCC`), put the
`.nii.gz` files in one folder named `HNSCC` and point the code to its parent folder:

```bash
export AIRISK_DATA=/path/to/images            # contains HNSCC/<case>.nii.gz and HNSCC/<case>_pred.nii.gz
```

`data/mdacc/mdacc_pfs.csv` holds the PFS of the 205 patients as analyzed (event: progression or death; pfs_years from
the start of radiotherapy), derived from `HNSCC-MDA-Data_update_20240514.xlsx` of the TCIA collection.

## 1. Preprocessing (only when starting from the TCIA images)

Download the TCIA HNSCC collection (https://doi.org/10.7937/k9/tcia.2020.a8sh-7363), convert the planning CTs to
NIfTI (`nifti/HNSCC/<case>.nii.gz`, names as in `data/mdacc/mdacc_scans.csv`) and run the three steps of
[../docs/preprocessing.md](../docs/preprocessing.md) (air outside the body, nnU-Net segmentation of the full CT from
Hugging Face, head and neck crop):

```bash
python scripts/preprocess/body_airfill.py -i nifti/HNSCC -o work/airfill/HNSCC
python scripts/segment_nnunet.py --model models/segmentation/nnUNetTrainer__nnUNetPlans__3d_fullres \
    --input work/airfill/HNSCC --output work/seg_full/HNSCC
python scripts/preprocess/crop_head_neck.py --localize-dir nifti/HNSCC --ct-dir work/airfill/HNSCC \
    --pred-dir work/seg_full/HNSCC --work-dir work/ts/HNSCC --out $AIRISK_DATA/HNSCC
```

Labels of `<case>_pred.nii.gz`: 0 background, 1 GTVp, 2 GTVn.

## 2. Manifest

```bash
python scripts/make_manifest.py --cohort hnscc --split external --images $AIRISK_DATA/HNSCC \
    --scans data/mdacc/mdacc_scans.csv --outcomes data/mdacc/mdacc_pfs.csv --out manifests/mdacc.csv
```

## 3. Network score, AI-Risk and risk group

```bash
bash scripts/predict.sh manifests/mdacc.csv hnscc outputs/mdacc data/mdacc/mdacc_pfs.csv
```

This runs `airisk.evaluate` (network score per CT: sliding window of 48 slices with a stride of 24 along the
craniocaudal axis, centered in-plane, averaged) and then `airisk.ai_risk`:

```
AI-Risk = 1.0459 x (network score - 0.0313) / 1.0413 + 0.0519 x log2(1 + GTVp mL)
high risk if AI-Risk >= 0.0513 (median of the RADCURE validation cohort)
```

Outputs in `outputs/mdacc/`:

| File | Content |
|---|---|
| `hnscc_risk_scores.csv` | network score per CT scan |
| `hnscc_patient_risk_scores.csv` | network score per patient (mean over scans) |
| `hnscc_ai_risk.csv` | per patient: network score, GTVp and GTVn (mL), AI-Risk, risk group |

and the printed C-index and HR, to compare with the expected results above.

With the processed data of the paper these match the reported results exactly (network scores within 4e-4 of the
original ones; float differences between GPUs). Rerunning the preprocessing reproduces the segmentations of the
paper to <= 8 voxels per scan ([../docs/preprocessing.md](../docs/preprocessing.md)).

## 4. Kaplan-Meier curves

```python
import pandas as pd
from lifelines import KaplanMeierFitter
import matplotlib.pyplot as plt

d = pd.read_csv("outputs/mdacc/hnscc_ai_risk.csv").merge(pd.read_csv("data/mdacc/mdacc_pfs.csv"), on="patient_id")
ax = plt.gca()
for g, c in (("low", "#3B6FB6"), ("high", "#D1495B")):
    x = d[d.risk_group == g]
    KaplanMeierFitter().fit(x.pfs_years, x.event, label=f"{g} risk (n = {len(x)})").plot_survival_function(ax=ax, color=c)
ax.set(xlabel="Years", ylabel="PFS")
plt.savefig("outputs/mdacc/km.png", dpi=200)
```
