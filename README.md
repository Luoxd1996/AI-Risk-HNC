# AI-Risk: deep learning prognostication from pretreatment CT in head and neck squamous cell carcinoma

AI-Risk is a fully automated prognostic score for progression-free survival (PFS) computed from the pretreatment
radiotherapy planning CT. This repository contains the code, the training logs, a tutorial that reproduces the external
validation in the public MDACC cohort and a Hugging Face example. The trained models (GTVp/GTVn segmentation and
AI-Risk) are on Hugging Face, [luoxd96/AI-Risk-HNC](https://huggingface.co/luoxd96/AI-Risk-HNC) (access on request).

## Pipeline

```
planning CT ──► 1. air outside ──► 2. nnU-Net GTVp/GTVn ──► 3. head and neck ──► 4. manifest ──► 5./6. 3D Deep Cox ──► 7. AI-Risk
   (NIfTI)         the body           on the full CT            z crop (CT+mask)                    network score      risk group
```

| Step | What | Code |
|---|---|---|
| 1 | Air (-1024 HU) outside the body, TotalSegmentator body mask (MDACC, trials; not RADCURE) | `scripts/preprocess/body_airfill.py` |
| 2 | Primary tumor (GTVp) and lymph node (GTVn) segmentation of the full CT, pretrained nnU-Net v2 ([Hugging Face](https://huggingface.co/luoxd96/AI-Risk-HNC); also [MSHub](https://github.com/Luoxd1996/MSHub)) | `scripts/segment_nnunet.py` |
| 3 | z crop of CT and segmentation: 20 mm above C1 to 30 mm below C7 (TotalSegmentator), >= 60 slices, RAS orientation | `scripts/preprocess/crop_head_neck.py`, [docs/preprocessing.md](docs/preprocessing.md) |
| 4 | Scan-level manifest (CT, segmentation, outcome) | `scripts/make_manifest.py` |
| 5 | Training of the 3D Deep Cox network on RADCURE (n = 2,600) | `scripts/train.sh`, `airisk/train.py` |
| 6 | Network score per CT (external cohorts: sliding window along the craniocaudal axis; RADCURE: central patch) | `airisk/evaluate.py` |
| 7 | AI-Risk = network score + log2(1 + GTVp volume), locked Cox model; high risk = AI-Risk >= 0.0513 | `airisk/ai_risk.py`, `configs/ai_risk_model.json` |

Model inputs: the CT and a binary mask of the AI-segmented GTVp and GTVn, resampled to 1.5 x 1.5 x 3.0 mm, HU
clipped to [-125, 275] and standardized per volume; patches of 48 x 256 x 256 voxels. Encoder: nnU-Net
3d_fullres architecture (6 stages), randomly initialized; global average pooling and a linear Cox layer; negative
Cox partial log-likelihood (Breslow ties); 100 epochs, AdamW (lr 1e-4, weight decay 1e-5); balanced sampling
(HPV-positive oropharyngeal cancer weighted up). Details: `scripts/train.sh`, `logs/training/`.

## Installation

```bash
git clone https://github.com/Luoxd1996/AI-Risk-HNC.git && cd AI-Risk-HNC
conda create -n airisk python=3.10 -y && conda activate airisk
pip install torch --index-url https://download.pytorch.org/whl/cu121   # a CUDA build matching your driver
pip install -r requirements.txt
pip install -e .
```

Or, for inference only: `pip install git+https://github.com/Luoxd1996/AI-Risk-HNC.git` (after PyTorch).

Tested with Python 3.10, PyTorch 2.10, nnunetv2 2.7.0, dynamic_network_architectures 0.4.3 and TotalSegmentator
2.13 on NVIDIA L40S GPUs. On one GPU, per CT: about 1 min for the nnU-Net segmentation of the full CT (mirroring
test-time augmentation), under 1 min for the two TotalSegmentator runs, under 1 s for the network score. Training
used 7 GPUs.

## Quick start with Hugging Face: segmentation or segmentation + AI-Risk

The two models, the nnU-Net GTVp/GTVn segmentation model and the AI-Risk model, are on the Hugging Face Hub
([luoxd96/AI-Risk-HNC](https://huggingface.co/luoxd96/AI-Risk-HNC)) and are downloaded on first use. Access is on
request:

1. request access on the model page (the authors approve requests);
2. log in once with a token of the approved account: `hf auth login`;
3. install this package (above).

```python
from airisk import AIRiskPipeline

pipe = AIRiskPipeline.from_pretrained("luoxd96/AI-Risk-HNC")
pipe.segment("ct.nii.gz", "ct_gtv.nii.gz")    # segmentation only: GTVp = 1, GTVn = 2, on the grid of the full CT
result = pipe.predict("ct.nii.gz")            # segmentation + AI-Risk (steps 1-7 of the pipeline above)
# {'network_score': ..., 'gtvp_ml': ..., 'gtvn_ml': ..., 'ai_risk': ..., 'risk_group': 'high' or 'low', ...}
```

```bash
airisk segment ct.nii.gz -o ct_gtv.nii.gz                  # or a folder of CTs: airisk segment cts/ -o masks/
airisk predict cts/ -o results/                            # -> results/ai_risk.csv (add --keep for the crops)
airisk predict crops/ -o results/ --preprocessed           # head and neck crops <case>.nii.gz + <case>_pred.nii.gz
```

Input: the planning CT as NIfTI in Hounsfield units. `predict` runs the preprocessing of the paper (air outside the
body, segmentation of the full CT, head and neck crop) and the locked model with the sliding-window inference used for
the external cohorts; `airfill=False` (`--no-airfill`) skips the air fill, as for RADCURE. Patients with several CTs:
`pipe.patient_level([result1, result2])` averages them as in the paper. `segment` returns the segmentation of the
full CT; the GTVp volume of AI-Risk is measured within the head and neck crop (as in the paper) and can be smaller.

**Example** ([examples/huggingface_example.py](examples/huggingface_example.py)), with the public example data
[luoxd96/AI-Risk-HNC-MDACC](https://huggingface.co/datasets/luoxd96/AI-Risk-HNC-MDACC) (processed MDACC data of the
paper and three full planning CTs):

```bash
python examples/huggingface_example.py segment   # segmentation only of a full planning CT
python examples/huggingface_example.py predict   # segmentation + AI-Risk of the three full planning CTs
python examples/huggingface_example.py mdacc     # MDACC validation of the paper: 84 high risk, C-index 0.691, HR 2.80
```

## Step by step with the scripts

The same pipeline as separate steps, with the two models downloaded from Hugging Face into `models/` (access on
request; not in git): `hf download luoxd96/AI-Risk-HNC --local-dir models`

```bash
python scripts/preprocess/body_airfill.py -i my_cts/ -o work/airfill/                   # full CTs (NIfTI, HU)
python scripts/segment_nnunet.py --model models/segmentation/nnUNetTrainer__nnUNetPlans__3d_fullres \
    --input work/airfill/ --output work/seg_full/
python scripts/preprocess/crop_head_neck.py --localize-dir my_cts/ --ct-dir work/airfill/ \
    --pred-dir work/seg_full/ --work-dir work/ts/ --out crops/                         # <case>.nii.gz + _pred
python scripts/make_manifest.py --cohort mydata --images crops/ --out manifests/mydata.csv
bash scripts/predict.sh manifests/mydata.csv mydata outputs/mydata                     # -> mydata_ai_risk.csv
```

`--cohort` selects the rows of the manifest and names the output files. The output has, per patient, the network
score, GTVp and GTVn volumes (mL), AI-Risk and the risk group.

## Tutorial (MDACC, public)

[tutorial/README.md](tutorial/README.md) runs steps 2-6 on the MDACC cohort (TCIA HNSCC collection, 205 patients) and
reproduces the reported results (C-index 0.691; high v low risk HR 2.80).

## Training

```bash
python scripts/build_radcure_tables.py --xlsx RADCURE_Clinical_v04_20241219.xlsx   # PFS and sampling tables
python scripts/make_manifest.py --cohort radcure --images $AIRISK_DATA/RADCURE --scans data/radcure/radcure_scans.csv \
    --split-file data/radcure/radcure_split.csv --outcomes $AIRISK_DATA/radcure_all_pfs_corrected.csv \
    --id-col pt_id --event-col pfs --time-col pfs_years --out manifests/radcure_train_val.csv
bash scripts/train.sh 7 0,1,2,3,4,5,6
```

The training/validation split of RADCURE (2,600/650, stratified by PFS event, seed 42) is in
`data/radcure/radcure_split.csv`. The released model is the checkpoint at epoch 100
(Hugging Face, `models/ai_risk_network/ai_risk_network_epoch100.pth` after the download above); its training log is in `logs/training/`.

Network scores of RADCURE were computed as in the validation during training, from one central 48 x 256 x 256 patch
per CT; the standardization of AI-Risk uses the training scores and the cutoff the validation scores
(`configs/ai_risk_model.json`). To reproduce them:

```bash
EVAL_ARGS="--center-crop --split val" bash scripts/predict.sh manifests/radcure_train_val.csv radcure outputs/radcure_val
EVAL_ARGS="--center-crop --split train" bash scripts/predict.sh manifests/radcure_train_val.csv radcure outputs/radcure_train
```

External cohorts (MDACC and the trials) were scored with the default, xy centre and z sliding windows (stride 24
slices), averaged per CT.

## Data

| Cohort | Use | Access |
|---|---|---|
| RADCURE (Princess Margaret, n = 3,250) | training and internal validation | [TCIA RADCURE](https://doi.org/10.7937/J47W-NM11) |
| MDACC (n = 205) | external validation; tutorial | [TCIA HNSCC](https://doi.org/10.7937/k9/tcia.2020.a8sh-7363); processed data of the paper: [Google Drive](https://drive.google.com/drive/folders/1Q183DMU2mTeFnef1_6tYvKXgqA6aoUlB?usp=sharing), [Hugging Face](https://huggingface.co/datasets/luoxd96/AI-Risk-HNC-MDACC) |
| RTOG 0522, RTOG 1016, NRG-HN002 | external validation | [NCTN/NCORP Data Archive](https://nctn-data-archive.nci.nih.gov/) (data use agreement; not distributed here) |

## Repository layout

```
airisk/        package: RADCURE PFS table, preprocessing, augmentation, model, Cox loss, training, inference, AI-Risk,
               Hugging Face pipeline (hub.py) and command line (cli.py)
configs/       nnU-Net plans of the encoder, training configuration, locked AI-Risk model
scripts/       segmentation, manifest, training and prediction entry points
models/        the two models from Hugging Face (downloaded, not in git)
logs/          training log, training history and curves; nnU-Net segmentation training progress
data/          RADCURE split; MDACC scan list and PFS for the tutorial
tutorial/      MDACC walk-through
examples/      Hugging Face example (segmentation only; segmentation + AI-Risk; MDACC validation)
docs/          preprocessing
```

## License and contact

Code: MIT License ([LICENSE](LICENSE)). Models ([luoxd96/AI-Risk-HNC](https://huggingface.co/luoxd96/AI-Risk-HNC) on
Hugging Face, access on request): [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/). Questions: open an issue.
