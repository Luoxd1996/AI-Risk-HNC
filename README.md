# AI-Risk: deep learning prognostication from pretreatment CT in head and neck squamous cell carcinoma

AI-Risk is a fully automated prognostic score for progression-free survival (PFS) computed from the pretreatment
radiotherapy planning CT. This repository contains the code, the trained model, the training logs and a tutorial that
reproduces the external validation in the public MDACC cohort.

## Pipeline

```
planning CT ──► 1. air outside ──► 2. nnU-Net GTVp/GTVn ──► 3. head and neck ──► 4. manifest ──► 5./6. 3D Deep Cox ──► 7. AI-Risk
   (NIfTI)         the body           on the full CT            z crop (CT+mask)                    network score      risk group
```

| Step | What | Code |
|---|---|---|
| 1 | Air (-1024 HU) outside the body, TotalSegmentator body mask (MDACC, trials; not RADCURE) | `scripts/preprocess/body_airfill.py` |
| 2 | Primary tumor (GTVp) and lymph node (GTVn) segmentation of the full CT, pretrained nnU-Net v2 ([MSHub](https://github.com/Luoxd1996/MSHub)) | `scripts/segment_nnunet.py` |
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

Tested with Python 3.10, PyTorch 2.10, nnunetv2 2.7.0, dynamic_network_architectures 0.4.3 and TotalSegmentator
2.13 on NVIDIA L40S GPUs. On one GPU, per CT: about 1 min for the nnU-Net segmentation of the full CT (mirroring
test-time augmentation), under 1 min for the two TotalSegmentator runs, under 1 s for the network score. Training
used 7 GPUs.

## Quick start: score your own CT scans

```bash
python scripts/preprocess/body_airfill.py -i my_cts/ -o work/airfill/                   # full CTs (NIfTI, HU)
python scripts/segment_nnunet.py --model <MSHub model folder> --input work/airfill/ --output work/seg_full/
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
(`weights/ai_risk_network_epoch100.pth`); its training log is in `logs/training/`.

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
| MDACC (n = 205) | external validation; tutorial | [TCIA HNSCC](https://doi.org/10.7937/k9/tcia.2020.a8sh-7363); processed data of the paper: [Google Drive](https://drive.google.com/drive/folders/136nCYg_we2p_C9cQrgxK1yP4sKuw0ULx?usp=sharing) |
| RTOG 0522, RTOG 1016, NRG-HN002 | external validation | [NCTN/NCORP Data Archive](https://nctn-data-archive.nci.nih.gov/) (data use agreement; not distributed here) |

## Repository layout

```
airisk/        package: RADCURE PFS table, preprocessing, augmentation, model, Cox loss, training, inference, AI-Risk
configs/       nnU-Net plans of the encoder, training configuration, locked AI-Risk model
scripts/       segmentation, manifest, training and prediction entry points
weights/       trained network (epoch 100)
logs/          training log, training history and curves; nnU-Net segmentation training progress
data/          RADCURE split; MDACC scan list and PFS for the tutorial
tutorial/      MDACC walk-through
docs/          preprocessing
```

## License and contact

Code and model weights: MIT License ([LICENSE](LICENSE)). Questions: open an issue.
