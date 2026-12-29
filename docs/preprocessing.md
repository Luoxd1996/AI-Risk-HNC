# Preprocessing of the planning CT

Input: the pretreatment radiotherapy planning (simulation) CT of each patient as a NIfTI file in Hounsfield units
(`<case>.nii.gz`; any DICOM-to-NIfTI converter that keeps the HU values and the voxel geometry, e.g. dcm2niix or
SimpleITK). Output: the head and neck crop `<case>.nii.gz` and its segmentation `<case>_pred.nii.gz`, in RAS
orientation, which the rest of the pipeline uses.

The segmentation is made on the full CT and cut together with the CT; the crop itself is not segmented again.

```
full CT ──► 1. air outside the body ──► 2. nnU-Net GTVp/GTVn ──► 3. TotalSegmentator C1-C7 ──► z crop of CT + mask
           (MDACC, trials; not RADCURE)    on the full CT               20 mm above C1 to 30 mm below C7, >= 60 slices
```

## 1. Air outside the body (MDACC and the trials)

```bash
python scripts/preprocess/body_airfill.py -i nifti/HNSCC -o airfill/HNSCC
```

TotalSegmentator task `body` (body trunk and extremities); voxels outside the body are set to -1024 HU (patient couch
and other objects), voxels inside keep their values (float32 output). RADCURE was used without this step.

## 2. Segmentation of the full CT (GTVp, GTVn)

```bash
python scripts/segment_nnunet.py --model models/segmentation/nnUNetTrainer__nnUNetPlans__3d_fullres \
    --input airfill/HNSCC --output seg_full/HNSCC
```

Pretrained nnU-Net v2 model (Hugging Face, https://huggingface.co/luoxd96/AI-Risk-HNC, access on request:
`hf download luoxd96/AI-Risk-HNC --include "segmentation/*" --local-dir models`; also MSHub,
https://github.com/Luoxd1996/MSHub), 3d_fullres fold 0, `checkpoint_final.pth`,
nnU-Net defaults (tile step 0.5, Gaussian weighting, mirroring); labels 1 = GTVp, 2 = GTVn. For RADCURE the input is
the original CT.

## 3. Head and neck crop

```bash
python scripts/preprocess/crop_head_neck.py --localize-dir nifti/HNSCC --ct-dir airfill/HNSCC \
    --pred-dir seg_full/HNSCC --work-dir work/HNSCC --out $AIRISK_DATA/HNSCC
```

- TotalSegmentator `--roi_subset` (cervical vertebrae C1-C7, thyroid gland, esophagus, trachea, common carotid
  arteries; `--robust_crop`) on the original CT (`--localize-dir`).
- z range from 20 mm above the cranial end of C1 to 30 mm below the caudal end of C7; when C1 or C7 is missing or
  implausible, C2 or C6 plus one vertebral height is used. Ranges shorter than 60 slices are widened symmetrically to
  60 slices.
- The CT (`--ct-dir`) and its segmentation (`--pred-dir`) are cut to this range; the full axial field of view is
  kept. Both are stored in RAS orientation (`nibabel.as_closest_canonical`).
- `crop_bounds.csv` lists the range of every scan (voxel indices of the full CT) and whether a fallback was used.

The code is that of the preprocessing of the paper (`airisk/hn_crop.py`: same TotalSegmentator classes, bounds,
fallbacks and crop). Rerun on the data of the paper, it reproduced the original crops: the stored segmentations to
<= 8 voxels per scan (of about 10 to 18 million), the CT voxels exactly (RADCURE) or up to a few voxels of the air
fill (MDACC); with TotalSegmentator 2.13 the z range differed from the original one by one slice in some
scans (vertebra boundaries).

The reported results and the tutorial use the processed data of the paper (see tutorial/README.md). In those data,
the 27 MDACC scans whose range was widened to 60 slices were cut from the original CT (the segmentation is that of the
air-filled CT).

## Checks done in the paper

- Orientation of every CT and segmentation mask was checked against the original DICOM data. Volumes stored upside
  down along z can be listed in `$AIRISK_DATA/z_flip_list.csv` (columns `cohort`, `patient_id`,
  `apply_z_flip_at_load`) and are flipped at load time; no RADCURE or MDACC scan needs it.
- Contrast-enhanced and noncontrast scans are processed the same way.
