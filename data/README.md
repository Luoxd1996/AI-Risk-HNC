# Data files

| File | Content |
|---|---|
| `radcure/radcure_split.csv` | RADCURE patient ID and split (train, n = 2,600; val, n = 650): stratified by PFS event, seed 42 |
| `radcure/radcure_scans.csv` | RADCURE CT file of each patient (patient_id, scan_id, ct_file) |
| `mdacc/mdacc_scans.csv` | MDACC planning CT(s) used per patient (TCIA HNSCC file names) |
| `mdacc/mdacc_pfs.csv` | MDACC PFS as analyzed (event; pfs_years from the start of radiotherapy), derived from the TCIA clinical file |

Images are not included: download them from TCIA (RADCURE, HNSCC) and preprocess them (docs/preprocessing.md).
Patient IDs are the public TCIA IDs. No data of the NCTN trials (RTOG 0522, RTOG 1016, NRG-HN002) are included.
