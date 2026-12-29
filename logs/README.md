# Training logs

`training/` (3D Deep Cox network, RADCURE training n = 2,600; validation n = 650; 7 GPUs, 100 epochs):

| File | Content |
|---|---|
| `train.log` | full log of the run that produced the released network (`ai_risk_network/ai_risk_network_epoch100.pth` on Hugging Face, luoxd96/AI-Risk-HNC) |
| `train_history.csv` | per epoch: training loss; validation C-index (all patients, and HPV-positive OPC subsets) |
| `train_config.json` | configuration of the run, as written (paths made relative) |
| `training_curves.png` | training loss and validation C-index by epoch |

`segmentation/nnunet_fold0_progress.png`: training progress of the nnU-Net segmentation model (fold 0), as written by
nnU-Net.

The log, history and configuration are those of the run; only names were changed to the names of this repository
(numbers unchanged): `pfs_cox` is the earlier name of the `airisk` package; the training sampler is called balanced
sampling (`--sample-strategy balanced`: HPV-positive oropharyngeal cancer with <= 10 pack-years x2.0, other
HPV-positive oropharyngeal cancer x1.5, all others x1.0); `HPV+ OPC <=10 PY` and `HPV+ OPC` are the corresponding
subsets of the RADCURE validation cohort (n = 115 and 208), monitored during training but not used for model
selection. `train_config.json` also lists options of the research code that had no effect with `backbone = nnunet`
(`patch_mode`, `patch_stats`, `roi_size_xyz`, `pretrained`, `imagenet_init`).
