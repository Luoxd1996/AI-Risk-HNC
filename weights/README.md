# Weights

| File | Content |
|---|---|
| `ai_risk_network_epoch100.pth` | 3D Deep Cox network of the paper (checkpoint at epoch 100; keys `epoch`, `model_state`, `val_c_index`) |

The locked AI-Risk model (standardization of the network score, Cox coefficients, cutoff) is
`configs/ai_risk_model.json`. The nnU-Net segmentation model is distributed through MSHub
(https://github.com/Luoxd1996/MSHub) and, together with this network, on the Hugging Face Hub:
https://huggingface.co/luoxd96/AI-Risk-HNC (used by `airisk.hub.AIRiskPipeline`).
