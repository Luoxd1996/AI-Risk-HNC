"""AI-Risk: deep learning prognostication from pretreatment CT in head and neck squamous cell carcinoma.

from airisk import AIRiskPipeline  (models from the Hugging Face Hub; see airisk/hub.py)
"""

__version__ = "1.1.0"


def __getattr__(name: str):
    if name == "AIRiskPipeline":  # imported on use, so that training code does not need huggingface_hub
        from airisk.hub import AIRiskPipeline
        return AIRiskPipeline
    raise AttributeError(f"module 'airisk' has no attribute {name!r}")
