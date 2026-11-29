"""3D Deep Cox network: nnU-Net 3d_fullres encoder (randomly initialized), global average pooling, linear Cox head."""
from __future__ import annotations

import json
from pathlib import Path

import torch
import torch.nn as nn
from dynamic_network_architectures.building_blocks.plain_conv_encoder import PlainConvEncoder


def _import_class(path: str):
    module_name, class_name = path.rsplit(".", 1)
    module = __import__(module_name, fromlist=[class_name])
    return getattr(module, class_name)


def build_encoder_from_plans(plans_json: Path, input_channels: int = 1) -> PlainConvEncoder:
    with open(plans_json) as f:
        plans = json.load(f)
    arch = plans["configurations"]["3d_fullres"]["architecture"]
    kwargs = dict(arch["arch_kwargs"])
    for key in arch.get("_kw_requires_import", []):
        if kwargs.get(key) is not None and isinstance(kwargs[key], str):
            kwargs[key] = _import_class(kwargs[key])
    if isinstance(kwargs["norm_op"], str):
        kwargs["norm_op"] = _import_class(kwargs["norm_op"])
    if isinstance(kwargs["nonlin"], str):
        kwargs["nonlin"] = _import_class(kwargs["nonlin"])
    if kwargs.get("dropout_op") is not None and isinstance(kwargs["dropout_op"], str):
        kwargs["dropout_op"] = _import_class(kwargs["dropout_op"])

    return PlainConvEncoder(
        input_channels=input_channels,
        n_stages=kwargs["n_stages"],
        features_per_stage=kwargs["features_per_stage"],
        conv_op=kwargs["conv_op"],
        kernel_sizes=kwargs["kernel_sizes"],
        strides=kwargs["strides"],
        n_conv_per_stage=kwargs["n_conv_per_stage"],
        conv_bias=kwargs["conv_bias"],
        norm_op=kwargs["norm_op"],
        norm_op_kwargs=kwargs["norm_op_kwargs"],
        dropout_op=kwargs["dropout_op"],
        dropout_op_kwargs=kwargs["dropout_op_kwargs"],
        nonlin=kwargs["nonlin"],
        nonlin_kwargs=kwargs["nonlin_kwargs"],
        return_skips=True,
    )


class NnUNetCoxSurvival(nn.Module):
    def __init__(self, plans_json: Path, input_channels: int = 2):
        super().__init__()
        self.input_channels = input_channels
        self.encoder = build_encoder_from_plans(plans_json, input_channels=input_channels)
        bottleneck_channels = self.encoder.output_channels[-1]
        self.pool = nn.AdaptiveAvgPool3d(1)
        self.dropout = nn.Dropout(0.25)
        self.head = nn.Linear(bottleneck_channels, 1)

    def encode_features(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """x [B, C, D, H, W] -> (pooled imaging feature [B, F], risk logit [B])."""
        if x.dim() != 5:
            raise ValueError(f"Expected a 5D image tensor, got {tuple(x.shape)}")
        feat = self.pool(self.encoder(x)[-1]).flatten(1)
        feat = self.dropout(feat)
        return feat, self.head(feat).squeeze(-1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.encode_features(x)[1]


def build_survival_model(plans_json: Path, input_channels: int = 2) -> NnUNetCoxSurvival:
    return NnUNetCoxSurvival(plans_json, input_channels=input_channels)
