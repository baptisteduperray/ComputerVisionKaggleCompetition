"""
Generic per-frame backbone (any timm/torchvision name) + temporal head.

Forward:
    Input:  (B, T, C, H, W)
    -> reshape (B*T, C, H, W) -> backbone -> (B*T, F)
    -> temporal head (mean | lstm | bilstm | transformer | tconv) -> (B, hidden)
    -> Linear -> (B, num_classes)

Temporal heads: mean, lstm, bilstm, transformer, tconv. The mean & lstm branches
are the originals; bilstm/transformer/tconv were added later with backward-compatible
state_dict keys, so existing checkpoints keep loading unchanged.
"""

from __future__ import annotations

import math
from typing import Optional

import timm
import torch
import torch.nn as nn


def _sinusoidal_pos_embedding(num_tokens: int, dim: int) -> torch.Tensor:
    pe = torch.zeros(num_tokens, dim)
    position = torch.arange(0, num_tokens, dtype=torch.float32).unsqueeze(1)
    div_term = torch.exp(torch.arange(0, dim, 2, dtype=torch.float32) * (-math.log(10000.0) / dim))
    pe[:, 0::2] = torch.sin(position * div_term)
    pe[:, 1::2] = torch.cos(position * div_term)
    return pe  # (num_tokens, dim)


class TimmBackbone(nn.Module):
    def __init__(
        self,
        backbone_name: str,
        num_classes: int,
        pretrained: bool = True,
        temporal: str = "mean",
        lstm_hidden_size: int = 512,
        dropout: float = 0.0,
        transformer_heads: int = 4,
        transformer_layers: int = 2,
        transformer_dim: Optional[int] = None,
        tconv_channels: int = 512,
        tconv_blocks: int = 1,
        num_frames: int = 4,
    ) -> None:
        super().__init__()
        self.backbone = timm.create_model(
            backbone_name,
            pretrained=pretrained,
            num_classes=0,
            global_pool="avg",
        )
        feature_dim = int(self.backbone.num_features)
        self.temporal = temporal
        self.num_frames = int(num_frames)

        if temporal == "mean":
            head_in = feature_dim
            self.lstm = None
        elif temporal == "lstm":
            self.lstm = nn.LSTM(
                input_size=feature_dim,
                hidden_size=lstm_hidden_size,
                num_layers=1,
                batch_first=True,
                bidirectional=False,
            )
            head_in = lstm_hidden_size
        elif temporal == "bilstm":
            self.bilstm = nn.LSTM(
                input_size=feature_dim,
                hidden_size=lstm_hidden_size,
                num_layers=1,
                batch_first=True,
                bidirectional=True,
            )
            head_in = lstm_hidden_size * 2
        elif temporal == "transformer":
            d_model = int(transformer_dim or min(feature_dim, 512))
            self.proj_in = nn.Linear(feature_dim, d_model) if d_model != feature_dim else nn.Identity()
            self.cls_token = nn.Parameter(torch.zeros(1, 1, d_model))
            nn.init.trunc_normal_(self.cls_token, std=0.02)
            pe = _sinusoidal_pos_embedding(self.num_frames + 1, d_model)
            self.register_buffer("pos_embed", pe.unsqueeze(0), persistent=False)
            layer = nn.TransformerEncoderLayer(
                d_model=d_model,
                nhead=transformer_heads,
                dim_feedforward=d_model * 4,
                dropout=dropout,
                batch_first=True,
                activation="gelu",
                norm_first=True,
            )
            self.tfm = nn.TransformerEncoder(layer, num_layers=transformer_layers)
            head_in = d_model
        elif temporal == "tconv":
            blocks = []
            in_ch = feature_dim
            out_ch = int(tconv_channels)
            for i in range(int(tconv_blocks)):
                blocks += [
                    nn.Conv1d(in_ch, out_ch, kernel_size=3, padding=1),
                    nn.BatchNorm1d(out_ch),
                    nn.GELU(),
                ]
                in_ch = out_ch
            self.tconv = nn.Sequential(*blocks)
            head_in = out_ch
        else:
            raise ValueError(f"Unknown temporal head: {temporal}")

        self.dropout = nn.Dropout(dropout) if dropout > 0 else nn.Identity()
        self.classifier = nn.Linear(head_in, num_classes)

    def forward(self, video_batch: torch.Tensor) -> torch.Tensor:
        b, t, c, h, w = video_batch.shape
        frames = video_batch.reshape(b * t, c, h, w)
        feats = self.backbone(frames)  # (B*T, F)
        feats = feats.view(b, t, -1)

        if self.temporal == "mean":
            pooled = feats.mean(dim=1)
        elif self.temporal == "lstm":
            out, _ = self.lstm(feats)
            pooled = out[:, -1, :]
        elif self.temporal == "bilstm":
            out, _ = self.bilstm(feats)
            pooled = torch.cat([out[:, -1, :out.size(2) // 2], out[:, 0, out.size(2) // 2:]], dim=1)
        elif self.temporal == "transformer":
            x = self.proj_in(feats)
            cls = self.cls_token.expand(b, -1, -1)
            x = torch.cat([cls, x], dim=1)
            x = x + self.pos_embed[:, : x.size(1), :]
            x = self.tfm(x)
            pooled = x[:, 0, :]
        elif self.temporal == "tconv":
            x = feats.transpose(1, 2)  # (B, F, T)
            x = self.tconv(x)
            pooled = x.mean(dim=-1)
        else:
            raise RuntimeError(f"Unknown temporal head at fwd: {self.temporal}")

        pooled = self.dropout(pooled)
        return self.classifier(pooled)
