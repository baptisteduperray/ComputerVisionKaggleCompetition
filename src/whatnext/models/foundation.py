"""
HuggingFace V-JEPA 2 wrapper. Designed for the SSv2-fine-tuned checkpoint
``facebook/vjepa2-vitl-fpc16-256-ssv2`` by default (ViT-L, 16 frames-per-clip,
256 px, already fine-tuned on Something-Something-V2 — same action family as
our 33-class task).

Forward expects (B, T, C, H, W). V-JEPA 2's native temporal length is 16 and
spatial size is 256 for this variant; we trilinear-upsample our T=4 inputs to
T=16 and H/W from 224 to 256 (consistent with our VideoMAE wrapper approach).

V-JEPA 2 uses ImageNet normalization (mean 0.485/0.456/0.406, std 0.229/0.224/0.225),
so callers should set ``use_kinetics_norm=false`` in the dataset config.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class VJEPA2Wrapper(nn.Module):
    def __init__(
        self,
        hf_name: str = "facebook/vjepa2-vitl-fpc16-256-ssv2",
        num_classes: int = 33,
        pretrained: bool = True,
        temporal_length: int = 16,
        spatial_size: int = 256,
        dropout: float = 0.0,
        freeze_backbone: bool = False,
    ) -> None:
        super().__init__()
        from transformers import VJEPA2ForVideoClassification, VJEPA2Config

        if pretrained:
            self.model = VJEPA2ForVideoClassification.from_pretrained(
                hf_name,
                num_labels=num_classes,
                ignore_mismatched_sizes=True,
            )
        else:
            cfg = VJEPA2Config.from_pretrained(hf_name)
            cfg.num_labels = num_classes
            self.model = VJEPA2ForVideoClassification(cfg)

        if dropout > 0:
            classifier = self.model.classifier
            in_feat = classifier.in_features
            self.model.classifier = nn.Sequential(
                nn.Dropout(dropout), nn.Linear(in_feat, num_classes)
            )

        if freeze_backbone:
            for name, p in self.model.named_parameters():
                if not name.startswith("classifier"):
                    p.requires_grad = False

        self.temporal_length = int(temporal_length)
        self.spatial_size = int(spatial_size)

    def _prep_input(self, x: torch.Tensor) -> torch.Tensor:
        # (B, T, C, H, W) — temporal + spatial upsample if needed.
        b, t, c, h, w = x.shape
        target_t = self.temporal_length
        target_hw = self.spatial_size
        if (t, h, w) == (target_t, target_hw, target_hw):
            return x
        x_ = x.permute(0, 2, 1, 3, 4).contiguous()
        x_ = F.interpolate(
            x_,
            size=(target_t, target_hw, target_hw),
            mode="trilinear",
            align_corners=False,
        )
        return x_.permute(0, 2, 1, 3, 4).contiguous()

    def forward(self, video_batch: torch.Tensor) -> torch.Tensor:
        x = self._prep_input(video_batch)
        out = self.model(pixel_values_videos=x)
        return out.logits
