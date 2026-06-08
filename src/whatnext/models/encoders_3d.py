"""
Wrapper for torchvision.models.video.* (MViTv2-S, Swin3D-T, R3D-18, R(2+1)D-18, S3D)
pretrained on Kinetics-400.

Bridges the dataset's (B, T, C, H, W) tensors to the (B, C, T, H, W) layout the
torchvision video models expect, plus temporal upsampling from our 4 frames to
the model's native temporal length (16 by default).

The model expects pixel values normalized with Kinetics stats (mean=0.45, std=0.225).
Caller is responsible for using matching transforms (no ImageNet renorm here).
"""

from __future__ import annotations

from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F


def _build_backbone(name: str, pretrained: bool):
    name = name.lower()
    if name == "mvit_v2_s":
        from torchvision.models.video import mvit_v2_s, MViT_V2_S_Weights
        weights = MViT_V2_S_Weights.KINETICS400_V1 if pretrained else None
        m = mvit_v2_s(weights=weights)
        # head is Sequential(Dropout, Linear(768, 400))
        in_feat = m.head[-1].in_features
        return m, ("head", -1), in_feat
    if name == "swin3d_t":
        from torchvision.models.video import swin3d_t, Swin3D_T_Weights
        weights = Swin3D_T_Weights.KINETICS400_V1 if pretrained else None
        m = swin3d_t(weights=weights)
        in_feat = m.head.in_features
        return m, ("head", None), in_feat
    if name == "swin3d_s":
        from torchvision.models.video import swin3d_s, Swin3D_S_Weights
        weights = Swin3D_S_Weights.KINETICS400_V1 if pretrained else None
        m = swin3d_s(weights=weights)
        in_feat = m.head.in_features
        return m, ("head", None), in_feat
    if name == "r3d_18":
        from torchvision.models.video import r3d_18, R3D_18_Weights
        weights = R3D_18_Weights.KINETICS400_V1 if pretrained else None
        m = r3d_18(weights=weights)
        in_feat = m.fc.in_features
        return m, ("fc", None), in_feat
    if name == "r2plus1d_18":
        from torchvision.models.video import r2plus1d_18, R2Plus1D_18_Weights
        weights = R2Plus1D_18_Weights.KINETICS400_V1 if pretrained else None
        m = r2plus1d_18(weights=weights)
        in_feat = m.fc.in_features
        return m, ("fc", None), in_feat
    if name == "s3d":
        from torchvision.models.video import s3d, S3D_Weights
        weights = S3D_Weights.KINETICS400_V1 if pretrained else None
        m = s3d(weights=weights)
        # s3d head is Sequential
        in_feat = None
        for child in reversed(list(m.classifier.modules())):
            if isinstance(child, nn.Conv3d):
                in_feat = child.in_channels
                break
        return m, ("classifier", None), in_feat
    raise ValueError(f"Unknown torchvision video backbone: {name}")


class VideoTorchvision(nn.Module):
    """
    Wraps torchvision video backbones for our 4-frame inputs.

    Forward expects (B, T, C, H, W) where T == cfg.dataset.num_frames (typically 4).
    Internally permutes to (B, C, T, H, W), upsamples T to ``temporal_length``
    (default 16) via trilinear interpolation, and replaces the K-400 head with
    a fresh Linear(num_classes).
    """

    def __init__(
        self,
        backbone_name: str,
        num_classes: int,
        pretrained: bool = True,
        temporal_length: int = 16,
        spatial_size: int = 224,
        dropout: float = 0.0,
        temporal_mode: str = "interp",  # "interp" | "repeat"
    ) -> None:
        super().__init__()
        backbone, head_loc, in_feat = _build_backbone(backbone_name, pretrained)
        self.backbone_name = backbone_name
        self.temporal_length = int(temporal_length)
        self.spatial_size = int(spatial_size)
        self.temporal_mode = temporal_mode

        # Replace classification head with our num_classes head.
        new_head = nn.Sequential(
            nn.Dropout(dropout) if dropout > 0 else nn.Identity(),
            nn.Linear(in_feat, num_classes),
        )

        attr, idx = head_loc
        if backbone_name == "s3d":
            # s3d's classifier is a Sequential of Conv3d -> AvgPool -> ... we
            # replace it with global pool -> Linear by chaining a small module.
            class S3DHead(nn.Module):
                def __init__(self, in_c: int, num_classes: int, dropout: float):
                    super().__init__()
                    self.pool = nn.AdaptiveAvgPool3d(1)
                    self.drop = nn.Dropout(dropout) if dropout > 0 else nn.Identity()
                    self.fc = nn.Linear(in_c, num_classes)

                def forward(self, x):
                    x = self.pool(x).flatten(1)
                    x = self.drop(x)
                    return self.fc(x)

            backbone.classifier = S3DHead(in_feat, num_classes, dropout)
        elif idx is None:
            setattr(backbone, attr, new_head)
        else:
            getattr(backbone, attr)[idx] = new_head

        self.backbone = backbone

    def _prep_input(self, video_batch: torch.Tensor) -> torch.Tensor:
        # (B, T, C, H, W) -> (B, C, T, H, W)
        x = video_batch.permute(0, 2, 1, 3, 4).contiguous()
        b, c, t, h, w = x.shape
        target_t = self.temporal_length
        target_hw = self.spatial_size
        if (t, h, w) == (target_t, target_hw, target_hw):
            return x
        if self.temporal_mode == "repeat" and target_t % t == 0:
            x = x.repeat_interleave(target_t // t, dim=2)
            if (h, w) != (target_hw, target_hw):
                # spatial-only resize
                x = F.interpolate(
                    x.reshape(b * target_t, c, h, w),
                    size=(target_hw, target_hw),
                    mode="bilinear",
                    align_corners=False,
                ).reshape(b, c, target_t, target_hw, target_hw)
            return x
        # interp (default): trilinear over (T, H, W)
        return F.interpolate(
            x,
            size=(target_t, target_hw, target_hw),
            mode="trilinear",
            align_corners=False,
        )

    def forward(self, video_batch: torch.Tensor) -> torch.Tensor:
        x = self._prep_input(video_batch)
        return self.backbone(x)
