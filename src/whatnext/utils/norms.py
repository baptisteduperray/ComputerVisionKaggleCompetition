"""Normalisation constants used across the project.

* MAE       — our self-supervised encoders (m4 / m5) are trained with mean=std=0.5.
* IMAGENET  — ImageNet-pretrained backbones and the HuggingFace foundation models.
* KINETICS  — Kinetics-400 video backbones (torchvision r2plus1d / mc3 / s3d / swin3d).
"""
MAE_MEAN = (0.5, 0.5, 0.5)
MAE_STD = (0.5, 0.5, 0.5)
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)
KINETICS_MEAN = (0.45, 0.45, 0.45)
KINETICS_STD = (0.225, 0.225, 0.225)
