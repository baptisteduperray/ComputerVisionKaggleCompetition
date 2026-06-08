"""Encoders and temporal heads.

Submodules import heavy optional deps (timm / transformers) lazily, so import the
specific module you need rather than this package:

    from whatnext.models.mae2d_vitb import M4AClassifier      # needs timm
    from whatnext.models.encoders_2d import TimmBackbone      # needs timm
    from whatnext.models.foundation import VJEPA2Wrapper      # needs transformers
"""
