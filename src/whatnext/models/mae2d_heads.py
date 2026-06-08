"""m4 variants — alternate temporal heads on top of the m4a backbone.

m4b = backbone(STViTBackbone ViT-B + ST K=6, MAE-pretrained) + LSTMHead
m4c = backbone(same) + HybridHead (Perceiver || BiLSTM, concat features)

Both reuse the same MAE-B pretrain weights as m4a.
"""
from __future__ import annotations

from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from .mae2d_vitb import (
    STViTBackbone, PerceiverHead, PairDirectionHead,
)


# ----------------------------- LSTM head -----------------------------

class LSTMHead(nn.Module):
    """BiLSTM over per-frame CLS tokens.

    Input:  (B, T, N+1, D) all tokens from STViTBackbone
    Use:    CLS token of each frame as the sequence
    Output: (B, D) pooled video vector
    """

    def __init__(self, embed_dim: int = 768, hidden_dim: int = 384,
                 num_layers: int = 1, dropout: float = 0.30,
                 bidirectional: bool = True):
        super().__init__()
        self.embed_dim = embed_dim
        self.bidirectional = bidirectional
        self.lstm = nn.LSTM(
            input_size=embed_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            bidirectional=bidirectional,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )
        out_dim = hidden_dim * (2 if bidirectional else 1)
        self.dropout = nn.Dropout(dropout)
        self.norm = nn.LayerNorm(out_dim)
        # Project back to embed_dim so classifier matches m4a interface
        self.proj = nn.Linear(out_dim, embed_dim)

    def forward(self, tokens: torch.Tensor) -> torch.Tensor:
        # tokens: (B, T, N+1, D) → CLS per frame: (B, T, D)
        cls_seq = tokens[:, :, 0, :]
        out, _ = self.lstm(cls_seq)  # (B, T, out_dim)
        out = self.dropout(out)
        out = self.norm(out)
        out = self.proj(out)  # (B, T, embed_dim)
        return out.mean(dim=1)  # (B, embed_dim)


# ----------------------------- Relational Transformer head -----------------------------

class RelationalTransformerHead(nn.Module):
    """Pair-relation transformer head.

    For T=4 frames, builds 6 ordered pairs (i, j) with i<j.
    Each pair token = [ci, cj, cj-ci, ci+cj] (4*D dim), projected to D.
    Then self-attention over the 6 pair tokens — model learns which pairs matter.

    Targets time-reversal failure mode (cluster 2: Folding/Unfolding,
    Closing/Opening) via the anti-symmetric (cj - ci) component.
    """

    def __init__(self, embed_dim: int = 768, num_heads: int = 8,
                 num_layers: int = 2, mlp_ratio: float = 4.0,
                 dropout: float = 0.30, num_frames: int = 4):
        super().__init__()
        self.num_frames = num_frames
        # Precompute pair indices (i, j) for T=4 → 6 pairs
        self.pairs = [(i, j) for i in range(num_frames)
                      for j in range(i + 1, num_frames)]
        self.num_pairs = len(self.pairs)  # 6 for T=4

        # Project [ci, cj, cj-ci, ci+cj] (4D) → D per pair
        self.pair_proj = nn.Linear(4 * embed_dim, embed_dim)

        # Self-attention over pair tokens
        self.transformer = nn.TransformerEncoder(
            nn.TransformerEncoderLayer(
                d_model=embed_dim, nhead=num_heads,
                dim_feedforward=int(embed_dim * mlp_ratio),
                dropout=dropout, batch_first=True,
                norm_first=True, activation="gelu",
            ),
            num_layers=num_layers,
        )
        self.final_norm = nn.LayerNorm(embed_dim)

    def forward(self, tokens: torch.Tensor) -> torch.Tensor:
        """tokens: (B, T, N+1, D) → (B, D)."""
        per_frame_cls = tokens[:, :, 0, :]  # (B, T, D)
        feats = []
        for (i, j) in self.pairs:
            ci, cj = per_frame_cls[:, i], per_frame_cls[:, j]
            feats.append(torch.cat([ci, cj, cj - ci, ci + cj], dim=-1))
        x = torch.stack(feats, dim=1)  # (B, num_pairs, 4D)
        x = self.pair_proj(x)  # (B, num_pairs, D)
        x = self.transformer(x)
        x = self.final_norm(x)
        return x.mean(dim=1)  # (B, D)


# ----------------------------- Hybrid head -----------------------------

class HybridHead(nn.Module):
    """Parallel Perceiver + BiLSTM, concat features.

    Output dim = 2 * embed_dim (classifier sees 1536 if embed_dim=768).
    """

    def __init__(self, embed_dim: int = 768, num_queries: int = 16,
                 num_perceiver_layers: int = 4, num_cross_attn: int = 2,
                 head_dropout: float = 0.30, head_drop_path_max: float = 0.10,
                 lstm_hidden: int = 384, max_frames: int = 4):
        super().__init__()
        self.perceiver = PerceiverHead(
            embed_dim=embed_dim, num_queries=num_queries,
            num_heads=embed_dim // 64, num_self_layers=num_perceiver_layers,
            num_cross_attn=num_cross_attn, dropout=head_dropout,
            drop_path_max=head_drop_path_max, max_frames=max_frames,
        )
        self.lstm = LSTMHead(
            embed_dim=embed_dim, hidden_dim=lstm_hidden, num_layers=1,
            dropout=head_dropout, bidirectional=True,
        )
        self.norm = nn.LayerNorm(2 * embed_dim)
        self.out_dim = 2 * embed_dim

    def forward(self, tokens: torch.Tensor) -> torch.Tensor:
        p_feat = self.perceiver(tokens)  # (B, D)
        l_feat = self.lstm(tokens)        # (B, D)
        feat = torch.cat([p_feat, l_feat], dim=-1)
        return self.norm(feat)


# ----------------------------- Variant classifiers -----------------------------

class M4BClassifier(nn.Module):
    """m4b = STViTBackbone + LSTMHead + Linear (Perceiver replaced)."""

    def __init__(
        self,
        num_classes: int = 33,
        img_size: int = 224,
        patch_size: int = 16,
        embed_dim: int = 768,
        depth: int = 12,
        num_heads: int = 12,
        num_st_layers: int = 6,
        num_frames: int = 4,
        lstm_hidden: int = 384,
        lstm_num_layers: int = 1,
        head_dropout: float = 0.30,
        backbone_drop_path_max: float = 0.30,
        pair_direction: bool = True,
    ):
        super().__init__()
        self.backbone = STViTBackbone(
            img_size=img_size, patch_size=patch_size, embed_dim=embed_dim,
            depth=depth, num_heads=num_heads, num_st_layers=num_st_layers,
            num_frames=num_frames, drop_path_max=backbone_drop_path_max,
        )
        self.head = LSTMHead(
            embed_dim=embed_dim, hidden_dim=lstm_hidden,
            num_layers=lstm_num_layers, dropout=head_dropout,
            bidirectional=True,
        )
        self.classifier = nn.Linear(embed_dim, num_classes)
        nn.init.trunc_normal_(self.classifier.weight, std=0.01)
        nn.init.zeros_(self.classifier.bias)
        self.pair_head: Optional[PairDirectionHead] = (
            PairDirectionHead(embed_dim) if pair_direction else None
        )

    def encode(self, clips: torch.Tensor) -> torch.Tensor:
        tokens = self.backbone(clips)
        return self.head(tokens)

    def forward(self, clips: torch.Tensor, *, return_feat: bool = False):
        feat = self.encode(clips)
        logits = self.classifier(feat)
        if return_feat:
            return logits, feat
        return logits

    def load_mae_pretrain(self, ckpt_path: str) -> dict:
        ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        state = ck["model"] if isinstance(ck, dict) and "model" in ck else ck
        return self.backbone.load_mae_weights(state)

    def param_groups_llrd(self, base_lr, head_lr, weight_decay, llrd=0.65):
        # Same LLRD logic as M4A but head includes lstm instead of perceiver
        depth = len(self.backbone.spatial_blocks) + len(self.backbone.st_blocks)
        n_layers = depth + 2
        lrs = [base_lr * (llrd ** (n_layers - 1 - i)) for i in range(n_layers)]
        groups: dict = {}

        def add(name, p, layer_idx, lr):
            decay = not (p.ndim == 1 or name.endswith(".bias")
                         or "pos_embed" in name or "cls_token" in name
                         or "temporal_scale" in name)
            key = (layer_idx, decay, lr)
            groups.setdefault(key, []).append(p)

        for n, p in self.backbone.named_parameters(prefix="backbone"):
            if not p.requires_grad:
                continue
            if any(s in n for s in ("patch_embed", "cls_token", "pos_embed")) \
                    and "spatial_blocks" not in n and "st_blocks" not in n:
                add(n, p, 0, lrs[0])
            elif n.startswith("backbone.spatial_blocks."):
                idx = int(n.split(".")[2])
                add(n, p, 1 + idx, lrs[1 + idx])
            elif n.startswith("backbone.st_blocks."):
                idx = int(n.split(".")[2])
                if ".vit_block." in n:
                    add(n, p, 1 + len(self.backbone.spatial_blocks) + idx,
                        lrs[1 + len(self.backbone.spatial_blocks) + idx])
                else:
                    add(n, p, n_layers - 1, head_lr)
            elif n == "backbone.encoder_norm.weight" or n == "backbone.encoder_norm.bias":
                add(n, p, n_layers - 1, lrs[-1])
            else:
                add(n, p, n_layers - 1, head_lr)

        for module_prefix, module in (
            ("head", self.head), ("classifier", self.classifier),
            ("pair_head", self.pair_head),
        ):
            if module is None:
                continue
            for n, p in module.named_parameters(prefix=module_prefix):
                if not p.requires_grad:
                    continue
                add(n, p, n_layers - 1, head_lr)

        out = []
        for (layer_idx, decay, lr), params in groups.items():
            out.append({
                "params": params, "lr": lr,
                "weight_decay": weight_decay if decay else 0.0,
                "_meta": {"layer_idx": layer_idx, "decay": decay},
            })
        return out


class M4EClassifier(nn.Module):
    """m4e = STViTBackbone + RelationalTransformerHead + Linear."""

    def __init__(
        self,
        num_classes: int = 33,
        img_size: int = 224,
        patch_size: int = 16,
        embed_dim: int = 768,
        depth: int = 12,
        num_heads: int = 12,
        num_st_layers: int = 6,
        num_frames: int = 4,
        rel_num_heads: int = 8,
        rel_num_layers: int = 2,
        head_dropout: float = 0.30,
        backbone_drop_path_max: float = 0.30,
        pair_direction: bool = True,
    ):
        super().__init__()
        self.backbone = STViTBackbone(
            img_size=img_size, patch_size=patch_size, embed_dim=embed_dim,
            depth=depth, num_heads=num_heads, num_st_layers=num_st_layers,
            num_frames=num_frames, drop_path_max=backbone_drop_path_max,
        )
        self.head = RelationalTransformerHead(
            embed_dim=embed_dim, num_heads=rel_num_heads,
            num_layers=rel_num_layers, dropout=head_dropout,
            num_frames=num_frames,
        )
        self.classifier = nn.Linear(embed_dim, num_classes)
        nn.init.trunc_normal_(self.classifier.weight, std=0.01)
        nn.init.zeros_(self.classifier.bias)
        self.pair_head: Optional[PairDirectionHead] = (
            PairDirectionHead(embed_dim) if pair_direction else None
        )

    def encode(self, clips: torch.Tensor) -> torch.Tensor:
        tokens = self.backbone(clips)
        return self.head(tokens)

    def forward(self, clips: torch.Tensor, *, return_feat: bool = False):
        feat = self.encode(clips)
        logits = self.classifier(feat)
        if return_feat:
            return logits, feat
        return logits

    def load_mae_pretrain(self, ckpt_path: str) -> dict:
        ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        state = ck["model"] if isinstance(ck, dict) and "model" in ck else ck
        return self.backbone.load_mae_weights(state)

    def param_groups_llrd(self, base_lr, head_lr, weight_decay, llrd=0.65):
        # Same LLRD as M4B/M4C
        depth = len(self.backbone.spatial_blocks) + len(self.backbone.st_blocks)
        n_layers = depth + 2
        lrs = [base_lr * (llrd ** (n_layers - 1 - i)) for i in range(n_layers)]
        groups: dict = {}

        def add(name, p, layer_idx, lr):
            decay = not (p.ndim == 1 or name.endswith(".bias")
                         or "pos_embed" in name or "cls_token" in name)
            key = (layer_idx, decay, lr)
            groups.setdefault(key, []).append(p)

        for n, p in self.backbone.named_parameters(prefix="backbone"):
            if not p.requires_grad:
                continue
            if any(s in n for s in ("patch_embed", "cls_token", "pos_embed")) \
                    and "spatial_blocks" not in n and "st_blocks" not in n:
                add(n, p, 0, lrs[0])
            elif n.startswith("backbone.spatial_blocks."):
                idx = int(n.split(".")[2])
                add(n, p, 1 + idx, lrs[1 + idx])
            elif n.startswith("backbone.st_blocks."):
                idx = int(n.split(".")[2])
                if ".vit_block." in n:
                    add(n, p, 1 + len(self.backbone.spatial_blocks) + idx,
                        lrs[1 + len(self.backbone.spatial_blocks) + idx])
                else:
                    add(n, p, n_layers - 1, head_lr)
            elif n == "backbone.encoder_norm.weight" or n == "backbone.encoder_norm.bias":
                add(n, p, n_layers - 1, lrs[-1])
            else:
                add(n, p, n_layers - 1, head_lr)

        for module_prefix, module in (
            ("head", self.head), ("classifier", self.classifier),
            ("pair_head", self.pair_head),
        ):
            if module is None:
                continue
            for n, p in module.named_parameters(prefix=module_prefix):
                if not p.requires_grad:
                    continue
                add(n, p, n_layers - 1, head_lr)

        out = []
        for (layer_idx, decay, lr), params in groups.items():
            out.append({
                "params": params, "lr": lr,
                "weight_decay": weight_decay if decay else 0.0,
                "_meta": {"layer_idx": layer_idx, "decay": decay},
            })
        return out


class M4CClassifier(nn.Module):
    """m4c = STViTBackbone + HybridHead (Perceiver || BiLSTM) + Linear(2D, 33)."""

    def __init__(
        self,
        num_classes: int = 33,
        img_size: int = 224,
        patch_size: int = 16,
        embed_dim: int = 768,
        depth: int = 12,
        num_heads: int = 12,
        num_st_layers: int = 6,
        num_frames: int = 4,
        num_queries: int = 16,
        num_perceiver_layers: int = 4,
        num_cross_attn: int = 2,
        lstm_hidden: int = 384,
        head_dropout: float = 0.30,
        head_drop_path_max: float = 0.10,
        backbone_drop_path_max: float = 0.30,
        pair_direction: bool = True,
    ):
        super().__init__()
        self.backbone = STViTBackbone(
            img_size=img_size, patch_size=patch_size, embed_dim=embed_dim,
            depth=depth, num_heads=num_heads, num_st_layers=num_st_layers,
            num_frames=num_frames, drop_path_max=backbone_drop_path_max,
        )
        self.head = HybridHead(
            embed_dim=embed_dim, num_queries=num_queries,
            num_perceiver_layers=num_perceiver_layers,
            num_cross_attn=num_cross_attn, head_dropout=head_dropout,
            head_drop_path_max=head_drop_path_max,
            lstm_hidden=lstm_hidden, max_frames=num_frames,
        )
        # Classifier takes 2 * embed_dim
        self.classifier = nn.Linear(self.head.out_dim, num_classes)
        nn.init.trunc_normal_(self.classifier.weight, std=0.01)
        nn.init.zeros_(self.classifier.bias)
        # Pair-direction reads from a smaller feature so we need a projection
        # to make it compatible with PairDirectionHead(embed_dim).
        # Easiest: pair_head takes the mean of (p_feat, l_feat) → embed_dim.
        self.pair_head: Optional[PairDirectionHead] = (
            PairDirectionHead(embed_dim) if pair_direction else None
        )
        self._pair_proj = nn.Linear(2 * embed_dim, embed_dim) if pair_direction else None

    def encode(self, clips: torch.Tensor) -> torch.Tensor:
        tokens = self.backbone(clips)
        return self.head(tokens)  # (B, 2*D)

    def forward(self, clips: torch.Tensor, *, return_feat: bool = False):
        feat = self.encode(clips)  # (B, 2*D)
        logits = self.classifier(feat)
        if return_feat:
            return logits, feat
        return logits

    def pair_logits(self, feat: torch.Tensor) -> torch.Tensor:
        if self.pair_head is None or self._pair_proj is None:
            raise RuntimeError("pair_head disabled")
        return self.pair_head(self._pair_proj(feat))

    def load_mae_pretrain(self, ckpt_path: str) -> dict:
        ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        state = ck["model"] if isinstance(ck, dict) and "model" in ck else ck
        return self.backbone.load_mae_weights(state)

    def param_groups_llrd(self, base_lr, head_lr, weight_decay, llrd=0.65):
        depth = len(self.backbone.spatial_blocks) + len(self.backbone.st_blocks)
        n_layers = depth + 2
        lrs = [base_lr * (llrd ** (n_layers - 1 - i)) for i in range(n_layers)]
        groups: dict = {}

        def add(name, p, layer_idx, lr):
            decay = not (p.ndim == 1 or name.endswith(".bias")
                         or "pos_embed" in name or "cls_token" in name
                         or "temporal_scale" in name or "queries" in name)
            key = (layer_idx, decay, lr)
            groups.setdefault(key, []).append(p)

        for n, p in self.backbone.named_parameters(prefix="backbone"):
            if not p.requires_grad:
                continue
            if any(s in n for s in ("patch_embed", "cls_token", "pos_embed")) \
                    and "spatial_blocks" not in n and "st_blocks" not in n:
                add(n, p, 0, lrs[0])
            elif n.startswith("backbone.spatial_blocks."):
                idx = int(n.split(".")[2])
                add(n, p, 1 + idx, lrs[1 + idx])
            elif n.startswith("backbone.st_blocks."):
                idx = int(n.split(".")[2])
                if ".vit_block." in n:
                    add(n, p, 1 + len(self.backbone.spatial_blocks) + idx,
                        lrs[1 + len(self.backbone.spatial_blocks) + idx])
                else:
                    add(n, p, n_layers - 1, head_lr)
            elif n == "backbone.encoder_norm.weight" or n == "backbone.encoder_norm.bias":
                add(n, p, n_layers - 1, lrs[-1])
            else:
                add(n, p, n_layers - 1, head_lr)

        for module_prefix, module in (
            ("head", self.head), ("classifier", self.classifier),
            ("pair_head", self.pair_head), ("_pair_proj", self._pair_proj),
        ):
            if module is None:
                continue
            for n, p in module.named_parameters(prefix=module_prefix):
                if not p.requires_grad:
                    continue
                add(n, p, n_layers - 1, head_lr)

        out = []
        for (layer_idx, decay, lr), params in groups.items():
            out.append({
                "params": params, "lr": lr,
                "weight_decay": weight_decay if decay else 0.0,
                "_meta": {"layer_idx": layer_idx, "decay": decay},
            })
        return out


# ----------------------------- Smoke test -----------------------------

if __name__ == "__main__":
    torch.manual_seed(0)
    x = torch.randn(2, 4, 3, 224, 224)

    print("--- M4B (LSTM head) ---")
    m4b = M4BClassifier(num_classes=33)
    logits, feat = m4b(x, return_feat=True)
    print(f"logits {logits.shape}  feat {feat.shape}  "
          f"params {sum(p.numel() for p in m4b.parameters() if p.requires_grad)/1e6:.1f}M")
    pd = m4b.pair_head(feat) if m4b.pair_head is not None else None
    print(f"pair_dir {pd.shape if pd is not None else 'n/a'}")
    g = m4b.param_groups_llrd(1.5e-4, 1.5e-4, 0.05)
    print(f"{len(g)} LLRD groups")

    print("\n--- M4C (Hybrid head) ---")
    m4c = M4CClassifier(num_classes=33)
    logits, feat = m4c(x, return_feat=True)
    print(f"logits {logits.shape}  feat {feat.shape}  "
          f"params {sum(p.numel() for p in m4c.parameters() if p.requires_grad)/1e6:.1f}M")
    pd = m4c.pair_logits(feat) if m4c.pair_head is not None else None
    print(f"pair_dir {pd.shape if pd is not None else 'n/a'}")
    g = m4c.param_groups_llrd(1.5e-4, 1.5e-4, 0.05)
    print(f"{len(g)} LLRD groups")
