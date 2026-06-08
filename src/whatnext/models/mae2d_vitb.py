"""m4a — ViT-B/16 MAE backbone + TimeSformer-style ST blocks + Perceiver head.

Architecture (Stage 2 — supervised finetune of MAE-pretrained ViT-B):

    clip (B, T=4, 3, 224, 224)
      -> per-frame patch_embed + pos_embed + cls_token   (shared, MAE-init)
      -> first  6 ViT blocks: pure spatial (MAE-init)
      -> last   6 ViT blocks wrapped TimeSformerBlock:
             time-attn (zero-init out_proj) -> spatial vit_block
      -> encoder_norm
      -> (B, T, 1+196, 768) all tokens
      -> PerceiverHead
            temporal sinusoidal pos + learned scale on T axis
            flatten -> (B, 788, 768)
            K=16 learned queries
            cross-attn fp32 (block 1 normal init, block 2 zero-init)
            self-attn tower x 4 (norm_first, GELU, stochastic depth 0->0.1)
            LayerNorm + mean over queries -> (B, 768)
      -> classifier Linear(768, 33) + optional PairDirectionHead (binary)

Stage 1 (MAE-B pretrain, see m4a_pretrain.py) uses the same `MaskedAutoencoderViT`
class with `embed_dim=768, depth=12, num_heads=12, decoder_embed_dim=384,
decoder_depth=4, decoder_num_heads=12`. The classifier loads the encoder weights
(patch_embed, cls_token, pos_embed, blocks, norm) — the decoder is discarded.
"""
from __future__ import annotations

import math
from typing import List, Optional

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from timm.models.vision_transformer import Block


# ----------------------------- Pos embeds -----------------------------

def get_2d_sincos_pos_embed(embed_dim: int, grid_size: int) -> torch.Tensor:
    grid_h = np.arange(grid_size, dtype=np.float32)
    grid_w = np.arange(grid_size, dtype=np.float32)
    grid = np.meshgrid(grid_w, grid_h)
    grid = np.stack(grid, axis=0).reshape(2, 1, grid_size, grid_size)
    h = _get_1d_sincos(embed_dim // 2, grid[0].flatten())
    w = _get_1d_sincos(embed_dim // 2, grid[1].flatten())
    return torch.from_numpy(np.concatenate([h, w], axis=1)).float()


def get_1d_sincos_pos_embed(embed_dim: int, length: int) -> torch.Tensor:
    pos = np.arange(length, dtype=np.float32)
    return torch.from_numpy(_get_1d_sincos(embed_dim, pos)).float()


def _get_1d_sincos(embed_dim: int, pos: np.ndarray) -> np.ndarray:
    assert embed_dim % 2 == 0
    omega = np.arange(embed_dim // 2, dtype=np.float32)
    omega /= (embed_dim / 2.0)
    omega = 1.0 / (10000 ** omega)
    out = np.einsum("m,d->md", pos, omega)
    return np.concatenate([np.sin(out), np.cos(out)], axis=1)


# ----------------------------- MAE (works for ViT-S or ViT-B) -----------------------------

class MaskedAutoencoderViT(nn.Module):
    """MAE generalised to any ViT size (S/B)."""

    def __init__(
        self,
        img_size: int = 224,
        patch_size: int = 16,
        embed_dim: int = 768,
        depth: int = 12,
        num_heads: int = 12,
        decoder_embed_dim: int = 384,
        decoder_depth: int = 4,
        decoder_num_heads: int = 12,
        mlp_ratio: float = 4.0,
        norm_pix_loss: bool = True,
    ):
        super().__init__()
        self.patch_size = patch_size
        self.norm_pix_loss = norm_pix_loss
        self.grid_size = img_size // patch_size
        self.num_patches = self.grid_size ** 2

        # Encoder
        self.patch_embed = nn.Conv2d(3, embed_dim, kernel_size=patch_size, stride=patch_size)
        self.cls_token = nn.Parameter(torch.zeros(1, 1, embed_dim))
        self.pos_embed = nn.Parameter(torch.zeros(1, self.num_patches + 1, embed_dim))
        self.encoder_blocks = nn.ModuleList([
            Block(embed_dim, num_heads, mlp_ratio, qkv_bias=True, norm_layer=nn.LayerNorm)
            for _ in range(depth)
        ])
        self.encoder_norm = nn.LayerNorm(embed_dim)

        # Decoder
        self.decoder_embed = nn.Linear(embed_dim, decoder_embed_dim)
        self.mask_token = nn.Parameter(torch.zeros(1, 1, decoder_embed_dim))
        self.decoder_pos_embed = nn.Parameter(torch.zeros(1, self.num_patches + 1, decoder_embed_dim))
        self.decoder_blocks = nn.ModuleList([
            Block(decoder_embed_dim, decoder_num_heads, mlp_ratio, qkv_bias=True, norm_layer=nn.LayerNorm)
            for _ in range(decoder_depth)
        ])
        self.decoder_norm = nn.LayerNorm(decoder_embed_dim)
        self.decoder_pred = nn.Linear(decoder_embed_dim, patch_size * patch_size * 3)

        self._init_weights()

    def _init_weights(self):
        pe = get_2d_sincos_pos_embed(self.pos_embed.shape[-1], self.grid_size)
        with torch.no_grad():
            self.pos_embed[:, 1:, :].copy_(pe.unsqueeze(0))
            dpe = get_2d_sincos_pos_embed(self.decoder_pos_embed.shape[-1], self.grid_size)
            self.decoder_pos_embed[:, 1:, :].copy_(dpe.unsqueeze(0))
        nn.init.trunc_normal_(self.cls_token, std=0.02)
        nn.init.trunc_normal_(self.mask_token, std=0.02)
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.Conv2d):
                nn.init.xavier_uniform_(m.weight.flatten(1).view_as(m.weight))
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.LayerNorm):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)

    def patchify(self, imgs: torch.Tensor) -> torch.Tensor:
        p = self.patch_size
        h = w = imgs.shape[2] // p
        x = imgs.reshape(imgs.shape[0], 3, h, p, w, p)
        x = x.permute(0, 2, 4, 3, 5, 1).reshape(imgs.shape[0], h * w, p * p * 3)
        return x

    def random_masking(self, x: torch.Tensor, mask_ratio: float):
        N, L, D = x.shape
        len_keep = int(L * (1 - mask_ratio))
        noise = torch.rand(N, L, device=x.device)
        ids_shuffle = torch.argsort(noise, dim=1)
        ids_restore = torch.argsort(ids_shuffle, dim=1)
        ids_keep = ids_shuffle[:, :len_keep]
        x_keep = torch.gather(x, dim=1, index=ids_keep.unsqueeze(-1).expand(-1, -1, D))
        mask = torch.ones(N, L, device=x.device)
        mask[:, :len_keep] = 0
        mask = torch.gather(mask, dim=1, index=ids_restore)
        return x_keep, mask, ids_restore

    def block_masking(self, x: torch.Tensor, mask_ratio: float, block_size: int = 2):
        """Block masking: groups of (block_size x block_size) patches share mask decision."""
        N, L, D = x.shape
        grid = int(L ** 0.5)
        assert grid * grid == L, "block_masking expects square grid"
        nb = grid // block_size
        assert nb * block_size == grid, "grid must be divisible by block_size"
        n_blocks = nb * nb
        len_keep_blocks = int(n_blocks * (1 - mask_ratio))

        # Per-block noise + sort
        block_noise = torch.rand(N, n_blocks, device=x.device)
        block_ids_shuffle = torch.argsort(block_noise, dim=1)
        block_mask = torch.ones(N, n_blocks, device=x.device)
        block_mask[:, :len_keep_blocks] = 0
        block_ids_restore = torch.argsort(block_ids_shuffle, dim=1)
        block_mask = torch.gather(block_mask, dim=1, index=block_ids_restore)
        # Expand block mask to patch mask via spatial replication
        block_mask_2d = block_mask.view(N, nb, nb)
        patch_mask_2d = block_mask_2d.repeat_interleave(block_size, dim=1).repeat_interleave(block_size, dim=2)
        mask = patch_mask_2d.reshape(N, L)

        # Build keep/restore indices
        len_keep = int((1 - mask_ratio) * n_blocks) * (block_size * block_size)
        # Stable argsort so 0s come first
        ids_shuffle = torch.argsort(mask + torch.arange(L, device=x.device) * 1e-9, dim=1)
        ids_restore = torch.argsort(ids_shuffle, dim=1)
        ids_keep = ids_shuffle[:, :len_keep]
        x_keep = torch.gather(x, dim=1, index=ids_keep.unsqueeze(-1).expand(-1, -1, D))
        return x_keep, mask, ids_restore

    def forward(self, imgs: torch.Tensor, mask_ratio: float = 0.75,
                mask_kind: str = "random", block_size: int = 2):
        x = self.patch_embed(imgs).flatten(2).transpose(1, 2) + self.pos_embed[:, 1:, :]
        if mask_kind == "block":
            x, mask, ids_restore = self.block_masking(x, mask_ratio, block_size)
        else:
            x, mask, ids_restore = self.random_masking(x, mask_ratio)
        cls = (self.cls_token + self.pos_embed[:, :1, :]).expand(x.shape[0], -1, -1)
        x = torch.cat([cls, x], dim=1)
        for blk in self.encoder_blocks:
            x = blk(x)
        x = self.encoder_norm(x)

        x = self.decoder_embed(x)
        n_mask = ids_restore.shape[1] - x.shape[1] + 1
        mask_tokens = self.mask_token.expand(x.shape[0], n_mask, -1)
        x_no_cls = torch.cat([x[:, 1:, :], mask_tokens], dim=1)
        x_no_cls = torch.gather(
            x_no_cls, dim=1,
            index=ids_restore.unsqueeze(-1).expand(-1, -1, x_no_cls.shape[-1]),
        )
        x = torch.cat([x[:, :1, :], x_no_cls], dim=1) + self.decoder_pos_embed
        for blk in self.decoder_blocks:
            x = blk(x)
        x = self.decoder_norm(x)
        x = self.decoder_pred(x[:, 1:, :])

        target = self.patchify(imgs)
        if self.norm_pix_loss:
            mean = target.mean(dim=-1, keepdim=True)
            var = target.var(dim=-1, keepdim=True)
            target = (target - mean) / (var + 1e-6).sqrt()
        loss = ((x - target) ** 2).mean(dim=-1)
        return (loss * mask).sum() / mask.sum().clamp_min(1e-6)


# ----------------------------- TimeSformer ST-block -----------------------------

class TimeAttnBlock(nn.Module):
    """Temporal pre-attention with zero-init out_proj.

    Step-0 forward is the identity (out_proj zeros), so wrapping a pretrained
    spatial ViT block adds NO disturbance at training start.
    """

    def __init__(self, dim: int, num_heads: int, qkv_bias: bool = True,
                 drop_path: float = 0.0):
        super().__init__()
        assert dim % num_heads == 0
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.scale = self.head_dim ** -0.5
        self.norm = nn.LayerNorm(dim)
        self.qkv = nn.Linear(dim, dim * 3, bias=qkv_bias)
        self.proj = nn.Linear(dim, dim)
        self.drop_path = drop_path
        # Zero-init the output projection so step-0 contribution is zero.
        nn.init.zeros_(self.proj.weight)
        nn.init.zeros_(self.proj.bias)

    def _droppath(self, x: torch.Tensor) -> torch.Tensor:
        if not self.training or self.drop_path <= 0:
            return x
        keep = 1.0 - self.drop_path
        # (B, ...) shape -> mask on dim 0
        mask = x.new_empty(x.shape[0], 1, 1, 1).bernoulli_(keep)
        return x * mask / keep

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x: (B, T, N1, D) with N1 = 1 (cls) + N (patches)."""
        B, T, N1, D = x.shape
        h = self.norm(x)
        # (B, T, N1, D) -> (B*N1, T, D)
        h = h.permute(0, 2, 1, 3).reshape(B * N1, T, D)
        qkv = self.qkv(h).reshape(B * N1, T, 3, self.num_heads, self.head_dim)
        qkv = qkv.permute(2, 0, 3, 1, 4)  # (3, B*N1, H, T, hd)
        q, k, v = qkv[0], qkv[1], qkv[2]
        attn = (q @ k.transpose(-2, -1)) * self.scale
        attn = attn.softmax(dim=-1)
        out = (attn @ v).transpose(1, 2).reshape(B * N1, T, D)
        out = self.proj(out)
        out = out.reshape(B, N1, T, D).permute(0, 2, 1, 3)
        return x + self._droppath(out)


class STBlock(nn.Module):
    """TimeSformer-style: time-attn (zero-init) then spatial ViT block."""

    def __init__(self, vit_block: Block, dim: int, num_heads: int,
                 drop_path: float = 0.0):
        super().__init__()
        self.time_attn = TimeAttnBlock(dim, num_heads, drop_path=drop_path)
        self.vit_block = vit_block

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, T, N1, D)
        x = self.time_attn(x)
        B, T, N1, D = x.shape
        x = x.reshape(B * T, N1, D)
        x = self.vit_block(x)
        return x.reshape(B, T, N1, D)


# ----------------------------- Backbone -----------------------------

class STViTBackbone(nn.Module):
    """ViT-B encoder with last `num_st_layers` blocks wrapped as STBlock."""

    def __init__(
        self,
        img_size: int = 224,
        patch_size: int = 16,
        embed_dim: int = 768,
        depth: int = 12,
        num_heads: int = 12,
        num_st_layers: int = 6,
        num_frames: int = 4,
        mlp_ratio: float = 4.0,
        drop_path_max: float = 0.30,
    ):
        super().__init__()
        self.num_frames = num_frames
        self.embed_dim = embed_dim
        self.num_patches = (img_size // patch_size) ** 2
        self.grid_size = img_size // patch_size

        self.patch_embed = nn.Conv2d(3, embed_dim, kernel_size=patch_size, stride=patch_size)
        self.cls_token = nn.Parameter(torch.zeros(1, 1, embed_dim))
        self.pos_embed = nn.Parameter(torch.zeros(1, self.num_patches + 1, embed_dim))

        # Linear drop_path schedule across the depth
        dpr = [x.item() for x in torch.linspace(0, drop_path_max, depth)]
        raw_blocks: List[Block] = []
        for i in range(depth):
            raw_blocks.append(
                Block(embed_dim, num_heads, mlp_ratio, qkv_bias=True,
                      drop_path=dpr[i], norm_layer=nn.LayerNorm)
            )
        # First (depth - num_st_layers) blocks are pure spatial. Last
        # num_st_layers wrapped with TimeAttn.
        n_spatial = depth - num_st_layers
        self.spatial_blocks = nn.ModuleList(raw_blocks[:n_spatial])
        st_blocks = []
        for i in range(num_st_layers):
            st_blocks.append(
                STBlock(raw_blocks[n_spatial + i], embed_dim, num_heads,
                        drop_path=dpr[n_spatial + i])
            )
        self.st_blocks = nn.ModuleList(st_blocks)
        self.encoder_norm = nn.LayerNorm(embed_dim)

        with torch.no_grad():
            pe = get_2d_sincos_pos_embed(embed_dim, self.grid_size)
            self.pos_embed[:, 1:, :].copy_(pe.unsqueeze(0))
        nn.init.trunc_normal_(self.cls_token, std=0.02)

    def forward(self, clips: torch.Tensor) -> torch.Tensor:
        """clips: (B, T, 3, H, W). Returns (B, T, N1, D)."""
        B, T = clips.shape[:2]
        x = clips.reshape(B * T, *clips.shape[2:])
        x = self.patch_embed(x).flatten(2).transpose(1, 2)
        x = x + self.pos_embed[:, 1:, :]
        cls = (self.cls_token + self.pos_embed[:, :1, :]).expand(x.shape[0], -1, -1)
        x = torch.cat([cls, x], dim=1)  # (B*T, N1, D)
        for blk in self.spatial_blocks:
            x = blk(x)
        # Reshape for ST blocks
        N1, D = x.shape[1], x.shape[2]
        x = x.reshape(B, T, N1, D)
        for blk in self.st_blocks:
            x = blk(x)
        # Final norm per-frame
        x = self.encoder_norm(x)
        return x  # (B, T, N1, D)

    def load_mae_weights(self, mae_state: dict) -> dict:
        """Load encoder weights from a `MaskedAutoencoderViT.state_dict()`."""
        # Map MAE keys to STViTBackbone keys.
        # patch_embed, cls_token, pos_embed, encoder_norm -> same names
        # encoder_blocks.{i} (i in [0, depth)) -> spatial_blocks.{i} for i < n_spatial,
        #                                          st_blocks.{i - n_spatial}.vit_block for i >= n_spatial
        n_spatial = len(self.spatial_blocks)
        own = self.state_dict()
        new = {}
        for k, v in mae_state.items():
            if k.startswith("encoder_blocks."):
                idx = int(k.split(".")[1])
                rest = ".".join(k.split(".")[2:])
                if idx < n_spatial:
                    new[f"spatial_blocks.{idx}.{rest}"] = v
                else:
                    new[f"st_blocks.{idx - n_spatial}.vit_block.{rest}"] = v
            elif k.startswith(("patch_embed.", "cls_token", "pos_embed", "encoder_norm.")):
                new[k] = v
            # decoder.* and mask_token are discarded
        report = {"loaded": 0, "skipped": 0}
        for k, v in new.items():
            if k in own and own[k].shape == v.shape:
                own[k] = v
                report["loaded"] += 1
            else:
                report["skipped"] += 1
        self.load_state_dict(own, strict=True)
        return report


# ----------------------------- Perceiver Head -----------------------------

class CrossAttnBlock(nn.Module):
    """Cross-attention block (pre-norm). fp32 softmax for stability."""

    def __init__(self, dim: int, num_heads: int, mlp_ratio: float = 4.0,
                 dropout: float = 0.0, zero_init: bool = False):
        super().__init__()
        self.norm_q = nn.LayerNorm(dim)
        self.norm_kv = nn.LayerNorm(dim)
        self.attn = nn.MultiheadAttention(dim, num_heads, dropout=dropout,
                                          batch_first=True)
        self.norm_mlp = nn.LayerNorm(dim)
        mlp_hidden = int(dim * mlp_ratio)
        self.mlp = nn.Sequential(
            nn.Linear(dim, mlp_hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(mlp_hidden, dim),
            nn.Dropout(dropout),
        )
        if zero_init:
            nn.init.zeros_(self.attn.out_proj.weight)
            nn.init.zeros_(self.attn.out_proj.bias)
            nn.init.zeros_(self.mlp[-2].weight)
            nn.init.zeros_(self.mlp[-2].bias)

    def forward(self, q: torch.Tensor, kv: torch.Tensor) -> torch.Tensor:
        q_n = self.norm_q(q)
        kv_n = self.norm_kv(kv)
        # fp32 softmax: cross-attention on 788 KV in fp16 is known to NaN.
        with torch.amp.autocast(device_type=q.device.type, enabled=False):
            a, _ = self.attn(q_n.float(), kv_n.float(), kv_n.float(),
                             need_weights=False)
        a = torch.nan_to_num(a.to(q.dtype), nan=0.0, posinf=0.0, neginf=0.0)
        q = q + a
        q = q + self.mlp(self.norm_mlp(q))
        return q


class PerceiverHead(nn.Module):
    """Temporal pos + cross-attn(s) + self-attn tower + mean pool of queries."""

    def __init__(
        self,
        embed_dim: int = 768,
        num_queries: int = 16,
        num_heads: int = 12,
        num_self_layers: int = 4,
        num_cross_attn: int = 2,
        mlp_ratio: float = 4.0,
        dropout: float = 0.30,
        max_frames: int = 4,
        drop_path_max: float = 0.10,
    ):
        super().__init__()
        self.num_queries = num_queries
        self.embed_dim = embed_dim
        self.max_frames = max_frames

        # Temporal pos: sinusoidal fixed + learnable scale.
        tpe = get_1d_sincos_pos_embed(embed_dim, max_frames)  # (T, D)
        self.register_buffer("temporal_pos", tpe.unsqueeze(0), persistent=False)
        self.temporal_scale = nn.Parameter(torch.tensor(1.0))

        # Queries
        self.queries = nn.Parameter(torch.zeros(1, num_queries, embed_dim))
        nn.init.trunc_normal_(self.queries, std=0.02)

        # Cross-attn (first plain init, subsequent ones zero-init)
        self.cross_blocks = nn.ModuleList([
            CrossAttnBlock(embed_dim, num_heads, mlp_ratio, dropout,
                           zero_init=(i > 0))
            for i in range(num_cross_attn)
        ])

        # Self-attn tower (per-layer so we can apply stochastic depth)
        self.self_layers = nn.ModuleList([
            nn.TransformerEncoderLayer(
                d_model=embed_dim, nhead=num_heads,
                dim_feedforward=int(embed_dim * mlp_ratio), dropout=dropout,
                activation="gelu", batch_first=True, norm_first=True,
            )
            for _ in range(num_self_layers)
        ])
        # drop_path schedule for self-attn tower
        self.self_dropp = [x.item() for x in torch.linspace(0, drop_path_max, num_self_layers)]

        self.final_norm = nn.LayerNorm(embed_dim)

    def _stoch_depth(self, residual: torch.Tensor, p: float) -> torch.Tensor:
        if not self.training or p <= 0.0:
            return residual
        keep = 1.0 - p
        mask = residual.new_empty(residual.shape[0], 1, 1).bernoulli_(keep) / keep
        return residual * mask

    def forward(self, tokens: torch.Tensor) -> torch.Tensor:
        """tokens: (B, T, N1, D). Returns pooled features (B, D)."""
        B, T, N1, D = tokens.shape
        assert T <= self.max_frames, f"got T={T} > max_frames={self.max_frames}"
        # Add temporal pos (broadcast over N1)
        tpe = self.temporal_scale * self.temporal_pos[:, :T]  # (1, T, D)
        x = tokens + tpe.unsqueeze(2)  # (B, T, N1, D)
        kv = x.reshape(B, T * N1, D)

        # Cross-attn: queries -> KV
        q = self.queries.expand(B, -1, -1).clone()
        for blk in self.cross_blocks:
            q = blk(q, kv)

        # Self-attn tower with stochastic depth on the WHOLE layer (residual replace).
        for i, layer in enumerate(self.self_layers):
            out = layer(q)
            # Add stochastic-depth-style randomization on the difference.
            delta = out - q
            q = q + self._stoch_depth(delta, self.self_dropp[i])

        q = self.final_norm(q)
        return q.mean(dim=1)  # mean over queries -> (B, D)


# ----------------------------- Pair Direction Aux Head -----------------------------

class PairDirectionHead(nn.Module):
    """Binary head: predicts whether a clip is in original temporal order (1)
    or time-reversed (0). Reads the pooled feature from PerceiverHead.
    """

    def __init__(self, embed_dim: int = 768, hidden_dim: int = 768,
                 dropout: float = 0.1):
        super().__init__()
        self.net = nn.Sequential(
            nn.LayerNorm(embed_dim),
            nn.Linear(embed_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, 1),
        )

    def forward(self, feat: torch.Tensor) -> torch.Tensor:
        return self.net(feat).squeeze(-1)  # (B,)


# ----------------------------- Full Classifier -----------------------------

class M4AClassifier(nn.Module):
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
        # Perceiver
        num_queries: int = 16,
        num_perceiver_layers: int = 4,
        num_cross_attn: int = 2,
        head_dropout: float = 0.30,
        head_drop_path_max: float = 0.10,
        # Backbone reg
        backbone_drop_path_max: float = 0.30,
        # Aux
        pair_direction: bool = True,
    ):
        super().__init__()
        self.backbone = STViTBackbone(
            img_size=img_size, patch_size=patch_size, embed_dim=embed_dim,
            depth=depth, num_heads=num_heads, num_st_layers=num_st_layers,
            num_frames=num_frames, drop_path_max=backbone_drop_path_max,
        )
        self.head = PerceiverHead(
            embed_dim=embed_dim, num_queries=num_queries, num_heads=num_heads,
            num_self_layers=num_perceiver_layers, num_cross_attn=num_cross_attn,
            dropout=head_dropout, drop_path_max=head_drop_path_max,
            max_frames=num_frames,
        )
        self.classifier = nn.Linear(embed_dim, num_classes)
        nn.init.trunc_normal_(self.classifier.weight, std=0.01)
        nn.init.zeros_(self.classifier.bias)
        self.pair_head: Optional[PairDirectionHead] = (
            PairDirectionHead(embed_dim) if pair_direction else None
        )

    def encode(self, clips: torch.Tensor) -> torch.Tensor:
        tokens = self.backbone(clips)
        return self.head(tokens)  # (B, D)

    def forward(self, clips: torch.Tensor, *, return_feat: bool = False):
        feat = self.encode(clips)
        logits = self.classifier(feat)
        if return_feat:
            return logits, feat
        return logits

    def load_mae_pretrain(self, ckpt_path: str) -> dict:
        """Load MAE encoder weights into the backbone."""
        ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        state = ck["model"] if isinstance(ck, dict) and "model" in ck else ck
        return self.backbone.load_mae_weights(state)

    # ---- Layer-wise lr decay groups (LLRD 0.65 ViT-B) ----
    def param_groups_llrd(
        self,
        base_lr: float,
        head_lr: float,
        weight_decay: float,
        llrd: float = 0.65,
    ) -> list:
        """Build param groups with layer-wise lr decay on the backbone and a
        higher lr on st_blocks / head / classifier.

        Depth layout (12 ViT blocks total, last 6 wrapped):
            0:   patch_embed + cls_token + pos_embed
            1..6: spatial_blocks[0..5]
            7..12: st_blocks[0..5] (vit_block part keeps LLRD; time_attn is "new")
            13: encoder_norm + everything new
        """
        depth = len(self.backbone.spatial_blocks) + len(self.backbone.st_blocks)
        n_layers = depth + 2  # +2 for embed (layer 0) and final (last)
        lrs = [base_lr * (llrd ** (n_layers - 1 - i)) for i in range(n_layers)]

        groups: dict = {}

        def add(name: str, p: nn.Parameter, layer_idx: int, lr: float):
            decay = not (p.ndim == 1 or name.endswith(".bias")
                         or "pos_embed" in name or "cls_token" in name
                         or "temporal_scale" in name or "queries" in name)
            key = (layer_idx, decay, lr)
            groups.setdefault(key, []).append(p)

        # Embed layer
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
                # vit_block part: layer 7..12, time_attn part: "new" (head_lr)
                if ".vit_block." in n:
                    add(n, p, 1 + len(self.backbone.spatial_blocks) + idx,
                        lrs[1 + len(self.backbone.spatial_blocks) + idx])
                else:  # time_attn — new module, treat as head
                    add(n, p, n_layers - 1, head_lr)
            elif n == "backbone.encoder_norm.weight" or n == "backbone.encoder_norm.bias":
                add(n, p, n_layers - 1, lrs[-1])
            else:
                add(n, p, n_layers - 1, head_lr)

        # PerceiverHead, classifier, pair_head — all "new"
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
                "params": params,
                "lr": lr,
                "weight_decay": weight_decay if decay else 0.0,
                "_meta": {"layer_idx": layer_idx, "decay": decay},
            })
        return out


# ----------------------------- Smoke test -----------------------------

if __name__ == "__main__":
    torch.manual_seed(0)
    model = M4AClassifier(num_classes=33, num_st_layers=6, num_cross_attn=2)
    x = torch.randn(2, 4, 3, 224, 224)
    logits, feat = model(x, return_feat=True)
    print("logits:", logits.shape, "feat:", feat.shape)
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad) / 1e6
    print(f"trainable params: {n_params:.1f}M")
    if model.pair_head is not None:
        pd = model.pair_head(feat)
        print("pair_dir:", pd.shape)
    groups = model.param_groups_llrd(base_lr=1.5e-4, head_lr=1.5e-4 * 5,
                                     weight_decay=0.05, llrd=0.65)
    print(f"{len(groups)} param groups (LLRD)")
