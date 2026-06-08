"""m5 — VideoMAE-S/16 with tube patches (Family C from TRACK_A_STRONG_RECIPE).

Architecture (Stage 2):
    clip (B, T=4, 3, 224, 224)
      -> 3D tube patch_embed (stride=(2,16,16), kernel=(2,16,16))
         -> (B, 384, 2, 14, 14) -> flatten -> (B, 392, 384)
      -> + 3D sin-cos pos embed (temporal × spatial)
      -> + cls token
      -> ViT-S/16 encoder blocks (12 × 384d, 6 heads)
      -> encoder_norm
      -> AttentiveProbe head:
         * 1 learned query × cross-attn over 393 tokens (cls + 392 tubes)
         * Linear(384, 33)

Stage 1 (MAE pretrain) uses the same `MaskedAutoencoderVideoMAE` class with
random tube masking + decoder for pixel reconstruction.

Key differences vs m4a (ViT-B + Perceiver):
- Tube patches (3D) capture motion natively, no separate temporal blocks needed
- Smaller backbone (ViT-S 22M) — different inductive bias
- AttentiveProbe (1 query) vs Perceiver (16 queries) — different aggregation
- TRUE 3D pretrain via tube reconstruction (vs frame-level MAE in m4a)
"""
from __future__ import annotations

import math
from typing import Optional

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from timm.models.vision_transformer import Block


# ----------------------------- 3D Pos Embeds -----------------------------

def get_3d_sincos_pos_embed(embed_dim: int, t_size: int, grid_size: int) -> torch.Tensor:
    """Return (t_size * grid_size * grid_size, embed_dim) sinusoidal 3D pos embeddings.

    Splits embed_dim into 3 axes (t, h, w). Each axis gets ~embed_dim/3 dims, rounded
    down to even. Any leftover dims (from non-div-by-6) are padded with zeros.
    """
    # Make each axis-dim even (for sin/cos pairing), distribute remainder to t.
    d_t = ((embed_dim // 3) // 2) * 2
    d_h = ((embed_dim // 3) // 2) * 2
    d_w = ((embed_dim // 3) // 2) * 2
    used = d_t + d_h + d_w
    # Pad zeros for remainder if any
    d_pad = embed_dim - used

    t_emb = _get_1d_sincos(d_t, np.arange(t_size, dtype=np.float32)) if d_t > 0 else \
        np.zeros((t_size, 0), dtype=np.float32)
    h_emb = _get_1d_sincos(d_h, np.arange(grid_size, dtype=np.float32)) if d_h > 0 else \
        np.zeros((grid_size, 0), dtype=np.float32)
    w_emb = _get_1d_sincos(d_w, np.arange(grid_size, dtype=np.float32)) if d_w > 0 else \
        np.zeros((grid_size, 0), dtype=np.float32)

    out = np.zeros((t_size, grid_size, grid_size, embed_dim), dtype=np.float32)
    if d_t > 0:
        out[:, :, :, :d_t] = t_emb[:, None, None, :]
    if d_h > 0:
        out[:, :, :, d_t:d_t + d_h] = h_emb[None, :, None, :]
    if d_w > 0:
        out[:, :, :, d_t + d_h:d_t + d_h + d_w] = w_emb[None, None, :, :]
    # Leftover dims stay zero (d_pad)
    return torch.from_numpy(out.reshape(t_size * grid_size * grid_size, embed_dim)).float()


def _get_1d_sincos(embed_dim: int, pos: np.ndarray) -> np.ndarray:
    assert embed_dim % 2 == 0
    omega = np.arange(embed_dim // 2, dtype=np.float32)
    omega /= (embed_dim / 2.0)
    omega = 1.0 / (10000 ** omega)
    out = np.einsum("m,d->md", pos, omega)
    return np.concatenate([np.sin(out), np.cos(out)], axis=1)


# ----------------------------- Tube MAE -----------------------------

class MaskedAutoencoderVideoMAE(nn.Module):
    """VideoMAE with tube patches (2D spatial × tubelet_time temporal)."""

    def __init__(
        self,
        img_size: int = 224,
        patch_size: int = 16,
        tubelet_size: int = 2,
        num_frames: int = 4,
        embed_dim: int = 384,
        depth: int = 12,
        num_heads: int = 6,
        decoder_embed_dim: int = 256,
        decoder_depth: int = 4,
        decoder_num_heads: int = 8,
        mlp_ratio: float = 4.0,
        norm_pix_loss: bool = True,
    ):
        super().__init__()
        self.patch_size = patch_size
        self.tubelet_size = tubelet_size
        self.num_frames = num_frames
        self.norm_pix_loss = norm_pix_loss
        self.grid_size = img_size // patch_size  # 14
        self.t_grid = num_frames // tubelet_size  # 2 for T=4, tubelet=2
        self.num_patches = self.t_grid * self.grid_size * self.grid_size  # 392

        # Encoder
        # 3D conv patch embed (groups consecutive tubelet_size frames per spatial patch)
        self.patch_embed = nn.Conv3d(
            3, embed_dim,
            kernel_size=(tubelet_size, patch_size, patch_size),
            stride=(tubelet_size, patch_size, patch_size),
        )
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
        # Predict pixel values per tube: tubelet_size * patch * patch * 3
        self.decoder_pred = nn.Linear(decoder_embed_dim, tubelet_size * patch_size * patch_size * 3)

        self._init_weights()

    def _init_weights(self):
        pe = get_3d_sincos_pos_embed(self.pos_embed.shape[-1], self.t_grid, self.grid_size)
        with torch.no_grad():
            self.pos_embed[:, 1:, :].copy_(pe.unsqueeze(0))
            dpe = get_3d_sincos_pos_embed(self.decoder_pos_embed.shape[-1], self.t_grid, self.grid_size)
            self.decoder_pos_embed[:, 1:, :].copy_(dpe.unsqueeze(0))
        nn.init.trunc_normal_(self.cls_token, std=0.02)
        nn.init.trunc_normal_(self.mask_token, std=0.02)
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.Conv3d):
                # Flatten the 5D weight for xavier
                w = m.weight.data
                fan_in = w.shape[1] * w.shape[2] * w.shape[3] * w.shape[4]
                fan_out = w.shape[0] * w.shape[2] * w.shape[3] * w.shape[4]
                std = math.sqrt(2.0 / (fan_in + fan_out))
                m.weight.data.normal_(0, std)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.LayerNorm):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)

    def patchify(self, clips: torch.Tensor) -> torch.Tensor:
        """clips: (B, T, 3, H, W). Returns tube targets (B, num_patches, tubelet*p*p*3)."""
        B, T, C, H, W = clips.shape
        p = self.patch_size
        t = self.tubelet_size
        h = H // p
        w = W // p
        T_g = T // t
        # (B, T, C, H, W) -> (B, T_g, t, C, h, p, w, p)
        x = clips.reshape(B, T_g, t, C, h, p, w, p)
        # (B, T_g, h, w, t, C, p, p)
        x = x.permute(0, 1, 4, 6, 2, 3, 5, 7)
        # (B, T_g * h * w, t * C * p * p)
        x = x.reshape(B, T_g * h * w, t * C * p * p)
        # Swap C order: currently (t, C, p, p) want (t, p, p, C) for downstream
        # Actually we just need a consistent representation; keep as-is.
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

    def forward(self, clips: torch.Tensor, mask_ratio: float = 0.75):
        """clips: (B, T, 3, H, W)"""
        B, T = clips.shape[:2]
        # 3D conv expects (B, C, T, H, W)
        x = clips.permute(0, 2, 1, 3, 4)
        x = self.patch_embed(x)  # (B, embed_dim, T/t, h, w)
        x = x.flatten(2).transpose(1, 2)  # (B, num_patches, embed_dim)
        x = x + self.pos_embed[:, 1:, :]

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
        x = self.decoder_pred(x[:, 1:, :])  # (B, num_patches, tubelet*p*p*3)

        target = self.patchify(clips)
        if self.norm_pix_loss:
            mean = target.mean(dim=-1, keepdim=True)
            var = target.var(dim=-1, keepdim=True)
            target = (target - mean) / (var + 1e-6).sqrt()
        loss = ((x - target) ** 2).mean(dim=-1)
        return (loss * mask).sum() / mask.sum().clamp_min(1e-6)


# ----------------------------- Tube Backbone (Stage 2) -----------------------------

class TubeBackbone(nn.Module):
    """VideoMAE-S encoder for Stage 2 finetune (no masking, full tube tokens)."""

    def __init__(
        self,
        img_size: int = 224,
        patch_size: int = 16,
        tubelet_size: int = 2,
        num_frames: int = 4,
        embed_dim: int = 384,
        depth: int = 12,
        num_heads: int = 6,
        mlp_ratio: float = 4.0,
        drop_path_max: float = 0.20,
    ):
        super().__init__()
        self.num_frames = num_frames
        self.embed_dim = embed_dim
        self.grid_size = img_size // patch_size
        self.t_grid = num_frames // tubelet_size
        self.num_patches = self.t_grid * self.grid_size ** 2

        self.patch_embed = nn.Conv3d(
            3, embed_dim,
            kernel_size=(tubelet_size, patch_size, patch_size),
            stride=(tubelet_size, patch_size, patch_size),
        )
        self.cls_token = nn.Parameter(torch.zeros(1, 1, embed_dim))
        self.pos_embed = nn.Parameter(torch.zeros(1, self.num_patches + 1, embed_dim))

        dpr = [x.item() for x in torch.linspace(0, drop_path_max, depth)]
        self.blocks = nn.ModuleList([
            Block(embed_dim, num_heads, mlp_ratio, qkv_bias=True,
                  drop_path=dpr[i], norm_layer=nn.LayerNorm)
            for i in range(depth)
        ])
        self.norm = nn.LayerNorm(embed_dim)

        with torch.no_grad():
            pe = get_3d_sincos_pos_embed(embed_dim, self.t_grid, self.grid_size)
            self.pos_embed[:, 1:, :].copy_(pe.unsqueeze(0))
        nn.init.trunc_normal_(self.cls_token, std=0.02)

    def forward(self, clips: torch.Tensor) -> torch.Tensor:
        """clips: (B, T, 3, H, W). Returns (B, num_patches+1, embed_dim)."""
        x = clips.permute(0, 2, 1, 3, 4)
        x = self.patch_embed(x).flatten(2).transpose(1, 2)
        x = x + self.pos_embed[:, 1:, :]
        cls = (self.cls_token + self.pos_embed[:, :1, :]).expand(x.shape[0], -1, -1)
        x = torch.cat([cls, x], dim=1)
        for blk in self.blocks:
            x = blk(x)
        return self.norm(x)

    def load_mae_weights(self, mae_state: dict) -> dict:
        """Load encoder weights from a MaskedAutoencoderVideoMAE state_dict."""
        own = self.state_dict()
        report = {"loaded": 0, "skipped": 0}
        for k, v in mae_state.items():
            if k.startswith("encoder_blocks."):
                new_k = k.replace("encoder_blocks.", "blocks.")
            elif k.startswith("patch_embed.") or k == "cls_token" or k == "pos_embed":
                new_k = k
            elif k.startswith("encoder_norm."):
                new_k = k.replace("encoder_norm.", "norm.")
            else:
                continue
            if new_k in own and own[new_k].shape == v.shape:
                own[new_k] = v
                report["loaded"] += 1
            else:
                report["skipped"] += 1
        self.load_state_dict(own, strict=True)
        return report


# ----------------------------- AttentiveProbe head -----------------------------

class AttentiveProbe(nn.Module):
    """Single-query cross-attention probe (a la MAE finetune in He et al. 2022).

    Lighter than Perceiver: 1 query, just 1 cross-attn block. Faster, less overfit.
    """

    def __init__(self, embed_dim: int = 384, num_heads: int = 6, mlp_ratio: float = 4.0,
                 dropout: float = 0.30):
        super().__init__()
        self.query = nn.Parameter(torch.zeros(1, 1, embed_dim))
        nn.init.trunc_normal_(self.query, std=0.02)
        self.norm_q = nn.LayerNorm(embed_dim)
        self.norm_kv = nn.LayerNorm(embed_dim)
        self.attn = nn.MultiheadAttention(embed_dim, num_heads, dropout=dropout,
                                          batch_first=True)
        self.norm_mlp = nn.LayerNorm(embed_dim)
        hidden = int(embed_dim * mlp_ratio)
        self.mlp = nn.Sequential(
            nn.Linear(embed_dim, hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, embed_dim),
            nn.Dropout(dropout),
        )
        self.final_norm = nn.LayerNorm(embed_dim)

    def forward(self, tokens: torch.Tensor) -> torch.Tensor:
        """tokens: (B, N, D) — includes cls + all tubes."""
        B = tokens.size(0)
        q = self.query.expand(B, -1, -1).clone()
        q_n = self.norm_q(q)
        kv_n = self.norm_kv(tokens)
        with torch.amp.autocast(device_type=q.device.type, enabled=False):
            a, _ = self.attn(q_n.float(), kv_n.float(), kv_n.float(), need_weights=False)
        a = torch.nan_to_num(a.to(q.dtype), nan=0.0, posinf=0.0, neginf=0.0)
        q = q + a
        q = q + self.mlp(self.norm_mlp(q))
        q = self.final_norm(q)
        return q.squeeze(1)  # (B, D)


# ----------------------------- Full Classifier -----------------------------

class M5PerceiverHead(nn.Module):
    """Same Perceiver head as m4a but operating on m5 tube tokens.

    Input shape: (B, num_patches+1, D) — already includes cls.
    """

    def __init__(self, embed_dim: int = 384, num_queries: int = 16,
                 num_heads: int = 6, num_layers: int = 4,
                 mlp_ratio: float = 4.0, dropout: float = 0.30):
        super().__init__()
        from .mae2d_vitb import CrossAttnBlock
        self.queries = nn.Parameter(torch.zeros(1, num_queries, embed_dim))
        nn.init.trunc_normal_(self.queries, std=0.02)
        self.cross = nn.ModuleList([
            CrossAttnBlock(embed_dim, num_heads, mlp_ratio, dropout,
                           zero_init=(i > 0))
            for i in range(2)  # 2 cross-attn blocks, 2nd zero-init
        ])
        self.self_layers = nn.ModuleList([
            nn.TransformerEncoderLayer(
                d_model=embed_dim, nhead=num_heads,
                dim_feedforward=int(embed_dim * mlp_ratio), dropout=dropout,
                activation="gelu", batch_first=True, norm_first=True,
            )
            for _ in range(num_layers)
        ])
        self.final_norm = nn.LayerNorm(embed_dim)

    def forward(self, tokens: torch.Tensor) -> torch.Tensor:
        # tokens: (B, N+1, D)
        B = tokens.size(0)
        q = self.queries.expand(B, -1, -1).clone()
        for blk in self.cross:
            q = blk(q, tokens)
        for layer in self.self_layers:
            q = layer(q)
        q = self.final_norm(q)
        return q.mean(dim=1)  # (B, D)


class M5LSTMHead(nn.Module):
    """BiLSTM over the temporal axis of tube tokens.

    VideoMAE-S has tube tokens organized as (T_g=2 × H×W=196). We pool
    spatially per tube-time-position to get a 2-step sequence and run LSTM.
    """

    def __init__(self, embed_dim: int = 384, hidden_dim: int = 192,
                 num_layers: int = 1, dropout: float = 0.30,
                 t_grid: int = 2, grid_size: int = 14):
        super().__init__()
        self.t_grid = t_grid
        self.spatial_count = grid_size * grid_size  # 196
        self.lstm = nn.LSTM(
            input_size=embed_dim, hidden_size=hidden_dim,
            num_layers=num_layers, bidirectional=True,
            batch_first=True, dropout=dropout if num_layers > 1 else 0.0,
        )
        out_dim = hidden_dim * 2
        self.dropout = nn.Dropout(dropout)
        self.norm = nn.LayerNorm(out_dim)
        self.proj = nn.Linear(out_dim, embed_dim)

    def forward(self, tokens: torch.Tensor) -> torch.Tensor:
        # tokens: (B, 1+T_g*N, D)  with first token = cls
        B = tokens.size(0)
        cls = tokens[:, :1, :]  # (B, 1, D)
        patches = tokens[:, 1:, :]  # (B, T_g*N, D)
        D = patches.size(-1)
        patches = patches.view(B, self.t_grid, self.spatial_count, D)
        # Mean spatial pool per temporal position
        temporal_seq = patches.mean(dim=2)  # (B, T_g, D)
        # Optionally prepend cls as first token of LSTM input
        seq = torch.cat([cls, temporal_seq], dim=1)  # (B, 1+T_g, D)
        out, _ = self.lstm(seq)
        out = self.dropout(out)
        out = self.norm(out)
        out = self.proj(out)
        return out.mean(dim=1)  # (B, D)


class M5Classifier(nn.Module):
    """VideoMAE-S based classifier with selectable temporal head.

    head_type:
        "attentive" — single-query AttentiveProbe (original)
        "perceiver" — 16-query Perceiver-style head
        "lstm"     — BiLSTM over tube temporal axis
    """

    def __init__(
        self,
        num_classes: int = 33,
        img_size: int = 224,
        patch_size: int = 16,
        tubelet_size: int = 2,
        num_frames: int = 4,
        embed_dim: int = 384,
        depth: int = 12,
        num_heads: int = 6,
        backbone_drop_path_max: float = 0.20,
        head_dropout: float = 0.30,
        head_type: str = "attentive",
        # Perceiver-specific
        num_queries: int = 16,
        num_perceiver_layers: int = 4,
        # LSTM-specific
        lstm_hidden: int = 192,
        # Aux
        pair_direction: bool = True,
    ):
        super().__init__()
        self.backbone = TubeBackbone(
            img_size=img_size, patch_size=patch_size, tubelet_size=tubelet_size,
            num_frames=num_frames, embed_dim=embed_dim, depth=depth,
            num_heads=num_heads, drop_path_max=backbone_drop_path_max,
        )
        self.head_type = head_type
        if head_type == "attentive":
            self.probe = AttentiveProbe(embed_dim=embed_dim, num_heads=num_heads,
                                        dropout=head_dropout)
        elif head_type == "perceiver":
            self.probe = M5PerceiverHead(
                embed_dim=embed_dim, num_queries=num_queries,
                num_heads=num_heads, num_layers=num_perceiver_layers,
                dropout=head_dropout,
            )
        elif head_type == "lstm":
            t_grid = num_frames // tubelet_size
            grid_size = img_size // patch_size
            self.probe = M5LSTMHead(
                embed_dim=embed_dim, hidden_dim=lstm_hidden,
                dropout=head_dropout, t_grid=t_grid, grid_size=grid_size,
            )
        elif head_type == "hybrid":
            # Perceiver || BiLSTM concat → embed_dim feature (sum-projected)
            t_grid = num_frames // tubelet_size
            grid_size = img_size // patch_size
            perc = M5PerceiverHead(
                embed_dim=embed_dim, num_queries=num_queries,
                num_heads=num_heads, num_layers=num_perceiver_layers,
                dropout=head_dropout,
            )
            lstm = M5LSTMHead(
                embed_dim=embed_dim, hidden_dim=lstm_hidden,
                dropout=head_dropout, t_grid=t_grid, grid_size=grid_size,
            )
            proj = nn.Linear(2 * embed_dim, embed_dim)

            class _Hybrid(nn.Module):
                def __init__(self):
                    super().__init__()
                    self.perc = perc
                    self.lstm = lstm
                    self.proj = proj

                def forward(self, tokens):
                    return self.proj(torch.cat([self.perc(tokens), self.lstm(tokens)], dim=-1))

            self.probe = _Hybrid()
        else:
            raise ValueError(f"Unknown head_type: {head_type}")
        self.classifier = nn.Linear(embed_dim, num_classes)
        nn.init.trunc_normal_(self.classifier.weight, std=0.01)
        nn.init.zeros_(self.classifier.bias)
        # Pair direction aux head — binary "is original order" classifier
        if pair_direction:
            from .mae2d_vitb import PairDirectionHead
            self.pair_head: nn.Module | None = PairDirectionHead(embed_dim)
        else:
            self.pair_head = None

    def encode(self, clips: torch.Tensor) -> torch.Tensor:
        tokens = self.backbone(clips)
        return self.probe(tokens)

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


# ----------------------------- Smoke test -----------------------------

if __name__ == "__main__":
    torch.manual_seed(0)
    print("--- MAE smoke ---")
    mae = MaskedAutoencoderVideoMAE()
    x = torch.randn(2, 4, 3, 224, 224)
    loss = mae(x, mask_ratio=0.75)
    print(f"MAE loss: {loss.item():.4f}  params: {sum(p.numel() for p in mae.parameters())/1e6:.1f}M")

    print("--- Classifier smoke ---")
    model = M5Classifier()
    logits = model(x)
    print(f"logits: {logits.shape}  params: {sum(p.numel() for p in model.parameters() if p.requires_grad)/1e6:.1f}M")
