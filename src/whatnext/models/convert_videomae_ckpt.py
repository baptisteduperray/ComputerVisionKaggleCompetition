"""Convert our iBOT-pretrained VideoMAE-B checkpoint (encoder.* keys) to the m5 format.

Source keys (PyTorch MultiheadAttention):
    encoder.pos_embed                          [1, 784, 768]   (no cls)
    encoder.patch_embed.proj.{weight,bias}     Conv3d k=(1,16,16) tubelet=1
    encoder.blocks.{i}.norm{1,2}.{weight,bias}
    encoder.blocks.{i}.attn.in_proj_weight     [2304, 768]   (q,k,v concat rows)
    encoder.blocks.{i}.attn.in_proj_bias       [2304]
    encoder.blocks.{i}.attn.out_proj.{weight,bias}
    encoder.blocks.{i}.mlp.fc{1,2}.{weight,bias}
    encoder.norm.{weight,bias}
    classifier.{weight,bias}                    (drop)

Our m5 MaskedAutoencoderVideoMAE state_dict (timm-style):
    pos_embed                          [1, 785, 768]   (785 = 784 + cls)
    cls_token                          [1, 1, 768]
    patch_embed.{weight,bias}          (Conv3d, no .proj)
    encoder_blocks.{i}.norm{1,2}.{weight,bias}
    encoder_blocks.{i}.attn.qkv.{weight,bias}     == source's in_proj_{weight,bias}
    encoder_blocks.{i}.attn.proj.{weight,bias}    == source's out_proj.{weight,bias}
    encoder_blocks.{i}.mlp.fc{1,2}.{weight,bias}
    encoder_norm.{weight,bias}

CLI: python -m whatnext.models.convert_videomae_ckpt \
        --src ckpts/videomae_vitb_ibot_ssl.pt \
        --dst ckpts/videomae_b_converted.pt
"""
from __future__ import annotations

from pathlib import Path
import torch

import argparse
ROOT = Path(__file__).resolve().parent.parent.parent.parent
SRC_DEFAULT = ROOT / "ckpts" / "videomae_vitb_ibot_ssl.pt"
DST_DEFAULT = ROOT / "ckpts" / "videomae_b_converted.pt"


def convert(src_state):
    """Return ours-format state_dict + report."""
    out = {}
    skipped = []

    for k, v in src_state.items():
        new_k = None
        if k == "encoder.pos_embed":
            # source has no cls; we have cls. Prepend zero pos for cls slot.
            cls_pos = torch.zeros(1, 1, v.shape[-1], dtype=v.dtype)
            v = torch.cat([cls_pos, v], dim=1)   # [1, 1+784, 768] = [1, 785, 768]
            new_k = "pos_embed"
        elif k == "encoder.patch_embed.proj.weight":
            new_k = "patch_embed.weight"
        elif k == "encoder.patch_embed.proj.bias":
            new_k = "patch_embed.bias"
        elif k == "encoder.norm.weight":
            new_k = "encoder_norm.weight"
        elif k == "encoder.norm.bias":
            new_k = "encoder_norm.bias"
        elif k.startswith("encoder.blocks."):
            # encoder.blocks.{i}.* -> encoder_blocks.{i}.*
            tail = k[len("encoder.blocks."):]
            if "attn.in_proj_weight" in tail:
                tail = tail.replace("attn.in_proj_weight", "attn.qkv.weight")
            elif "attn.in_proj_bias" in tail:
                tail = tail.replace("attn.in_proj_bias", "attn.qkv.bias")
            elif "attn.out_proj.weight" in tail:
                tail = tail.replace("attn.out_proj.weight", "attn.proj.weight")
            elif "attn.out_proj.bias" in tail:
                tail = tail.replace("attn.out_proj.bias", "attn.proj.bias")
            new_k = f"encoder_blocks.{tail}"
        elif k.startswith("classifier."):
            # Skip classifier (our finetune builds its own head)
            skipped.append(k)
            continue
        else:
            skipped.append(k)
            continue

        out[new_k] = v

    # Add fresh cls_token (zeros - will learn quickly during finetune)
    embed_dim = out["patch_embed.weight"].shape[0]
    out["cls_token"] = torch.zeros(1, 1, embed_dim)

    return out, skipped


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", type=Path, default=SRC_DEFAULT)
    ap.add_argument("--dst", type=Path, default=DST_DEFAULT)
    args = ap.parse_args()
    SRC = args.src
    DST = args.dst
    print(f"Loading source ckpt: {SRC}")
    ck = torch.load(SRC, map_location="cpu", weights_only=False)
    # ssl100 uses 'model_state_dict', ssl400 uses 'trunk_state_dict'
    state_key = "model_state_dict" if "model_state_dict" in ck else "trunk_state_dict"
    src_state = ck[state_key]
    print(f"  src keys = {len(src_state)}  (from key: {state_key})")

    out_state, skipped = convert(src_state)
    print(f"  out keys = {len(out_state)}  skipped = {len(skipped)}")

    if skipped:
        print("  skipped keys:")
        for k in skipped[:10]:
            print(f"    {k}")
        if len(skipped) > 10:
            print(f"    ... +{len(skipped) - 10} more")

    # Sanity: check pos_embed shape
    pe = out_state.get("pos_embed")
    pat = out_state.get("patch_embed.weight")
    print(f"  pos_embed shape: {list(pe.shape) if pe is not None else None}")
    print(f"  patch_embed.weight shape: {list(pat.shape) if pat is not None else None}")
    print(f"  cls_token shape: {list(out_state['cls_token'].shape)}")

    # Save in m5_pretrain.py format: {'model': state_dict, 'args': ...}
    args_stub = {
        "embed_dim": 768,
        "depth": 12,
        "num_heads": 12,
        "tubelet_size": 1,
        "source": "videomae_vitb_attnprobe_ssl100_f4_val90holdout",
    }
    save = {"model": out_state, "args": args_stub, "epoch": -1, "loss": -1.0}
    DST.parent.mkdir(parents=True, exist_ok=True)
    torch.save(save, DST)
    print(f"\nWROTE: {DST}")


if __name__ == "__main__":
    main()
