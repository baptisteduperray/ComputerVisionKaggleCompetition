"""Sidecar / twin assembly: add NEW arch members (c85/c87/c88) to the c84 ensemble.

NO-LEAK INVARIANT
-----------------
The 6745 val clips are excluded from the FULL-DATA twin training set. Stacker
weights (per-member temperature + simplex k-fold CV) are fit ONLY on the
TRAIN-ONLY sidecar out-of-sample (OOS) val probabilities. Those frozen weights
are then applied to the FULL-DATA twin TEST probabilities. The val clips are
re-injected into the test prediction path exclusively through the leak-free
twin test bags, so no val clip ever contributes to the weights that score it.

Strategy:
  - Existing archs (c67e, c67a, c64a, etc): kept as-is from c84 framework
  - NEW arch members added:
    * DaViT (c87a2 sidecar val OOS + c85c full-data test bag)
    * CAFormer-S18 (c87b sidecar val + c85d full-data test bag)
    * FocalNet (c87c sidecar val + c85e full-data test bag)
    * EffFormer-L+transformer head (c85a -- uses original c67e val OOS as PROXY for fitting)
    * EffFormer-L+tconv head (c85b -- uses original c67e val OOS as proxy)
    * EdgeNeXt-base (c88a sidecar)
    * RepViT-M1.0 (c88b)
    * PoolFormer-S24 (c88c)
    * ConvFormer-S18 (c88d)
    * EffFormer-V2-S2 (c88e)
    * CrossViT-15 (c88f)
    * FastViT-SA24 (c88g)
    * SwinV2-tiny (c88h)

Example:
  python -m whatnext.ensemble.sidecar --out-csv submissions/c89_track_a.csv
"""
from __future__ import annotations
import argparse, csv
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F

CACHE_DIR = Path("cache")
SUBM_DIR = Path("submissions")


# --- inlined from c79_track_a_megaboost.py (canonical megaboost helpers) ---
TRACK_A_POOL = [
    "c67e_effformer_l_strongaug", "c67a_nextvit_s_v2", "c67d_effformerv2_s1",
    "c67c_mobilevitv2", "c64a_effformerv2_l", "c64b_maxvit_small", "c64c_poolformer_s24",
    "c62a_effformerv2_long", "c62b_davit_tiny", "c62c_tinyvit21m_v2",
    "c59a_maxvit_seed7", "c59b_maxvit_seed99", "c59c_coatnet1", "c59d_effformerv2",
    "c56a_maxvit_tiny", "c56b_coatnet0",
    "c54a_effv2s_patched", "c54b_effb0_patched", "c54c_effb0_seed7_patched",
    "c54d_effv2s_modaug_patched", "c54e_r2plus1d_patched", "c54f_mc3_patched", "c54g_s3d_patched",
    "c41b_v2_patched", "c41b_effnetv2s_pseudo_c40", "c41c_regnety_008", "c41d_convnext_pico",
    "c11_effnetv2s_scratch_lstm", "c11_effnetv2s_scratch_lstm_msavg",
    "c11_effnetv2s_scratch_lstm_msavg2", "c11_effnetv2s_scratch_lstm_ms192",
    "c11_effnetv2s_scratch_lstm_ms224", "c11_effnetv2s_scratch_lstm_ms256",
    "c28_effnetv2s_pseudo", "c29_effnetv2m_scratch_lstm", "c30_effnetv2s_modaug",
    "c32_convnext_tiny_pseudo", "c39_effb0", "c39_r2plus1d_18", "c39_mc3_18", "c39_s3d",
    "c15_flow_cnn_scratch_cd9dd0dd5933", "c35bis_efficientformer_v2_kaug",
    "c9_convnext_tiny_scratch_lstm", "c9_effnet_b0_scratch_lstm",
]

FALLBACK_TEST = {"video_73015": 18}


def load_cache_val_test(stem):
    fv = CACHE_DIR / f"{stem}_val.pt"
    ft = CACHE_DIR / f"{stem}_test.pt"
    if not (fv.exists() and ft.exists()): return None, None
    dv = torch.load(fv, map_location="cpu", weights_only=False)
    dt = torch.load(ft, map_location="cpu", weights_only=False)
    pv, pt = dv["probs"].float(), dt["probs"].float()
    bad_v = torch.isnan(pv).any(dim=1) | torch.isinf(pv).any(dim=1)
    bad_t = torch.isnan(pt).any(dim=1) | torch.isinf(pt).any(dim=1)
    if bad_v.any(): pv[bad_v] = 1.0 / pv.shape[1]
    if bad_t.any(): pt[bad_t] = 1.0 / pt.shape[1]
    return pv, pt


def load_test_path(path):
    if not path.exists(): return None
    d = torch.load(path, map_location="cpu", weights_only=False)
    p = d["probs"].float()
    bad = torch.isnan(p).any(dim=1) | torch.isinf(p).any(dim=1)
    if bad.any(): p[bad] = 1.0 / p.shape[1]
    return p


def fit_temperature(probs, labels, iters=200, lr=0.05):
    log_p = probs.clamp_min(1e-12).log()
    log_T = torch.zeros(1, requires_grad=True)
    opt = torch.optim.Adam([log_T], lr=lr)
    best, best_T = float("inf"), 1.0
    for _ in range(iters):
        T = torch.exp(log_T).clamp(min=0.05, max=20.0)
        scaled = F.softmax(log_p / T, dim=-1)
        loss = F.nll_loss(scaled.clamp_min(1e-12).log(), labels)
        opt.zero_grad(); loss.backward(); opt.step()
        cur = loss.item()
        if cur < best: best, best_T = cur, float(torch.exp(log_T).item())
    return best_T


def apply_T(probs, T):
    return F.softmax(probs.clamp_min(1e-12).log() / T, dim=-1)


def stratified_kfold(labels, k=5, seed=42):
    rng = np.random.default_rng(seed)
    folds = [[] for _ in range(k)]
    for c in labels.unique().tolist():
        idx = (labels == c).nonzero(as_tuple=True)[0].numpy()
        rng.shuffle(idx)
        for i, e in enumerate(idx):
            folds[i % k].append(int(e))
    return [np.array(sorted(f), dtype=np.int64) for f in folds]


# --- inlined from c80_track_a_stacker.py ---
def get_c79_bag_map(include_c78d=False):
    """Return same bag map as c79."""
    bag_stems = {
        "c67e_effformer_l_strongaug": [
            "c71a_c67e_s42", "c71b_c67e_s7", "c71c_c67e_s13",
            "c71a3_c67e_s42_warm", "c71b3_c67e_s7_warm", "c71c3_c67e_s13_warm",
        ],
        "c67a_nextvit_s_v2":   ["c71d3_c67a_s42_warm", "c71e3_c67a_s7_warm"],
        "c64a_effformerv2_l":  ["c71f3_c64a_s42_warm", "c71g3_c64a_s7_warm"],
        "c59a_maxvit_seed7":   ["c71h3_c59a_s7_warm"],
        "c59b_maxvit_seed99":  ["c71i3_c59b_s99_warm"],
        "c67c_mobilevitv2":    ["c71j3_c67c_s42_warm"],
    }
    extra = {
        "c67e_effformer_l_strongaug": [
            CACHE_DIR / "c71_swa_c67e_test.pt",
            CACHE_DIR / "c71_swa_c67e_warm_test.pt",
            CACHE_DIR / "c71_swa_c67e_test_5crop.pt",
            CACHE_DIR / "c71_swa_c67e_warm_test_5crop.pt",
            CACHE_DIR / "c71a3_c67e_s42_warm_test_5crop.pt",
            CACHE_DIR / "c71b3_c67e_s7_warm_test_5crop.pt",
            CACHE_DIR / "c71c3_c67e_s13_warm_test_5crop.pt",
            CACHE_DIR / "c78a_c67e_s28_init_a_test.pt",
            CACHE_DIR / "c78a_c67e_s28_init_a_test_5crop.pt",
            CACHE_DIR / "c78b_c67e_s37_init_b_test.pt",
            CACHE_DIR / "c78b_c67e_s37_init_b_test_5crop.pt",
            CACHE_DIR / "c78c_c67e_s41_init_c_test.pt",
            CACHE_DIR / "c78c_c67e_s41_init_c_test_5crop.pt",
            CACHE_DIR / "c78e_c67e_s67_init_a3_test.pt",
            CACHE_DIR / "c78e_c67e_s67_init_a3_test_5crop.pt",
            CACHE_DIR / "c78f_c67e_s71_init_b3_test.pt",
            CACHE_DIR / "c78f_c67e_s71_init_b3_test_5crop.pt",
            CACHE_DIR / "c78g_c67e_s79_init_c3_test.pt",
            CACHE_DIR / "c78g_c67e_s79_init_c3_test_5crop.pt",
        ],
        "c67a_nextvit_s_v2": [
            CACHE_DIR / "c71d3_c67a_s42_warm_test_5crop.pt",
            CACHE_DIR / "c71e3_c67a_s7_warm_test_5crop.pt",
            CACHE_DIR / "c78h_c67a_s47_init_e_test.pt",
            CACHE_DIR / "c78h_c67a_s47_init_e_test_5crop.pt",
            CACHE_DIR / "c78i_c67a_s53_init_e_bak_test.pt",
            CACHE_DIR / "c78i_c67a_s53_init_e_bak_test_5crop.pt",
        ],
        "c64a_effformerv2_l": [
            CACHE_DIR / "c71g3_c64a_s7_warm_test_5crop.pt",
            CACHE_DIR / "c71f3_c64a_s42_warm_test_5crop.pt",
        ],
        "c59a_maxvit_seed7": [
            CACHE_DIR / "c71h3_c59a_s7_warm_test_5crop.pt",
            CACHE_DIR / "c78j_c59a_s47_init_h3_test.pt",
            CACHE_DIR / "c78j_c59a_s47_init_h3_test_5crop.pt",
        ],
        "c59b_maxvit_seed99": [
            CACHE_DIR / "c71i3_c59b_s99_warm_test_5crop.pt",
        ],
        "c67c_mobilevitv2": [
            CACHE_DIR / "c71j3_c67c_s42_warm_test_5crop.pt",
        ],
    }
    if include_c78d:
        extra["c67e_effformer_l_strongaug"].extend([
            CACHE_DIR / "c78d_c67e_s53_init_swa_test.pt",
            CACHE_DIR / "c78d_c67e_s53_init_swa_test_5crop.pt",
        ])
    return bag_stems, extra


def fit_simplex(probs_list, labels, iters=3000, lr=0.1, seed=0):
    K = len(probs_list)
    torch.manual_seed(seed)
    stack = torch.stack(probs_list, dim=0)
    w_logits = (torch.randn(K) * 0.01).detach().requires_grad_(True)
    opt = torch.optim.Adam([w_logits], lr=lr)
    best_loss = float("inf"); best_w = F.softmax(w_logits.detach(), dim=0).clone()
    for _ in range(iters):
        w = F.softmax(w_logits, dim=0)
        ens = (w.view(K, 1, 1) * stack).sum(0)
        loss = F.nll_loss(ens.clamp_min(1e-12).log(), labels)
        opt.zero_grad(); loss.backward(); opt.step()
        cur = loss.item()
        if cur < best_loss and cur == cur:
            best_loss = cur
            best_w = F.softmax(w_logits.detach(), dim=0).clone()
    return best_w, best_loss


def load_member_with_test_bag(val_cache_path, test_paths, N_val, N_test):
    """Load a single member with val OOS from val_cache + bagged test from multiple sources."""
    if not val_cache_path.exists():
        return None
    dv = torch.load(val_cache_path, map_location="cpu", weights_only=False)
    pv = dv["probs"].float()
    if pv.shape != (N_val, 33): return None
    bad = torch.isnan(pv).any(dim=1) | torch.isinf(pv).any(dim=1)
    if bad.any(): pv[bad] = 1.0 / 33

    test_bag = []
    for tp in test_paths:
        if not tp.exists(): continue
        dt = torch.load(tp, map_location="cpu", weights_only=False)
        pt = dt["probs"].float()
        if pt.shape != (N_test, 33): continue
        bad = torch.isnan(pt).any(dim=1) | torch.isinf(pt).any(dim=1)
        if bad.any(): pt[bad] = 1.0 / 33
        test_bag.append(pt)
    if not test_bag: return None
    pt = torch.stack(test_bag, 0).mean(0)
    return pv, pt


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-csv", default="submissions/c89_track_a.csv")
    args = ap.parse_args()

    idx_val = torch.load(CACHE_DIR / "_index_val.pt", map_location="cpu", weights_only=False)
    idx_test = torch.load(CACHE_DIR / "_index_test.pt", map_location="cpu", weights_only=False)
    labels_val = idx_val["labels"].long()
    test_names = list(idx_test["names"])
    N_val, N_test = len(labels_val), len(test_names)

    # === c84 framework: existing arch members with c84 bag ===
    bag_stems, extra_test_paths = get_c79_bag_map(include_c78d=False)
    # Drop SWA
    extra_test_paths["c67e_effformer_l_strongaug"] = [
        p for p in extra_test_paths["c67e_effformer_l_strongaug"]
        if "swa_c67e" not in p.name
    ]
    # Add c84 additions
    extra_test_paths["c67e_effformer_l_strongaug"].extend([
        CACHE_DIR / "c76a_c67e_bilstm_test.pt", CACHE_DIR / "c76a_c67e_bilstm_test_5crop.pt",
        CACHE_DIR / "c77a_c67e_s23_test.pt", CACHE_DIR / "c77a_c67e_s23_test_5crop.pt",
        CACHE_DIR / "c77b_c67e_s29_test.pt", CACHE_DIR / "c77b_c67e_s29_test_5crop.pt",
        CACHE_DIR / "c77c_c67e_s47_test.pt", CACHE_DIR / "c77c_c67e_s47_test_5crop.pt",
        CACHE_DIR / "c77d_c67e_s99_test.pt", CACHE_DIR / "c77d_c67e_s99_test_5crop.pt",
        CACHE_DIR / "c71a_c67e_s42_test_5crop.pt", CACHE_DIR / "c71b_c67e_s7_test_5crop.pt",
        CACHE_DIR / "c71c_c67e_s13_test_5crop.pt",
    ] + [CACHE_DIR / f"c83{x}_c67e_s{s}_test.pt" for x, s in [("a",89),("b",97),("d",103),("e",109),("f",113),("g",127)]
    ] + [CACHE_DIR / f"c83{x}_c67e_s{s}_test_5crop.pt" for x, s in [("a",89),("b",97),("d",103),("e",109),("f",113),("g",127)]
    ] + [CACHE_DIR / "c83c_bilstm_s89_test.pt", CACHE_DIR / "c83c_bilstm_s89_test_5crop.pt"])
    extra_test_paths["c67a_nextvit_s_v2"].extend([
        CACHE_DIR / "c71d_c67a_s42_test_5crop.pt", CACHE_DIR / "c71e_c67a_s7_test_5crop.pt",
        CACHE_DIR / "c83h_c67a_s61_test.pt", CACHE_DIR / "c83h_c67a_s61_test_5crop.pt",
        CACHE_DIR / "c83i_c67a_s67_test.pt", CACHE_DIR / "c83i_c67a_s67_test_5crop.pt",
    ])
    extra_test_paths["c59a_maxvit_seed7"].extend([
        CACHE_DIR / "c83j_c59a_s67_test.pt", CACHE_DIR / "c83j_c59a_s67_test_5crop.pt",
    ])

    members = []
    for stem in TRACK_A_POOL:
        pv, pt = load_cache_val_test(stem)
        if pv is None: continue
        if pv.shape != (N_val, 33) or pt.shape != (N_test, 33): continue
        bag = [pt]
        for bs in bag_stems.get(stem, []):
            p_t = load_test_path(CACHE_DIR / f"{bs}_test.pt")
            if p_t is not None and p_t.shape == (N_test, 33): bag.append(p_t)
        for ep in extra_test_paths.get(stem, []):
            p_e = load_test_path(ep)
            if p_e is not None and p_e.shape == (N_test, 33): bag.append(p_e)
        pt_avg = torch.stack(bag, 0).mean(0) if len(bag) > 1 else pt
        single = (pv.argmax(-1) == labels_val).float().mean().item()
        members.append({"stem": stem, "pv": pv, "pt": pt_avg, "single_val": single, "n_bag": len(bag)})

    print(f"=== c84 base: {len(members)} members ===")

    # === c89 NEW arch members ===
    new_members = [
        # DaViT: c87a2 sidecar val + c85c full-data test
        ("davit_tiny", CACHE_DIR / "c87a2_davit_sidecar_val.pt",
         [CACHE_DIR / "c87a2_davit_sidecar_test.pt", CACHE_DIR / "c85c_davit_tiny_test.pt"]),
        # CAFormer-S18
        ("caformer_s18", CACHE_DIR / "c87b_caformer_sidecar_val.pt",
         [CACHE_DIR / "c87b_caformer_sidecar_test.pt", CACHE_DIR / "c85d_caformer_s18_test.pt"]),
        # FocalNet
        ("focalnet_tiny_lrf", CACHE_DIR / "c87c_focalnet_sidecar_val.pt",
         [CACHE_DIR / "c87c_focalnet_sidecar_test.pt", CACHE_DIR / "c85e_focalnet_test.pt"]),
        # EdgeNeXt
        ("edgenext_base", CACHE_DIR / "c88a_edgenext_base_val.pt",
         [CACHE_DIR / "c88a_edgenext_base_test.pt"]),
        # RepViT
        ("repvit_m1_0", CACHE_DIR / "c88b_repvit_m1_val.pt",
         [CACHE_DIR / "c88b_repvit_m1_test.pt"]),
        # PoolFormer
        ("poolformer_s24_v2", CACHE_DIR / "c88c_poolformer_s24_val.pt",
         [CACHE_DIR / "c88c_poolformer_s24_test.pt"]),
        # ConvFormer
        ("convformer_s18", CACHE_DIR / "c88d_convformer_s18_val.pt",
         [CACHE_DIR / "c88d_convformer_s18_test.pt"]),
        # EffFormer-V2-S2
        ("effformerv2_s2", CACHE_DIR / "c88e_effv2_s2_val.pt",
         [CACHE_DIR / "c88e_effv2_s2_test.pt"]),
        # CrossViT
        ("crossvit_15", CACHE_DIR / "c88f_crossvit15_val.pt",
         [CACHE_DIR / "c88f_crossvit15_test.pt"]),
        # FastViT
        ("fastvit_sa24", CACHE_DIR / "c88g_fastvit_sa24_val.pt",
         [CACHE_DIR / "c88g_fastvit_sa24_test.pt"]),
        # SwinV2
        ("swinv2_tiny", CACHE_DIR / "c88h_swinv2t_val.pt",
         [CACHE_DIR / "c88h_swinv2t_test.pt"]),
    ]

    for tag, val_p, test_paths in new_members:
        out = load_member_with_test_bag(val_p, test_paths, N_val, N_test)
        if out is None:
            print(f"  [skip] {tag}: missing val or test")
            continue
        pv, pt = out
        single = (pv.argmax(-1) == labels_val).float().mean().item()
        n_bag = sum(1 for tp in test_paths if tp.exists())
        members.append({"stem": tag, "pv": pv, "pt": pt, "single_val": single, "n_bag": n_bag})
        print(f"  [NEW] {tag:25s} val_OOS={single:.4f}  bag={n_bag}")

    members.sort(key=lambda m: -m["single_val"])
    print(f"\n=== c89 total: {len(members)} members ===")

    # Temperature + simplex k-fold CV
    for m in members:
        T = fit_temperature(m["pv"], labels_val, iters=200)
        m["pv_T"] = apply_T(m["pv"], T); m["pt_T"] = apply_T(m["pt"], T)

    folds = stratified_kfold(labels_val, k=5, seed=42)
    all_w = []; fold_holdout = []
    for fi, fold_idx in enumerate(folds):
        train_mask = np.ones(N_val, dtype=bool); train_mask[fold_idx] = False
        train_lbl = labels_val[train_mask]
        train_probs = [m["pv_T"][train_mask] for m in members]
        ho_lbl = labels_val[fold_idx]
        ho_probs = [m["pv_T"][fold_idx] for m in members]
        for si in range(3):
            w, _ = fit_simplex(train_probs, train_lbl, iters=3000, seed=fi*100+si)
            all_w.append(w)
            ens_ho = (w.view(-1, 1, 1) * torch.stack(ho_probs, 0)).sum(0)
            fold_holdout.append((ens_ho.argmax(-1) == ho_lbl).float().mean().item())
    w_final = torch.stack(all_w).mean(0); w_final = w_final / w_final.sum()

    pvs = [m["pv_T"] for m in members]
    ens_val = (w_final.view(-1, 1, 1) * torch.stack(pvs, 0)).sum(0)
    full_val = (ens_val.argmax(-1) == labels_val).float().mean().item()
    print(f"\nFull-val={full_val:.4f}  Holdout={np.mean(fold_holdout):.4f}")

    # Top members in c89
    print(f"\n=== Top member weights ===")
    for stem, w in sorted(zip([m["stem"] for m in members], w_final.tolist()), key=lambda r: -r[1])[:15]:
        if w > 0.005:
            print(f"  {stem:50s} w={w:.4f}")

    pts = [m["pt_T"] for m in members]
    ens_test = (w_final.view(-1, 1, 1) * torch.stack(pts, 0)).sum(0)
    test_pred = ens_test.argmax(-1).tolist()

    SUBM_DIR.mkdir(parents=True, exist_ok=True)
    out = Path(args.out_csv).resolve()
    with open(out, "w", newline="") as f:
        wcsv = csv.writer(f)
        wcsv.writerow(["video_name", "predicted_class"])
        for n, p in zip(test_names, test_pred): wcsv.writerow([n, int(p)])
        for n, p in FALLBACK_TEST.items(): wcsv.writerow([n, int(p)])
    print(f"Wrote {out}")


if __name__ == "__main__":
    main()
