# What Happens Next? — Data-efficient action anticipation from 4 frames

Predict the action that is about to happen from only the **four frames covering the first 40%** of a
[Something-Something-V2](https://developer.qualcomm.com/software/ai-datasets/something-something) clip,
across two Kaggle tracks with opposite rules. This repository is the clean, documented, reproducible
implementation behind two leaderboard finishes.

| Track | Rule | Top-1 | Rank |
|-------|------|:-----:|:----:|
| **A — closed-world** | only the challenge data, no external weights | **0.6070** | **1st / 20** |
| **B — open-world** | any public pretraining allowed | **0.7517** | **2nd / 20** |

École Polytechnique, course CSC\_43M04\_EP. Authors: Baptiste Duperray, Clarisse Douysset.

> **Tour of skills demonstrated.** Self-supervised pretraining from scratch (MAE / VideoMAE / iBOT cascade),
> Vision-Transformer surgery (zero-init temporal attention grafted onto a pretrained spatial ViT), temporal
> sequence modelling (LSTM / attention / Perceiver heads), auxiliary self-supervision (order prediction,
> multi-clip consistency), foundation-model finetuning (V-JEPA-2, InternVideo2-1B), semi-supervised
> pseudo-label distillation, and a leakage-free per-class ensemble stacker validated by nested
> cross-validation. The whole Track A result is reproducible on a laptop from cached probabilities.

---

## 1. The problem

A 33-class subset of SSv2 (class 27 is empty, so 32 are populated): **44,993 train / 6,745 val / 6,912 test**
clips. Each clip is just four 224x224 JPEG frames from the first 40% of the source video, so this is
**anticipation**, not recognition: predict the action from a very short visual prefix. Metric: top-1 accuracy.

Two constraints shaped every decision:
- **GPU budget.** A shared university cluster, one card per job, fixed deadline. Full self-supervised
  pretraining takes days, so the number of epochs is mechanically bounded.
- **Modest dataset.** ~52k labelled clips cap model size: large models simply memorise.

![Data pipeline](docs/figures/data_pipeline.png)

## 2. The insight that drove the method

Before adding capacity, we asked *what kind of errors* the best from-scratch model makes. Decomposing the
3,770 validation errors of an EfficientFormer-L encoder (val 0.4411) into interpretable buckets
(`whatnext.analysis.error_decomposition`):

| Error type | Share |
|------------|:-----:|
| Temporal inversion (Folding/Unfolding, Opening/Closing, Covering/Uncovering) | 3.9% |
| Left/right mirror (classes 18 vs 19) | 0.0% |
| "Pretending" vs real action (intrinsic 4-frame ceiling) | 4.0% |
| **Fine visual confusions** | **92.1%** |

The bottleneck is **not** the temporal head nor frame ordering: it is the **quality of the visual
representation**. (The mirror confusions are 0% thanks to a label-aware flip, below.) So the entire Track A
effort goes into better representations under the closed-world rule, not fancier sequence models.

---

## 3. Track A (closed-world): build the representation yourself

![Track A architecture](docs/figures/architecture_track_a.png)

Every Track A model is an **encoder** (one feature vector per frame) plus a **temporal head** (aggregates the
four vectors into 33 logits). Four ideas combine into the 1st-place result.

**3.1 Self-supervised pretraining on the challenge data only.** No external weights are allowed, so we
pretrain our own encoders by masked modelling on the challenge frames:
- `m4` — a 2D **Masked Autoencoder** on ViT-B/16 (mask ratio 0.75, normalised-pixel loss). At finetune the
  last 6 ViT blocks gain a **zero-initialised "SpaceTime" temporal attention** (identity at step 0, so it
  never disturbs the pretrained spatial weights), then a Perceiver head.
- `m5` — a **VideoMAE** tubelet MAE on ViT-S/16 (tubelet 2x16x16, 392 tubes/clip). The `m5b` variant starts
  from our own iBOT initialisation (DINO + masked image modelling, pretrained on the challenge frames).

**3.2 An SSL cascade to stretch a capped GPU budget.** A finished cosine cycle gains nothing if naively
extended, so each "generation" reloads the encoder but **resets the optimiser, scheduler and decoder** to
open a fresh cycle. Reconstruction loss falls monotonically (ssl500 iBOT 0.30 to ssl1000 0.16) and
downstream accuracy keeps rising through ssl800, which is why "more SSL epochs" is the single most promising
lever (`whatnext.ssl.pretrain_videomae`, flags `--init-encoder` / `--resume`).

![SSL cascade](docs/figures/ssl_cascade.png)

**3.3 Auxiliary self-supervision at finetune.** Two cheap signals push the encoder to use time and to be
consistent: a **Pair-Direction Head** (predict frame order, weight 0.3) and **Multi-Clip Consistency**
(symmetric KL between two augmentations of the same clip, weight 0.2).

**3.4 Pseudo-label distillation.** The rules forbid the test labels but not the test *images*. The best
aggregator hard-labels all 6,913 test clips (argmax, no threshold); the next model trains on the union
real + pseudo. Three iterations; the BiLSTM head benefits most (val 0.5500 to 0.6061).
(`whatnext.ensemble.pseudo_label` generates, `whatnext.finetune.track_a_videomae --pseudo-test-csv` consumes.)

![Pseudo-label loop](docs/figures/pseudo_label_loop.png)

**3.5 A per-class, log-space, bagged stacker.** The final submission aggregates **95 checkpoints**. Weights
are learned **per class** (a member can specialise without dominating elsewhere) and combined in log-space:

```
W[i,c] = softmax_i(R[i,c])                       # members compete within each class
logit[n,c] = sum_i W[i,c] * log P[i,n,c] + b[c]
```

Fitting uses AdamW with a Tikhonov pull toward a flat prior, **bagged over 15 folds**, with **nested
cross-validation** for the honest estimate: each fold fits on a train split, early-stops on a probe split,
and reports top-1 on a *separate held-out* split, so the reported number is not the optimistic best-step
score on the selection set. A **sidecar scheme** then re-injects the 6,745 validation clips without leakage
(weights calibrated on a train-only model's out-of-sample probabilities, applied to a twin trained on
train+val). See `whatnext.ensemble.{stacker,sidecar,calibration}`.

Two task-specific details that matter a lot on 4 frames:
- **Clip-coherent augmentation**: the same random parameters are applied to all four frames.
- **Label-aware horizontal flip**: a flip swaps labels 18 ("Pulling left to right") and 19 ("right to
  left"), the only mirror pair. Without it, ~1,500 clips are mislabelled and those two classes collapse.

## 4. Track B (open-world): the pretraining domain is everything

Track B is mostly a systematic sweep of public video foundation models. The hierarchy is governed almost
entirely by the **pretraining domain**, not the architecture:

| Pretraining regime | Example | val top-1 |
|--------------------|---------|:---------:|
| ImageNet | ConvNeXt-S + LSTM | ~0.49 |
| Kinetics-400 | TimeSformer, UniFormer-S, MViTv2-S | 0.51 to 0.54 |
| SSv2 supervised | VideoMAE-B / VideoMAE-L | 0.57 to 0.59 |
| SSv2 self-sup. + finetune | V-JEPA-2-L | 0.68 to 0.70 |
| SSv2 self-sup. + finetune | **InternVideo2-1B** | **0.7214** |

Moving Kinetics to SSv2 is worth ~10 points, more than any architecture change. The recipe that extracts the
most from each model: **full finetune (no frozen layers), split learning rate** (encoder ~1e-5, fresh head
~30x higher), grad-accumulation x8 at batch 1, label smoothing, bf16, and crucially **a single epoch over
the full corpus** (multiple epochs on a subset memorise and score worse). The stacker puts 99.4% of its
weight on the two SSv2-self-supervised members. See `whatnext.finetune.track_b_{vjepa2,internvideo2}`.

---

## 5. Results

The full 10-page write-up is in **[docs/report_en.pdf](docs/report_en.pdf)**; the headline numbers and the
ablations behind them are below.

![Leaderboard progression](docs/figures/lb_progression.png)

### 5.1 Track A (closed-world)

The ladder from a single from-scratch encoder to the 1st-place ensemble (validation top-1 unless noted):

| Stage | Model | val |
|-------|-------|:---:|
| From scratch (conv-attention hybrid) | EfficientFormer-L, strong aug | 0.4411 |
| From scratch (hybrid) | EfficientFormerV2-L / NextViT-S | 0.413 / 0.409 |
| On-data SSL (VideoMAE-S) | + Perceiver (m5p) / + LSTM (m5l) | 0.478 / 0.481 |
| On-data SSL (MAE-2D ViT-B) | + Perceiver (m4a) | 0.4976 |
| On-data SSL (MAE-2D ViT-B) | + Hybrid head (m4c) | 0.5075 |
| On-data SSL + aux losses | + PDH + Multi-Clip (m4d_v2) | 0.5122 |
| SSL cascade | ssl800 + Attentive Probe | 0.5960 |
| SSL cascade + pseudo-label | ssl1000 + BiLSTM + pseudo | **0.6061** |
| **Ensemble (95 checkpoints)** | per-class log-space bagged stacker | **0.6070 LB (1st / 20)** |

Two jumps drive it: hybrid from scratch (~0.44) to on-data MAE ViT-B with auxiliary losses (0.5122) to
cascade + pseudo-label (0.6061 val, 0.6070 LB, 1st by 0.0006). A pure ViT from scratch collapses to ~6% (the
majority-class baseline); the convolutional stages of the hybrids are what let them converge on ~52k clips.

SSL cascade detail (validation top-1 by generation and head):

| Encoder | attn | perceiver | lstm | hybrid |
|---------|:----:|:---------:|:----:|:------:|
| ssl600 | 0.5788 | 0.5758 | 0.5729 | 0.5781 |
| ssl700 | 0.5936 | 0.5887 | 0.5778 | 0.5913 |
| ssl800 | 0.5960 | 0.5901 | 0.5810 | 0.5895 |
| ssl800 + pseudo | 0.6004 | 0.5935 | 0.5947 | 0.5981 |
| ssl1000 + pseudo | 0.5539 | 0.5508 | **0.6061** | 0.5463 |

The pretraining lift is uniformly positive across all 32 populated classes (left: from scratch, val 0.44;
right: pretrained + pseudo-label, val 0.61):

| From scratch | Pretrained + pseudo |
|:------------:|:-------------------:|
| ![](docs/figures/confusion_scratch.png) | ![](docs/figures/confusion_pretrained.png) |

![Per-class recall gain](docs/figures/per_class_recall.png)

### 5.2 Track B (open-world)

Per-model validation top-1, sorted. The ranking is set almost entirely by the **pretraining domain**:

| Model | Pretraining | val |
|-------|-------------|:---:|
| CoTracker3 + MLP | point tracking | 0.150 |
| DINOv2 + MLP | image self-sup. | 0.387 |
| ConvNeXt-T / ConvNeXt-S + LSTM | ImageNet | 0.470 / 0.488 |
| EfficientNetV2-S + LSTM | ImageNet | 0.486 |
| UniFormer-S | Kinetics-400 | 0.5125 |
| MViTv2-S | Kinetics-400 | 0.5201 |
| TimeSformer | Kinetics-400 | 0.5428 |
| VideoMAE-B | SSv2 supervised | 0.5764 |
| VideoMAE-L (long) | SSv2 supervised | 0.5926 |
| V-JEPA-2-L (seeds / SWA) | SSv2 self-sup. + finetune | 0.678 to 0.698 |
| InternVideo2 (v4 / v5) | SSv2 self-sup. + finetune | 0.696 / 0.697 |
| **InternVideo2-1B (full corpus, 1 epoch)** | SSv2 self-sup. + finetune | **0.7214** |
| **Ensemble (2 members)** | stacker | **0.7517 LB (2nd / 20)** |

The Kinetics-400 to SSv2 jump is worth ~10 points, larger than any architecture change measured.

---

## 6. Reproduce the headline (no GPU, no training)

The 1st-place Track A submission is an aggregation of cached per-member probabilities, so the stacker runs on
a laptop in a couple of minutes:

```bash
pip install -e .                       # torch + numpy only for this step
python -m whatnext.ensemble.stacker \
    --cache-dir artifacts/probs \
    --members  configs/track_a_members.txt \
    --out      submission.csv
```

On the surviving subset of members shipped here this reports a **nested-CV held-out top-1 of 0.6163**
(15-fold bagged; each fold reports on a split never used for fitting or model selection; the test set is
never touched). The full 95-member pool scored **0.6070** on the Kaggle private leaderboard. The stacker
logs which members it skipped, so coverage is never silently truncated.

## 7. Reproduce from scratch (GPU)

```bash
pip install -e ".[models]"             # adds timm + transformers

# Track A: self-supervised pretrain (one cascade step) -> finetune -> cache probs -> stack
python -m whatnext.ssl.pretrain_videomae   --init-encoder <prev_gen.pt> --epochs 100
python -m whatnext.finetune.track_a_mae2d  --mae-ckpt <ssl.pt> ...
python -m whatnext.inference.cache_probs   --ckpt <ft.pt> --split val   # then --split test
python -m whatnext.ensemble.pseudo_label   --out pseudo.csv             # optional distillation round

# Track B: full finetune of an SSv2 foundation model (1 epoch on the full corpus)
python -m whatnext.finetune.track_b_vjepa2 --include-val-in-train ...
WHN_INTERNVIDEO2_REPO=/path/to/InternVideo2/single_modality \
  python -m whatnext.finetune.track_b_internvideo2 ...
```

The challenge data (`frames.zip`, label CSVs) is not redistributed here; download it from the Kaggle
competitions and place it at the repo root.

## 8. Repository structure

```
src/whatnext/
  data/        zip_dataset (eval/caching), clip_transforms (clip-coherent aug + 18<->19 swap), tta (5-crop)
  models/      mae2d_vitb (MAE ViT-B + SpaceTime + Perceiver + PDH), mae2d_heads (LSTM/relational/hybrid),
               videomae_vits (VideoMAE ViT-S), encoders_2d (timm), encoders_3d (torchvision),
               foundation (V-JEPA), convert_videomae_ckpt
  ssl/         pretrain_mae2d, pretrain_videomae (the cascade driver)
  finetune/    track_a_mae2d, track_a_videomae (pseudo-label union), track_a_scratch,
               track_b_vjepa2, track_b_internvideo2
  ensemble/    stacker (per-class log-space, nested-CV bagged), sidecar (leak-free val re-injection),
               calibration (temperature + MLP/linear stacker baselines), pseudo_label (hard-label generation)
  inference/   cache_probs (TTA + 18<->19 prob swap), submission
  analysis/    error_decomposition (the diagnostic of section 2)
  utils/       seed, metrics, normalisation constants
configs/       track_a_members.txt   (the 95-member ensemble list)
artifacts/     probs/ (cached member probabilities), pseudo_labels/ (3 distillation iterations)
docs/          report_en.pdf (10-page report), methodology.md, exploration.md, figures/
```

- [docs/report_en.pdf](docs/report_en.pdf) — the full 10-page technical report.
- [docs/methodology.md](docs/methodology.md) — condensed technical write-up.
- [docs/exploration.md](docs/exploration.md) — the breadth: every family tried, what worked and what did not.

## Acknowledgements

Built on PyTorch, [timm](https://github.com/huggingface/pytorch-image-models),
[HuggingFace Transformers](https://github.com/huggingface/transformers), and the
[InternVideo2](https://github.com/OpenGVLab/InternVideo) / [V-JEPA](https://github.com/facebookresearch/jepa)
foundation models for Track B.
