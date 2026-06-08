# What Happens Next? Data-efficient action anticipation from four frames

This repository contains the implementation behind our submissions to the "What Happens Next?" challenge
(École Polytechnique, course CSC\_43M04\_EP). The task is to anticipate the action that is about to occur from
only the four frames covering the first forty percent of a
[Something-Something-V2](https://developer.qualcomm.com/software/ai-datasets/something-something) clip. The
challenge is split into two independent Kaggle tracks with opposite rules; our submissions finished first on
the closed-world track and second on the open-world track.

| Track | Rule | Top-1 accuracy | Rank |
|-------|------|:--------------:|:----:|
| A (closed-world) | only the challenge data, no external weights | 0.6070 | 1st / 20 |
| B (open-world) | any public pretraining permitted | 0.7517 | 2nd / 20 |

Authors: Baptiste Duperray, Clarisse Douysset. The full ten-page report is in
[docs/report_en.pdf](docs/report_en.pdf); a condensed version is in [docs/methodology.md](docs/methodology.md)
and the complete list of experiments in [docs/exploration.md](docs/exploration.md).

## 1. Problem statement

The data is a 33-class subset of Something-Something-V2 (class 27 is empty, so 32 classes are populated):
44,993 training clips, 6,745 validation clips and 6,912 test clips. Each clip is represented by four
224x224 JPEG frames taken from the first forty percent of the source video, so the problem is one of
anticipation rather than recognition: the model must infer the upcoming action from a very short visual
prefix. The evaluation metric is top-1 accuracy.

Two constraints shaped the work. The first is a limited GPU budget on a shared university cluster, one card
per job, with a fixed deadline; a full self-supervised pretraining over the whole corpus takes several days,
so the number of epochs that can be accumulated is bounded. The second is the modest dataset size: about
52,000 labelled clips limit the number of parameters that can be trained before models begin to memorise
rather than generalise. Both constraints favour data-efficient methods over raw capacity.

![Data pipeline](docs/figures/data_pipeline.png)

## 2. Error analysis and the resulting strategy

Before adding capacity, we asked what kind of errors the best from-scratch model actually makes. Decomposing
the 3,770 validation errors of an EfficientFormer-L encoder (validation accuracy 0.4411) into interpretable
categories gives the following picture.

| Error type | Share |
|------------|:-----:|
| Temporal inversion (Folding/Unfolding, Opening/Closing, Covering/Uncovering) | 3.9% |
| Left/right mirror (classes 18 and 19) | 0.0% |
| Pretending versus real action (an intrinsic four-frame ceiling) | 4.0% |
| Fine visual confusions | 92.1% |

The conclusion is that the bottleneck is neither the temporal head nor the ordering of the frames, but the
quality of the visual representation; the mirror confusions are already at zero thanks to a label-aware flip
described below. The entire Track A effort therefore went into learning better representations under the
closed-world rule, rather than into more elaborate sequence models. This analysis is reproduced by
`whatnext.analysis.error_decomposition`.

## 3. Track A: learning the representation from the challenge data

Every Track A model has the same structure: an encoder produces one feature vector per frame, and a temporal
head aggregates the four vectors into 33 logits. Four ideas combine to reach the first-place result.

![Track A architecture](docs/figures/architecture_track_a.png)

Self-supervised pretraining on the challenge data. Since no external weights are permitted, we pretrain our
own encoders by masked modelling on the challenge frames. The first family (m4) is a 2D masked autoencoder on
a ViT-B/16 backbone, with a masking ratio of 0.75 and a normalised-pixel reconstruction loss; at finetuning
time its last six transformer blocks receive a zero-initialised temporal attention, which is an exact
identity at the first step and therefore leaves the pretrained spatial weights undisturbed, followed by a
Perceiver head. The second family (m5) is a tubelet VideoMAE on a ViT-S/16 backbone; its ViT-B variant (m5b)
is seeded from an iBOT initialisation that we also pretrain on the challenge frames.

A self-supervised cascade to make the most of a bounded budget. A completed cosine cycle has essentially
zero learning rate, so naively extending pretraining achieves little. Each generation instead reloads the
encoder but resets the optimiser, scheduler and decoder, opening a fresh cycle. Across generations the
reconstruction loss decreases monotonically (from 0.30 for the iBOT initialisation to 0.16) and downstream
accuracy keeps rising through the eighth generation, which is why additional self-supervised epochs remain
our most promising untried direction (see `whatnext.ssl.pretrain_videomae`).

![Self-supervised cascade](docs/figures/ssl_cascade.png)

Auxiliary self-supervision at finetuning. Two inexpensive objectives encourage the encoder to use temporal
information and to be consistent: a pair-direction head that predicts the temporal order of a frame pair
(weight 0.3), and a multi-clip consistency term, a symmetric Kullback-Leibler divergence between two
augmentations of the same clip (weight 0.2).

Pseudo-label distillation. The rules forbid the test labels but not the test images. The strongest
aggregator assigns a hard label to every test clip by taking the arg-max of its prediction, with no
confidence threshold, and the next model is trained on the union of the real and pseudo-labelled sets. We
iterated this loop three times; the bidirectional LSTM head benefits most, improving from 0.5500 to 0.6061.
Generation is handled by `whatnext.ensemble.pseudo_label` and consumption by
`whatnext.finetune.track_a_videomae`.

![Pseudo-label loop](docs/figures/pseudo_label_loop.png)

A per-class, log-space, bagged stacker. The final submission aggregates 95 checkpoints. The weights are
learned per class, so that a member specialised on a few classes can be given a large weight there without
dominating elsewhere, and they are combined in log space:

```
W[i, c] = softmax_i(R[i, c])
logit[n, c] = sum_i W[i, c] * log P[i, n, c] + b[c]
```

Fitting uses AdamW with a Tikhonov pull toward a flat prior and is bagged over fifteen folds. The reported
estimate is obtained by nested cross-validation: within each fold the weights are fit on a training split,
early-stopped on a probe split, and scored on a separate held-out split that is used neither for fitting nor
for selection, which removes the optimistic bias of reporting the best-step score on the selection set. A
sidecar scheme then re-injects the 6,745 validation clips without leakage, by calibrating the weights on the
out-of-sample probabilities of a train-only model and applying them to a twin trained on train and validation
together (`whatnext.ensemble.stacker`, `sidecar`, `calibration`).

Two task-specific choices matter on four frames. Augmentation is clip-coherent: the same random parameters
are applied to all four frames so that temporal coherence is preserved. The horizontal flip is label-aware:
a flip swaps labels 18 (Pulling left to right) and 19 (Pulling right to left), the only mirror pair in the
dataset, without which roughly 1,500 clips are mislabelled and those two classes collapse.

## 4. Track B: finetuning video foundation models

The open-world track is largely a systematic survey of public video foundation models. The ranking is
governed almost entirely by the pretraining domain rather than by the architecture.

| Pretraining regime | Example | val top-1 |
|--------------------|---------|:---------:|
| ImageNet | ConvNeXt-S with an LSTM head | ~0.49 |
| Kinetics-400 | TimeSformer, UniFormer-S, MViTv2-S | 0.51 to 0.54 |
| SSv2 supervised | VideoMAE-B and VideoMAE-L | 0.57 to 0.59 |
| SSv2 self-supervised then finetuned | V-JEPA-2-L | 0.68 to 0.70 |
| SSv2 self-supervised then finetuned | InternVideo2-1B | 0.7214 |

Moving from Kinetics-400 to SSv2 is worth about ten points, more than any architecture change we measured.
The recipe that extracts the most from each model is a full finetuning with no frozen layers, a split
learning rate (about 1e-5 for the encoder and roughly thirty times higher for the new head), gradient
accumulation of eight at batch size one, label smoothing, bfloat16, and, most importantly, a single epoch
over the full corpus; several epochs on a subset memorise and score lower. The final aggregator places
99.4 percent of its weight on the two SSv2-self-supervised members (`whatnext.finetune.track_b_vjepa2`,
`track_b_internvideo2`).

## 5. Results

The headline numbers and the ablations behind them are given below; the complete write-up is in
[docs/report_en.pdf](docs/report_en.pdf).

### 5.1 Track A (closed-world)

The progression from a single from-scratch encoder to the first-place ensemble is summarised below
(validation accuracy unless stated otherwise).

| Stage | Model | val |
|-------|-------|:---:|
| From scratch (conv-attention hybrid) | EfficientFormer-L, strong augmentation | 0.4411 |
| From scratch (hybrid) | EfficientFormerV2-L / NextViT-S | 0.413 / 0.409 |
| On-data SSL (VideoMAE-S) | with Perceiver (m5p) / with LSTM (m5l) | 0.478 / 0.481 |
| On-data SSL (MAE-2D ViT-B) | with Perceiver head (m4a) | 0.4976 |
| On-data SSL (MAE-2D ViT-B) | with hybrid head (m4c) | 0.5075 |
| On-data SSL with auxiliary losses | with pair-direction and multi-clip (m4d_v2) | 0.5122 |
| Self-supervised cascade | ssl800 with attentive probe | 0.5960 |
| Cascade with pseudo-labels | ssl1000 with BiLSTM and pseudo-labels | 0.6061 |
| Ensemble of 95 checkpoints | per-class log-space bagged stacker | 0.6070 (LB, 1st / 20) |

Two transitions account for most of the gain: from a hybrid trained from scratch (about 0.44) to an on-data
MAE ViT-B with auxiliary losses (0.5122), and then to the cascade with pseudo-labels (0.6061 in validation,
0.6070 on the leaderboard, first by 0.0006). A pure Vision Transformer trained from scratch collapses to
about six percent, the majority-class baseline; the convolutional stages of the hybrid models are what allow
them to converge on roughly 52,000 clips.

The cascade is detailed below (validation accuracy by generation and head).

| Encoder | attn | perceiver | lstm | hybrid |
|---------|:----:|:---------:|:----:|:------:|
| ssl600 | 0.5788 | 0.5758 | 0.5729 | 0.5781 |
| ssl700 | 0.5936 | 0.5887 | 0.5778 | 0.5913 |
| ssl800 | 0.5960 | 0.5901 | 0.5810 | 0.5895 |
| ssl800 with pseudo | 0.6004 | 0.5935 | 0.5947 | 0.5981 |
| ssl1000 with pseudo | 0.5539 | 0.5508 | 0.6061 | 0.5463 |

The improvement from pretraining is positive on all 32 populated classes. The confusion matrices below
compare the best from-scratch model (left, validation 0.44) with the pretrained model after pseudo-label
distillation (right, validation 0.61).

| From scratch | Pretrained with pseudo-labels |
|:------------:|:-----------------------------:|
| ![](docs/figures/confusion_scratch.png) | ![](docs/figures/confusion_pretrained.png) |

![Per-class recall gain](docs/figures/per_class_recall.png)

### 5.2 Track B (open-world)

Per-model validation accuracy, sorted. The ordering follows the pretraining domain.

| Model | Pretraining | val |
|-------|-------------|:---:|
| CoTracker3 with MLP | point tracking | 0.150 |
| DINOv2 with MLP | image self-supervision | 0.387 |
| ConvNeXt-T / ConvNeXt-S with LSTM | ImageNet | 0.470 / 0.488 |
| EfficientNetV2-S with LSTM | ImageNet | 0.486 |
| UniFormer-S | Kinetics-400 | 0.5125 |
| MViTv2-S | Kinetics-400 | 0.5201 |
| TimeSformer | Kinetics-400 | 0.5428 |
| VideoMAE-B | SSv2 supervised | 0.5764 |
| VideoMAE-L (long) | SSv2 supervised | 0.5926 |
| V-JEPA-2-L (seeds and SWA) | SSv2 self-supervised then finetuned | 0.678 to 0.698 |
| InternVideo2 (v4 and v5) | SSv2 self-supervised then finetuned | 0.696 / 0.697 |
| InternVideo2-1B (full corpus, one epoch) | SSv2 self-supervised then finetuned | 0.7214 |
| Ensemble of two members | stacker | 0.7517 (LB, 2nd / 20) |

## 6. Reproducing the closed-world result without a GPU

The first-place Track A submission is an aggregation of cached per-member probabilities, so the stacker runs
on a laptop in a couple of minutes.

```bash
pip install -e .                       # torch and numpy are sufficient for this step
python -m whatnext.ensemble.stacker \
    --cache-dir artifacts/probs \
    --members  configs/track_a_members.txt \
    --out      submission.csv
```

On the subset of members shipped here this reports a nested cross-validation held-out accuracy of 0.6163
(fifteen folds; each fold is scored on a split used neither for fitting nor for selection, and the test set
is never consulted). The full 95-member pool scored 0.6070 on the Kaggle private leaderboard. The stacker
also reports which members it skipped, so coverage is never silently reduced.

## 7. Reproducing from scratch

```bash
pip install -e ".[models]"             # adds timm and transformers

# Track A: self-supervised pretrain (one cascade step), finetune, cache probabilities, stack
python -m whatnext.ssl.pretrain_videomae   --init-encoder <prev_gen.pt> --epochs 100
python -m whatnext.finetune.track_a_mae2d  --mae-ckpt <ssl.pt> ...
python -m whatnext.inference.cache_probs   --ckpt <ft.pt> --split val   # then --split test
python -m whatnext.ensemble.pseudo_label   --out pseudo.csv             # optional distillation round

# Track B: full finetune of an SSv2 foundation model (one epoch on the full corpus)
python -m whatnext.finetune.track_b_vjepa2 --include-val-in-train ...
WHN_INTERNVIDEO2_REPO=/path/to/InternVideo2/single_modality \
  python -m whatnext.finetune.track_b_internvideo2 ...
```

The challenge data (`frames.zip` and the label CSVs) is not redistributed here; it can be downloaded from the
Kaggle competitions and placed at the repository root.

## 8. Repository layout

```
src/whatnext/
  data/        zip_dataset (evaluation and caching), clip_transforms (clip-coherent augmentation
               with the 18/19 swap), tta (five-crop test-time augmentation)
  models/      mae2d_vitb (MAE ViT-B with temporal attention, Perceiver and pair-direction heads),
               mae2d_heads (LSTM, relational and hybrid heads), videomae_vits (VideoMAE ViT-S),
               encoders_2d (timm), encoders_3d (torchvision), foundation (V-JEPA), convert_videomae_ckpt
  ssl/         pretrain_mae2d, pretrain_videomae (the cascade driver)
  finetune/    track_a_mae2d, track_a_videomae (pseudo-label union), track_a_scratch,
               track_b_vjepa2, track_b_internvideo2
  ensemble/    stacker (per-class log-space, nested-CV bagged), sidecar (leakage-free re-injection),
               calibration (temperature scaling and MLP/linear baselines), pseudo_label
  inference/   cache_probs (test-time augmentation and the 18/19 swap), submission
  analysis/    error_decomposition (the diagnostic of section 2)
  utils/       seeding, metrics, normalisation constants
configs/       track_a_members.txt (the 95-member ensemble list)
artifacts/     probs/ (cached member probabilities), pseudo_labels/ (three distillation iterations)
docs/          report_en.pdf, methodology.md, exploration.md, figures/
```

## Acknowledgements

Built on PyTorch, [timm](https://github.com/huggingface/pytorch-image-models),
[HuggingFace Transformers](https://github.com/huggingface/transformers), and the
[InternVideo2](https://github.com/OpenGVLab/InternVideo) and
[V-JEPA](https://github.com/facebookresearch/jepa) foundation models for Track B.
