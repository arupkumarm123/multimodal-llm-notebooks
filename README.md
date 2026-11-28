# Multimodal LLM notebooks

A hands-on path from the basics of combining modalities to how modern multimodal LLMs are built. Every notebook is meant to be **run and poked at**, not just read: each one builds a small experiment, plots the result, and ends with *critical notes* that point out where the usual explanation is weaker than it sounds, plus exercises.

## Quick start

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
jupyter lab notebooks/
```

Or open any notebook in Google Colab (File → Open notebook → GitHub). The fusion track needs nothing beyond `numpy`, `matplotlib` and `torch`, runs on CPU, and downloads no data.

## Curriculum

### Track A · Multimodal fusion ✅ built

Follows MIT MAS.S60 / 6.S985 *How to AI (Almost) Anything*, Lecture 4 "Multimodal Fusion" (Paul Liang, Spring 2026, [video](https://www.youtube.com/watch?v=0SOieOIe4HI)). All experiments use small synthetic data, so you can see exactly what each fusion method can and cannot learn.

| # | Notebook | Concept | What you will see | Runtime (CPU) |
|---|---|---|---|---|
| 01 | [Redundancy, uniqueness, synergy](notebooks/fusion/01_interactions_redundancy_uniqueness_synergy.ipynb) | the three kinds of cross-modal interaction | diagonal vs vertical vs checkerboard data; unimodal models at chance on synergy | ~15 s |
| 02 | [Raw vs feature, early vs late fusion](notebooks/fusion/02_raw_vs_feature_and_early_vs_late_fusion.ipynb) | what and where to fuse | a frozen FFT encoder makes fusion easy; late fusion provably fails on XOR; data-efficiency curves | ~30 s |
| 03 | [Additive vs multiplicative fusion](notebooks/fusion/03_additive_vs_multiplicative_fusion.ipynb) | `w1·xA + w2·xB` vs `+ w3·xA·xB` | the lecture's smiling × critic plots: parallel lines vs rotated lines; XOR is purely multiplicative | ~15 s |
| 04 | [Bilinear and tensor fusion](notebooks/fusion/04_bilinear_and_tensor_fusion.ipynb) | element-wise vs outer product, the "append a 1" trick, 3-way tensors | heatmaps of each operator; which operator can learn a cross-index interaction; blow-up of `(d+1)^M` | ~15 s |
| 05 | [Low-rank tensor fusion and LoRA](notebooks/fusion/05_low_rank_tensor_fusion.ipynb) | rank-`r` factorisation without building the tensor | numeric proof of the identity; error vs rank on rank-3 and full-rank targets; SVD spectra; LoRA toy | ~55 s |
| 06 | [Gated and shifting fusion](notebooks/fusion/06_gated_and_shifting_fusion.ipynb) | data-dependent weights; language-primary fusion | gates that switch off a broken sensor; "wow" shifted by facial expression; the β trade-off under a noisy camera | ~20 s |

### Track B · From encoders to multimodal LLMs (proposed, not built yet)

Ordered so each notebook uses the previous one. Track B needs pretrained weights from Hugging Face, so it needs internet access, and notebooks marked 🟡 are much nicer with a GPU (Colab's free tier is enough).

| # | Proposed notebook | Core idea | Hardware |
|---|---|---|---|
| B1 | Contrastive image-text learning | CLIP's InfoNCE loss from scratch on a toy dataset, then zero-shot classification and retrieval with pretrained CLIP | CPU |
| B2 | Vision transformers | patches as tokens, positional embeddings, attention maps of a pretrained ViT | CPU |
| B3 | Connecting vision to an LLM | LLaVA-style projector: frozen vision encoder → MLP → tokens in a small LLM's embedding space; cross-attention (Flamingo-style) as the alternative | 🟡 |
| B4 | Visual instruction tuning | build a tiny instruction dataset; train only the projector, then projector + LoRA on the LLM | 🟡 |
| B5 | Beyond images | audio (spectrograms, Whisper-style encoders) and video (frame sampling, temporal pooling) | 🟡 |
| B6 | Evaluating multimodal models | benchmark contamination, object hallucination (POPE-style probes), "is the model even looking at the image?" ablations | CPU / 🟡 |
| B7 | Retrieval for multimodal models | embedding images and text into one index, multimodal RAG, and how retrieval errors propagate | CPU |

Track B is a proposal. Reorder, cut or add before it gets built.

## Honest caveats

* **Toy data proves mechanisms, not performance.** Track A shows *what a fusion operator can represent*; it says little about which method wins on real data. Several notebooks deliberately show the lecture's claim failing or weakening when you test it (for example, "early fusion has more parameters" in 02 and "explicit products need less data" in 03).
* **Single seeds.** Most experiments run one seed to stay fast. Small gaps (a few points) are within noise; the exercises suggest multi-seed runs.
* **The lecture transcript was auto-generated captions.** Coefficient values quoted in the lecture are not reproduced exactly; our simulations use their own ground truth.

## Repository layout

```
notebooks/
  fusion/        Track A, runnable now
requirements.txt
```

Notebooks are committed **with outputs** so the plots render on GitHub without running anything. Re-run them to regenerate.
