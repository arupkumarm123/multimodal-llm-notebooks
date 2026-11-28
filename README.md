# Multimodal LLM notebooks

A hands-on path from the basics of combining modalities to how modern multimodal LLMs are built. Every notebook is meant to be **run and poked at**, not just read: each one builds a small experiment, plots the result, and ends with *critical notes* that point out where the usual explanation is weaker than it sounds, plus exercises.

## Quick start

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
jupyter lab course/
```

Or open any notebook in Google Colab (File → Open notebook → GitHub). Every module is designed to need nothing beyond `numpy`, `matplotlib` and `torch`, run on CPU, and download no data (optional cells that use real pretrained models are marked).

## Course

The notebooks follow the topics of MIT MAS.S60 / 6.S985 **How to AI (Almost) Anything** (Spring 2026, [course site](https://mit-mi.github.io/mmai-course/spring2026/)). The full module plan, the lecture-to-module map and the build order are in **[COURSE.md](COURSE.md)**.

| Module | Sessions | Status |
|---|---|---|
| 00 Training toolkit | 2.1 | proposed |
| 01 Challenges, research method (bottom-up vs top-down), datasets | 1.1, 1.2 | proposed |
| 02 Heterogeneity | 2.2 | proposed |
| 03 Sequences and attention | 2.2 | proposed |
| **04 Multimodal fusion** | 3.2, 4.1 | ✅ built (6 notebooks) |
| 05 Alignment | 4.2 | proposed |
| 06 Large multimodal models | 5.1, 5.2 | proposed |
| 07 Multimodal generation | 6.1, 6.2 | proposed |
| 08 Reasoning, RL, explainability | 9.1, 9.2 | proposed |
| 09 Interactive agents | 10.1, 12.2 | proposed |
| 10 Cross-modal transfer | 10.2 | proposed |
| 11 Applications | 11.1–13.2 | proposed |
| 12 Self-evolving AI, new senses | 14.1, 14.2 | proposed |

### Module 04 · Multimodal fusion (built)

| # | Notebook | Concept | What you will see | Runtime (CPU) |
|---|---|---|---|---|
| 01 | [Redundancy, uniqueness, synergy](course/04-fusion/01_interactions_redundancy_uniqueness_synergy.ipynb) | the three kinds of cross-modal interaction | diagonal vs vertical vs checkerboard data; unimodal models at chance on synergy | ~15 s |
| 02 | [Raw vs feature, early vs late fusion](course/04-fusion/02_raw_vs_feature_and_early_vs_late_fusion.ipynb) | what and where to fuse | a frozen FFT encoder makes fusion easy; late fusion provably fails on XOR; data-efficiency curves | ~30 s |
| 03 | [Additive vs multiplicative fusion](course/04-fusion/03_additive_vs_multiplicative_fusion.ipynb) | `w1·xA + w2·xB` vs `+ w3·xA·xB` | the lecture's smiling × critic plots: parallel lines vs rotated lines; XOR is purely multiplicative | ~15 s |
| 04 | [Bilinear and tensor fusion](course/04-fusion/04_bilinear_and_tensor_fusion.ipynb) | element-wise vs outer product, the "append a 1" trick, 3-way tensors | heatmaps of each operator; which operator can learn a cross-index interaction; blow-up of `(d+1)^M` | ~15 s |
| 05 | [Low-rank tensor fusion and LoRA](course/04-fusion/05_low_rank_tensor_fusion.ipynb) | rank-`r` factorisation without building the tensor | numeric proof of the identity; error vs rank on rank-3 and full-rank targets; SVD spectra; LoRA toy | ~55 s |
| 06 | [Gated and shifting fusion](course/04-fusion/06_gated_and_shifting_fusion.ipynb) | data-dependent weights; language-primary fusion | gates that switch off a broken sensor; "wow" shifted by facial expression; the β trade-off under a noisy camera | ~20 s |

## Honest caveats

* **Toy data proves mechanisms, not performance.** The fusion module shows *what a fusion operator can represent*; it says little about which method wins on real data. Several notebooks deliberately show the lecture's claim failing or weakening when you test it (for example, "early fusion has more parameters" in 02 and "explicit products need less data" in 03).
* **Single seeds.** Most experiments run one seed to stay fast. Small gaps (a few points) are within noise; the exercises suggest multi-seed runs.
* **The lecture transcript was auto-generated captions.** Coefficient values quoted in the lecture are not reproduced exactly; our simulations use their own ground truth.

## Repository layout

```
COURSE.md            full module plan
course/
  04-fusion/         built
requirements.txt
```

Notebooks are committed **with outputs** so the plots render on GitHub without running anything. Re-run them to regenerate.
