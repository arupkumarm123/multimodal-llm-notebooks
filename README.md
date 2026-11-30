# Multimodal LLM notebooks

A hands-on path from the basics of combining modalities to how modern multimodal LLMs are built. Every notebook is meant to be **run and poked at**, not just read: each one builds a small experiment, plots the result, and ends with *critical notes* that point out where the usual explanation is weaker than it sounds, plus exercises.

## Quick start

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
jupyter lab course/
```

**Or use Google Colab:** click the *Open in Colab* button next to any notebook below. Every notebook is self-contained: shared course code is embedded in its first cell, so there is nothing to clone or install (Colab already has `numpy`, `torch` and `matplotlib`). Run the setup cell first, then top to bottom. While the repository is private, Colab asks you once to authorise GitHub (tick *include private repos*).

Every module needs nothing beyond `numpy`, `matplotlib` and `torch`, runs on CPU, and downloads no data (optional cells that use real pretrained models are marked).

## References

* **[Datasets from Lecture 1.2](references/datasets-lecture-1.2.md):** every dataset in the "Multimodal Research Tasks" lecture, with where to get it and the research opportunities the lecture points to (with video timestamps).
* **[Papers cited in the lectures](references/papers-cited.md):** about 210 papers from the course reading lists and lecture slides, each with a link, the sessions that cite it, a short summary and, where warranted, a critical note. Also lists three wrong links on the course site.

## Course

The notebooks follow the topics of MIT MAS.S60 / 6.S985 **How to AI (Almost) Anything** (Spring 2026, [course site](https://mit-mi.github.io/mmai-course/spring2026/)). The full module plan, the lecture-to-module map and the build order are in **[COURSE.md](COURSE.md)**.

To study this alongside Stanford CS336 and other resources, see the **[study roadmap](ROADMAP.md)**.

| Module | Sessions | Status |
|---|---|---|
| **00 PyTorch tutorial (training toolkit)** | 2.1 | ✅ built (7 notebooks, 38 checked exercises) |
| **01 Challenges, research method (bottom-up vs top-down), datasets** | 1.1, 1.2 | ✅ built (8 notebooks) |
| **02 Heterogeneity** | 2.2 | ✅ built (2 notebooks) |
| **03 Sequences and attention** | 2.2 | ✅ built (2 notebooks) |
| **04 Multimodal fusion** | 3.2, 4.1 | ✅ built (8 notebooks) |
| **05 Alignment** | 4.2 | ✅ built (4 notebooks) |
| **06 Large multimodal models** | 5.1, 5.2 | ✅ built (5 notebooks) |
| **07 Multimodal generation** | 6.1, 6.2 | ✅ built (4 notebooks) |
| **08 Reasoning, RL, explainability** | 9.1, 9.2 | ✅ built (4 notebooks) |
| **09 Interactive agents** | 10.1, 12.2 | ✅ built (3 notebooks) |
| **10 Cross-modal transfer** | 10.2 | ✅ built (3 notebooks) |
| **11 Applications** | 11.1–13.2 | ✅ built (3 notebooks) |
| **12 Self-evolving AI, new senses** | 14.1, 14.2 | ✅ built (3 notebooks) |

### Module 00 · A thorough PyTorch tutorial (built)

Stands in for session 2.1. Exercise-driven: you write the core code (autograd, backward passes, optimisers, the training loop, attention) and an automatic checker verifies it; reference solutions are kept separate. See the [module README](course/00-pytorch-toolkit/README.md) for how the exercises work and time estimates.

| # | Notebook | What you will see | Runtime (CPU) |
|---|---|---|---|
| 01 | [Tensors, shapes, broadcasting and einsum](course/00-pytorch-toolkit/01_tensors_shapes_broadcasting_einsum.ipynb) [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/arupkumarm123/multimodal-llm-notebooks/blob/main/course/00-pytorch-toolkit/01_tensors_shapes_broadcasting_einsum.ipynb) | storage + strides; views vs copies; float32 limits; the (N,1) vs (N,) bug; catastrophic cancellation; attention and patchify with einsum/reshape | ~10 s |
| 02 | [Autograd from scratch](course/00-pytorch-toolkit/02_autograd_from_scratch.ipynb) [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/arupkumarm123/multimodal-llm-notebooks/blob/main/course/00-pytorch-toolkit/02_autograd_from_scratch.ipynb) | a scalar autograd engine trains the same MLP as PyTorch to 2e-16; the eps U-curve for finite differences; PyTorch's graph opened up; jacrev vs jacfwd | ~10 s |
| 03 | [Backprop by hand, custom functions, autograd tools](course/00-pytorch-toolkit/03_backprop_by_hand_and_autograd_tools.ipynb) [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/arupkumarm123/multimodal-llm-notebooks/blob/main/course/00-pytorch-toolkit/03_backprop_by_hand_and_autograd_tools.ipynb) | hand-derived backward trains a spiral classifier identically to autograd; straight-through estimator; Hessian-vector products and the 2/λ edge of stability; hooks, version counter, vmap per-sample gradients | ~10 s |
| 04 | [Modules, initialisation and optimisers](course/00-pytorch-toolkit/04_modules_init_optimizers.ipynb) [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/arupkumarm123/multimodal-llm-notebooks/blob/main/course/00-pytorch-toolkit/04_modules_init_optimizers.ipynb) | how modules register parameters (and the Python-list bug); train/eval; only Kaiming trains a 20-layer ReLU net; SGD/momentum/Adam paths on a valley; warmup-cosine; no-decay groups | ~10 s |
| 05 | [Data pipelines and training loops](course/00-pytorch-toolkit/05_data_pipelines_and_training_loops.ipynb) [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/arupkumarm123/multimodal-llm-notebooks/blob/main/course/00-pytorch-toolkit/05_data_pipelines_and_training_loops.ipynb) | Dataset/DataLoader, padding and weighted sampling; one loop trains an MLP, a CNN and a small GPT (which sorts digits at 0.996 and fails on repeated digits at 0.18); bit-exact resumption needs the loader's generator too; early stopping | ~30 s |
| 06 | [Devices, precision and performance](course/00-pytorch-toolkit/06_devices_precision_performance.ipynb) [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/arupkumarm123/multimodal-llm-notebooks/blob/main/course/00-pytorch-toolkit/06_devices_precision_performance.ipynb) | timing async devices; float16 vs bfloat16; loss scaling; 16 bytes/param with AdamW either way; activation checkpointing 9× less memory for ~1.3–1.6× time; accumulation breaks with BatchNorm; torch.compile measured (not faster here); profiler | ~15 s |
| 07 | [Debugging drills and a training recipe](course/00-pytorch-toolkit/07_debugging_drills_and_training_recipe.ipynb) [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/arupkumarm123/multimodal-llm-notebooks/blob/main/course/00-pytorch-toolkit/07_debugging_drills_and_training_recipe.ipynb) | initial-loss check, zero-input baseline, over-fit one batch, learning-rate range test, loss-curve shapes, update-to-weight ratios (a dead ReLU net shows up there); seven buggy training loops to diagnose from their symptoms | ~15 s |

### Module 01 · Core challenges, research method and datasets (built)

Follows sessions 1.1 and 1.2. Notebooks 03–05 walk through research method; 06–08 are about datasets.

| # | Notebook | What you will see | Runtime (CPU) |
|---|---|---|---|
| 01 | [The six core challenges](course/01-foundations-research-datasets/01_six_core_challenges.ipynb) [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/arupkumarm123/multimodal-llm-notebooks/blob/main/course/01-foundations-research-datasets/01_six_core_challenges.ipynb) | one small experiment each: representation, alignment, reasoning, generation, transference, quantification | ~50 s |
| 02 | [Modalities as elements](course/01-foundations-research-datasets/02_modalities_as_elements_toy_world.ipynb) [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/arupkumarm123/multimodal-llm-notebooks/blob/main/course/01-foundations-research-datasets/02_modalities_as_elements_toy_world.ipynb) | the course's toy world (image + caption + sensor signal) split into patches, tokens and windows; its datasheet | ~10 s |
| 03 | [Research questions and hypotheses](course/01-foundations-research-datasets/03_research_questions_and_hypotheses.ipynb) [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/arupkumarm123/multimodal-llm-notebooks/blob/main/course/01-foundations-research-datasets/03_research_questions_and_hypotheses.ipynb) | rewriting questions into falsifiable yes/no form; the lecture's alignment example run in miniature, with a control that changes the verdict | ~2 min |
| 04 | [Bottom-up project: smell sensors](course/01-foundations-research-datasets/04_bottom_up_project_smell_sensors.ipynb) [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/arupkumarm123/multimodal-llm-notebooks/blob/main/course/01-foundations-research-datasets/04_bottom_up_project_smell_sensors.ipynb) | baseline → error analysis (confusion matrix, temperature) → yes/no hypothesis → fair test of environment-conditioned fusion | ~1.5 min |
| 05 | [Top-down project: one model for every modality](course/01-foundations-research-datasets/05_top_down_project_one_model_every_modality.ipynb) [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/arupkumarm123/multimodal-llm-notebooks/blob/main/course/01-foundations-research-datasets/05_top_down_project_one_model_every_modality.ipynb) | vision → milestones → a shared transformer over image, text and signal tokens, evaluated MultiBench-style | ~45 s |
| 06 | [The dataset landscape](course/01-foundations-research-datasets/06_dataset_landscape.ipynb) [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/arupkumarm123/multimodal-llm-notebooks/blob/main/course/01-foundations-research-datasets/06_dataset_landscape.ipynb) | a searchable map of the lecture's datasets by theme and modality, each with a first research question | ~5 s |
| 07 | [Getting to know a dataset](course/01-foundations-research-datasets/07_getting_to_know_a_dataset.ipynb) [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/arupkumarm123/multimodal-llm-notebooks/blob/main/course/01-foundations-research-datasets/07_getting_to_know_a_dataset.ipynb) | class balance, the baseline ladder on a toy VQA set, and a Winoground-style word-order probe | ~40 s |
| 08 | [What is the model actually using?](course/01-foundations-research-datasets/08_what_is_the_model_using.ipynb) [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/arupkumarm123/multimodal-llm-notebooks/blob/main/course/01-foundations-research-datasets/08_what_is_the_model_using.ipynb) | counterfactual splits expose a background shortcut; channel-shuffle augmentation fixes it | ~20 s |

### Module 02 · Heterogeneity (built)

| # | Notebook | What you will see | Runtime (CPU) |
|---|---|---|---|
| 01 | [Dimensions of heterogeneity](course/02-heterogeneity/01_dimensions_of_heterogeneity.ipynb) [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/arupkumarm123/multimodal-llm-notebooks/blob/main/course/02-heterogeneity/01_dimensions_of_heterogeneity.ipynb) | one measurement per dimension (representation, distribution, structure, information, noise, relevance) and a heterogeneity profile | ~15 s |
| 02 | [Inductive biases by data type](course/02-heterogeneity/02_inductive_biases_by_data_type.ipynb) [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/arupkumarm123/multimodal-llm-notebooks/blob/main/course/02-heterogeneity/02_inductive_biases_by_data_type.ipynb) | CNN + global pooling generalises to unseen positions; Deep Sets on sets; message passing reaches one hop per layer | ~20 s |

### Module 03 · Sequences and attention (built)

| # | Notebook | What you will see | Runtime (CPU) |
|---|---|---|---|
| 01 | [Attention from scratch](course/03-sequences-attention/01_attention_from_scratch.ipynb) [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/arupkumarm123/multimodal-llm-notebooks/blob/main/course/03-sequences-attention/01_attention_from_scratch.ipynb) | attention as a soft lookup; seq2seq accuracy by sentence length with and without attention; learned alignment maps | ~1.5 min |
| 02 | [A tiny transformer and ViT](course/03-sequences-attention/02_tiny_transformer_and_vit.ipynb) [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/arupkumarm123/multimodal-llm-notebooks/blob/main/course/03-sequences-attention/02_tiny_transformer_and_vit.ipynb) | patches as tokens; position is impossible without positional embeddings; [CLS] attention maps; ViT vs CNN by data size | ~1.2 min |

### Module 04 · Multimodal fusion (built)

| # | Notebook | Concept | What you will see | Runtime (CPU) |
|---|---|---|---|---|
| 01 | [Redundancy, uniqueness, synergy](course/04-fusion/01_interactions_redundancy_uniqueness_synergy.ipynb) [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/arupkumarm123/multimodal-llm-notebooks/blob/main/course/04-fusion/01_interactions_redundancy_uniqueness_synergy.ipynb) | the three kinds of cross-modal interaction | diagonal vs vertical vs checkerboard data; unimodal models at chance on synergy | ~15 s |
| 02 | [Raw vs feature, early vs late fusion](course/04-fusion/02_raw_vs_feature_and_early_vs_late_fusion.ipynb) [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/arupkumarm123/multimodal-llm-notebooks/blob/main/course/04-fusion/02_raw_vs_feature_and_early_vs_late_fusion.ipynb) | what and where to fuse | a frozen FFT encoder makes fusion easy; late fusion provably fails on XOR; data-efficiency curves | ~30 s |
| 03 | [Additive vs multiplicative fusion](course/04-fusion/03_additive_vs_multiplicative_fusion.ipynb) [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/arupkumarm123/multimodal-llm-notebooks/blob/main/course/04-fusion/03_additive_vs_multiplicative_fusion.ipynb) | `w1·xA + w2·xB` vs `+ w3·xA·xB` | the lecture's smiling × critic plots: parallel lines vs rotated lines; XOR is purely multiplicative | ~15 s |
| 04 | [Bilinear and tensor fusion](course/04-fusion/04_bilinear_and_tensor_fusion.ipynb) [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/arupkumarm123/multimodal-llm-notebooks/blob/main/course/04-fusion/04_bilinear_and_tensor_fusion.ipynb) | element-wise vs outer product, the "append a 1" trick, 3-way tensors | heatmaps of each operator; which operator can learn a cross-index interaction; blow-up of `(d+1)^M` | ~15 s |
| 05 | [Low-rank tensor fusion and LoRA](course/04-fusion/05_low_rank_tensor_fusion.ipynb) [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/arupkumarm123/multimodal-llm-notebooks/blob/main/course/04-fusion/05_low_rank_tensor_fusion.ipynb) | rank-`r` factorisation without building the tensor | numeric proof of the identity; error vs rank on rank-3 and full-rank targets; SVD spectra; LoRA toy | ~55 s |
| 06 | [Gated and shifting fusion](course/04-fusion/06_gated_and_shifting_fusion.ipynb) [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/arupkumarm123/multimodal-llm-notebooks/blob/main/course/04-fusion/06_gated_and_shifting_fusion.ipynb) | data-dependent weights; language-primary fusion | gates that switch off a broken sensor; "wow" shifted by facial expression; the β trade-off under a noisy camera | ~20 s |
| 07 | [Measuring interactions](course/04-fusion/07_measuring_interactions.ipynb) [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/arupkumarm123/multimodal-llm-notebooks/blob/main/course/04-fusion/07_measuring_interactions.ipynb) | PID (BROJA vs MMI) and the EMAP projection test | definitions disagree on the 'copy' case; noisy redundant sensors show real synergy; a shuffled-label control exposes estimator bias; synergy in bits need not mean a classifier uses interactions | ~1.5 min |
| 08 | [Early fusion in miniature](course/04-fusion/08_early_fusion_token_stream.ipynb) [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/arupkumarm123/multimodal-llm-notebooks/blob/main/course/04-fusion/08_early_fusion_token_stream.ipynb) | one token stream (Chameleon-style) vs modality experts (MoMa-style) vs late fusion | on a small closed question space late fusion wins (0.97–0.99), even with a 2-d summary; experts make no clear difference | ~7 min |

### Module 05 · Alignment (built)

| # | Notebook | What you will see | Runtime (CPU) |
|---|---|---|---|
| 01 | [Contrastive learning from scratch](course/05-alignment/01_contrastive_learning_from_scratch.ipynb) [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/arupkumarm123/multimodal-llm-notebooks/blob/main/course/05-alignment/01_contrastive_learning_from_scratch.ipynb) | CLIP loss written out; temperature and batch-size sweeps; zero-shot prompts vs prompt ensembles; a held-out combination composes, correlated colour and shape do not | ~1.5 min |
| 02 | [What alignment keeps](course/05-alignment/02_good_views_shared_vs_unique.ipynb) [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/arupkumarm123/multimodal-llm-notebooks/blob/main/course/05-alignment/02_good_views_shared_vs_unique.ipynb) | probes show image–signal alignment drops colour (unique to the image) under capacity pressure; a self-supervised term brings it back | ~3 min |
| 03 | [Attribute binding and hard negatives](course/05-alignment/03_binding_and_hard_negatives.ipynb) [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/arupkumarm123/multimodal-llm-notebooks/blob/main/course/05-alignment/03_binding_and_hard_negatives.ipynb) | bag of words is exactly at chance on colour/shape swaps; the "needs hard negatives" hypothesis is tested and fails in the toy; hard negatives help only the swap type they were built from | ~4 min |
| 04 | [Representation similarity](course/05-alignment/04_representation_similarity.ipynb) [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/arupkumarm123/multimodal-llm-notebooks/blob/main/course/05-alignment/04_representation_similarity.ipynb) | CKA and mutual k-NN with their chance levels; the two metrics disagree; cross-modal "convergence" appears exactly where supervision is shared | ~30 s |

### Module 06 · Large multimodal models (built)

| # | Notebook | What you will see | Runtime (CPU) |
|---|---|---|---|
| 01 | [Scaling laws in miniature](course/06-large-multimodal-models/01_scaling_laws_in_miniature.ipynb) [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/arupkumarm123/multimodal-llm-notebooks/blob/main/course/06-large-multimodal-models/01_scaling_laws_in_miniature.ipynb) | fit L(N, D) on small runs, extrapolate, compare: over-predicts big runs by 38–78%; bootstrap band misses the truth | ~2 min |
| 02 | [Vision encoder → language model (LLaVA-style)](course/06-large-multimodal-models/02_vision_to_language_model.ipynb) [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/arupkumarm123/multimodal-llm-notebooks/blob/main/course/06-large-multimodal-models/02_vision_to_language_model.ipynb) | projector-only training partly works; grid tokens beat a pooled token; unfreezing the LM gives perfect captions; shuffled-image control | ~1.5 min |
| 03 | [Visual instruction tuning](course/06-large-multimodal-models/03_visual_instruction_tuning.ipynb) [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/arupkumarm123/multimodal-llm-notebooks/blob/main/course/06-large-multimodal-models/03_visual_instruction_tuning.ipynb) | projector only vs LoRA vs zero-init adapter vs full fine-tuning: accuracy, trainable parameters, and forgetting | ~6.5 min |
| 04 | [Mixture of experts and quantisation](course/06-large-multimodal-models/04_efficiency_moe_and_quantisation.ipynb) [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/arupkumarm123/multimodal-llm-notebooks/blob/main/course/06-large-multimodal-models/04_efficiency_moe_and_quantisation.ipynb) | MoE beats dense at equal compute; routing collapses without a balancing loss; one outlier filter breaks per-tensor 4-bit quantisation | ~1 min |
| 05 | [Modality imbalance](course/06-large-multimodal-models/05_modality_imbalance.ipynb) [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/arupkumarm123/multimodal-llm-notebooks/blob/main/course/06-large-multimodal-models/05_modality_imbalance.ipynb) | the faster modality starves the other encoder; modality dropout, auxiliary losses and gradient modulation compared over 3 seeds | ~1 min |

### Module 07 · Multimodal generation (built)

| # | Notebook | What you will see | Runtime (CPU) |
|---|---|---|---|
| 01 | [VAE: reconstruction vs KL](course/07-generation/01_vae_reconstruction_vs_kl.ipynb) [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/arupkumarm123/multimodal-llm-notebooks/blob/main/course/07-generation/01_vae_reconstruction_vs_kl.ipynb) | β sweep on a ring of 8 blobs: good autoencoder vs good generator vs posterior collapse; the KL settles near log 8 | ~1.5 min |
| 02 | [Diffusion (DDPM) from scratch](course/07-generation/02_diffusion_from_scratch.ipynb) [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/arupkumarm123/multimodal-llm-notebooks/blob/main/course/07-generation/02_diffusion_from_scratch.ipynb) | forward noising, ε-prediction, DDPM vs DDIM by step count; the cosine schedule breaks few-step DDIM until x₀ is clipped | ~45 s |
| 03 | [Flow matching](course/07-generation/03_flow_matching.ipynb) [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/arupkumarm123/multimodal-llm-notebooks/blob/main/course/07-generation/03_flow_matching.ipynb) | velocity regression and Euler sampling vs DDIM at equal steps; curved paths, and one reflow making 1-step sampling work | ~1 min |
| 04 | [Text-to-image with classifier-free guidance](course/07-generation/04_text_conditioned_generation_cfg.ipynb) [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/arupkumarm123/multimodal-llm-notebooks/blob/main/course/07-generation/04_text_conditioned_generation_cfg.ipynb) | prompt-conditioned 12×12 generator; guidance scale vs prompt accuracy, size/position diversity and saturation | ~4 min |

### Module 08 · Reasoning, RL and explainability (built)

| # | Notebook | What you will see | Runtime (CPU) |
|---|---|---|---|
| 01 | [Learning from preferences](course/08-reasoning-rl-explainability/01_learning_from_preferences.ipynb) [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/arupkumarm123/multimodal-llm-notebooks/blob/main/course/08-reasoning-rl-explainability/01_learning_from_preferences.ipynb) | Bradley–Terry reward model from simulated comparisons; exact RLHF vs DPO across β; utility gained per nat of drift | ~1.5 min |
| 02 | [Reward hacking](course/08-reasoning-rl-explainability/02_reward_hacking.ipynb) [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/arupkumarm123/multimodal-llm-notebooks/blob/main/course/08-reasoning-rl-explainability/02_reward_hacking.ipynb) | a small labeller bias towards "large" becomes a reward-model bias; past β ≈ 0.1 true utility falls while the proxy stays high; DPO is hacked too | ~4 min |
| 03 | [RL with verifiable rewards (GRPO)](course/08-reasoning-rl-explainability/03_rl_with_verifiable_rewards.ipynb) [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/arupkumarm123/multimodal-llm-notebooks/blob/main/course/08-reasoning-rl-explainability/03_rl_with_verifiable_rewards.ipynb) | two-digit addition from right/wrong rewards: 22% → 81%; GRPO vs REINFORCE; pass@k shows RL mostly sharpens the base model | ~4.5 min |
| 04 | [Explaining multimodal models](course/08-reasoning-rl-explainability/04_explaining_multimodal_models.ipynb) [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/arupkumarm123/multimodal-llm-notebooks/blob/main/course/08-reasoning-rl-explainability/04_explaining_multimodal_models.ipynb) | modality ablation vs integrated gradients disagree on redundant information; baselines matter; gradient × input mostly fails the randomisation sanity check | ~15 s |

### Module 09 · Interactive agents (built)

A gridworld vision-language-action agent (picture + instruction → action), reused across all three notebooks.

| # | Notebook | What you'll see | CPU time |
|---|---|---|---|
| 01 | [A vision-language-action agent](course/09-interactive-agents/01_vision_language_action.ipynb) [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/arupkumarm123/multimodal-llm-notebooks/blob/main/course/09-interactive-agents/01_vision_language_action.ipynb) | behaviour cloning works on seen goals but fails on new colour–shape combinations, even with factorised scoring, unless the inputs are factorised too; DAgger fixes training layouts but not new ones | ~7.5 min |
| 02 | [Search for agents](course/09-interactive-agents/02_search_for_agents.ipynb) [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/arupkumarm123/multimodal-llm-notebooks/blob/main/course/09-interactive-agents/02_search_for_agents.ipynb) | lookahead with a learned value lifts success from 0.49 to 0.86; deeper search adds nothing because the stop decision, not the search, is the bottleneck | ~3 min |
| 03 | [Evaluating agents](course/09-interactive-agents/03_evaluating_agents.ipynb) [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/arupkumarm123/multimodal-llm-notebooks/blob/main/course/09-interactive-agents/03_evaluating_agents.ipynb) | step budget, train–test leakage, lenient checkers and sample size: leakage inflates the score most; 20 tasks cannot separate two agents 0.06 apart | ~2 min |

### Module 10 · Cross-modal transfer (built)

| # | Notebook | What you'll see | CPU time |
|---|---|---|---|
| 01 | [Co-learning](course/10-cross-modal-transfer/01_co_learning.ipynb) [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/arupkumarm123/multimodal-llm-notebooks/blob/main/course/10-cross-modal-transfer/01_co_learning.ipynb) | an image teacher lifts a 12-label signal model from 0.37 to 0.78 on shape via paired data, but hurts on material (which only the signal sees); a task-level teacher check guards against it | ~2 min |
| 02 | [Pseudo-labels across modalities](course/10-cross-modal-transfer/02_pseudo_labels.ipynb) [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/arupkumarm123/multimodal-llm-notebooks/blob/main/course/10-cross-modal-transfer/02_pseudo_labels.ipynb) | self-training never helps; co-training breaks a colour shortcut only the image sees (4/4 seeds) but is fragile when both modalities share the shortcut (3/4) | ~3.5 min |
| 03 | [Multitask and negative transfer](course/10-cross-modal-transfer/03_multitask_negative_transfer.ipynb) [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/arupkumarm123/multimodal-llm-notebooks/blob/main/course/10-cross-modal-transfer/03_multitask_negative_transfer.ipynb) | a shared trunk and head transfer nothing across unpaired modalities; a dataset with a different labelling convention collapses a task, and the gradient cosine (−0.90) flags it | ~2 min |

### Module 11 · Applications (built)

No lecture materials are public for these sessions, so the topics are my own choice, matched to the session titles (manufacturing, prescriptive modelling, cities, transportation).

| # | Notebook | What you'll see | CPU time |
|---|---|---|---|
| 01 | [Kalman filter vs learned fusion](course/11-applications/01_kalman_vs_learned_fusion.ipynb) [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/arupkumarm123/multimodal-llm-notebooks/blob/main/course/11-applications/01_kalman_vs_learned_fusion.ipynb) | GPS + accelerometer: the Kalman filter (3.6 m) needs no data; a GRU needs ~2,000 drives to get close (4.8 m) and degrades more on longer tunnels; a known sensor change is a one-number fix in the filter | ~3 min |
| 02 | [City traffic nowcasting](course/11-applications/02_city_traffic_nowcast.ipynb) [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/arupkumarm123/multimodal-llm-notebooks/blob/main/course/11-applications/02_city_traffic_nowcast.ipynb) | fill in speeds where no sensor is: interpolate anomalies, not speeds; a CNN trained only on hidden readings beats interpolation and survives sensor-layout changes; unseen incidents stay unseen | ~2 min |
| 03 | [From predictions to decisions](course/11-applications/03_decisions_from_predictions.ipynb) [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/arupkumarm123/multimodal-llm-notebooks/blob/main/course/11-applications/03_decisions_from_predictions.ipynb) | newsvendor: decision-focused training beats predict-then-optimise under a wrong model, ties under a right one, loses when costs change; maintenance logs: naive analysis gets the sign wrong, adjustment works only if the log holds the reason for each decision | ~1 min |

### Module 12 · Self-evolving AI and new senses (built)

| # | Notebook | What you'll see | CPU time |
|---|---|---|---|
| 01 | [Continual learning](course/12-self-evolving-new-senses/01_continual_learning.ipynb) [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/arupkumarm123/multimodal-llm-notebooks/blob/main/course/12-self-evolving-new-senses/01_continual_learning.ipynb) | class-incremental fine-tuning forgets old classes completely, mostly in the head; replay with 90 examples recovers 0.96; EWC works only task-incrementally and only with λ ≥ 1e4 | ~2 min |
| 02 | [Evolutionary search loop](course/12-self-evolving-new-senses/02_evolutionary_search.ipynb) [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/arupkumarm123/multimodal-llm-notebooks/blob/main/course/12-self-evolving-new-senses/02_evolutionary_search.ipynb) | AlphaEvolve's loop without the LLM: selection beats random search on the evaluator but programs bloat and diverge off the evaluator's points; widening the evaluator cuts true error ~50× | ~2 min |
| 03 | [New senses: smell and touch](course/12-self-evolving-new-senses/03_new_senses.ipynb) [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/arupkumarm123/multimodal-llm-notebooks/blob/main/course/12-self-evolving-new-senses/03_new_senses.ipynb) | smell as a set (Deep Sets 0.94 vs 0.53–0.82, robust to order and bigger mixtures); touch as space-time pressure maps (only 3-D conv with global pooling transfers across the pad) | ~1 min |

## Honest caveats

* **Toy data proves mechanisms, not performance.** The fusion module shows *what a fusion operator can represent*; it says little about which method wins on real data. Several notebooks show the lecture's claim failing or weakening when you test it (for example, "early fusion has more parameters" in 02 and "explicit products need less data" in 03).
* **Single seeds.** Most experiments run one seed to stay fast. Small gaps (a few points) are within noise; the exercises suggest multi-seed runs.
* **The lecture transcript was auto-generated captions.** Coefficient values quoted in the lecture are not reproduced exactly; our simulations use their own ground truth.

## Repository layout

```
COURSE.md                            full module plan
course/
  common/                            shared toy world + helpers (embedded into each notebook's setup cell)
  00-pytorch-toolkit/                built (exercises + checker + solutions)
  01-foundations-research-datasets/  built
  02-heterogeneity/                  built
  03-sequences-attention/            built
  04-fusion/                         built
  05-alignment/                      built
  06-large-multimodal-models/        built
  07-generation/                     built
  08-reasoning-rl-explainability/    built
  09-interactive-agents/             built
  10-cross-modal-transfer/           built
  11-applications/                   built
  12-self-evolving-new-senses/       built
requirements.txt
```

Notebooks are committed **with outputs** so the plots render on GitHub without running anything. Re-run them to regenerate.
