# Course outline (proposal)

A notebook course built on the topics of **MIT MAS.S60 / 6.S985 "How to AI (Almost) Anything", Spring 2026** (Paul Liang et al., [course site](https://mit-mi.github.io/mmai-course/spring2026/), [schedule](https://mit-mi.github.io/mmai-course/spring2026/schedule/)).

This is a **companion course, not a copy**. The lectures supply the topics and readings; the notebooks are original experiments that let you see each idea work, and fail, on data small enough to run on a laptop CPU.

**Status:** modules 00 to 12 are all built, including the `04` additions.

## Design rules for every notebook

1. **Runs on CPU in about a minute or two, with no downloads, and opens directly in Google Colab** (shared code is embedded in the first cell). Synthetic or tiny procedurally generated data (shapes, toy sentences, 2-D point clouds, simulated sensors). Where a real pretrained model would make the point better, it goes in an *optional* cell at the end that is skipped if offline.
2. **Every claim gets a plot or a number** the notebook itself produced.
3. **Ends with "Critical notes"** that test the lecture's claims against the notebook's own results and say where toy evidence stops, plus exercises.
4. **Executed end to end before it is committed.** Any text that the results contradict is rewritten.

## Lecture → module map

| MIT session | Topic | Module | Video? |
|---|---|---|---|
| 1.1 | Course intro, core challenges | 01 | yes |
| 1.2 | Research tasks and datasets, intro to AI research | 01 | yes (transcript used) |
| 2.1 | AI / PyTorch tutorial | 00 | no |
| 2.2 | Data and heterogeneity, architectures | 02, 03 | yes |
| 3.2 + 4.1 | Multimodal fusion, higher-order interactions | **04 (built)** | 4.1 yes |
| 4.2 | Multimodal alignment | 05 | yes |
| 5.1 + 5.2 | Large multimodal models, MLLM tutorial | 06 | 5.1 yes |
| 6.1 + 6.2 | Multimodal generation, diffusion and flows | 07 | yes |
| 9.1 + 9.2 | Multimodal reasoning (RL), explainability | 08 | 9.1 yes |
| 10.1 + 12.2 | Multimodal interaction, agents, agent tutorial | 09 | 10.1 yes |
| 10.2 | Cross-modal transfer | 10 | yes |
| 11.1, 11.2, 12.1, 13.1, 13.2 | Manufacturing, design, prescriptive modeling, cities, transportation | 11 (applications) | **no** |
| 14.1 | Self-evolving AI | 12 | yes |
| 14.2 | AI for new senses | 12 | yes |
| 7.x, 8.x, 15.1 | Midterm, break, project presentations | (not covered) | n/a |

## Modules

Priority tags: **core** = central to understanding multimodal LLMs; **depth** = valuable but can come later; **optional** = thin source material or far from the core.

### 00 · A thorough PyTorch tutorial (session 2.1) · core for anyone new to PyTorch · ✅ built

Expanded from the one proposed notebook into a full exercise-driven module (Arup asked for a thorough PyTorch tutorial where he writes the core code himself). Exercises are empty functions with automatic checks (`ptcheck.py`); reference solutions are separate (`solutions/`); `test_exercises.py` verifies that each check rejects realistic wrong answers.

* `00-01` Tensors, shapes, broadcasting and einsum (attention written with einsum).
* `00-02` Autograd from scratch (a micrograd-style engine checked step by step against PyTorch).
* `00-03` Backprop by hand (linear, softmax-CE, LayerNorm, a whole MLP), custom `autograd.Function`, Hessian-vector products, hooks, per-sample gradients.
* `00-04` Modules, initialisation and optimisers (SGD with momentum and AdamW written to match `torch.optim`).
* `00-05` Data pipelines and training loops (MLP, CNN and a small GPT trained by one hand-written loop; exact checkpoint resumption).
* `00-06` Devices (CPU / MPS / CUDA), precision (bf16, fp16, loss scaling), memory, accumulation, checkpointing, `torch.compile`, profiling.
* `00-07` Karpathy's recipe and seven debugging drills.

**Critical notes this module raises:** PyTorch's AdamW couples weight decay to the learning rate, unlike the paper; mixed precision does not reduce optimiser memory; PyTorch's default `nn.Linear` init is neither Xavier nor Kaiming; gradient accumulation is not exact with BatchNorm; a "complete" checkpoint missed the DataLoader's own generator; `torch.compile` and bfloat16 speed-ups are hardware-specific and are measured, not assumed.

### 01 · Core challenges, research method and datasets (sessions 1.1, 1.2) · core · ✅ built

Expanded at Arup's request into a deeper dive on datasets and on bottom-up vs top-down research. Checked against the session 1.2 transcript ("Multimodal Research Tasks"): research method at 4:33–15:10, datasets from 15:18.

**What the lecture means by the two routes** (an earlier draft of this outline had them partly reversed):
* **Bottom-up discovery:** start from what the field does today. Run the state of the art on a dataset or application you care about, find where it fails, fix that limitation. Safer and nearly guaranteed to make progress, but often incremental.
* **Top-down research:** start from a bigger vision of where the field is going, then break it into achievable steps. Favours bigger ideas, but is riskier and can drift away from what anyone needs.

Notebooks:
* `01-01` **The six core challenges** (representation, alignment, reasoning, generation, transference, quantification), each as a 10-line toy demo.
* `01-02` **Modalities as elements, and the shared toy world.** The lecture's schematic (language = sequence of words, vision = objects or frames, sensors = time series) made concrete: a procedural "shapes + captions + sensor signal" dataset that later modules reuse, shipped with a datasheet saying what was sampled, how labels were made and which biases were planted.
* `01-03` **Research questions and falsifiable hypotheses.** Rewriting open questions ("how does X compare…?", "why does…?") into yes/no questions with a hypothesis that an experiment could prove wrong. Then the lecture's own example, run in miniature: *does image-text alignment emerge without being trained for, as models get wider?* and *is alignment a reliable indicator of performance?* Train separate image and text encoders of increasing width on the toy world, measure cross-modal alignment (mutual nearest neighbours) against task accuracy, and see which hypothesis survives.
* `01-04` **A bottom-up project, worked end to end (smell sensors).** A simulated electronic nose (12 substances in 4 families, 8 gas sensors, temperature and humidity). Reproduce a standard 1-D CNN baseline, analyse its errors (confusion matrix, accuracy by temperature, learning curve), state a yes/no hypothesis (*does fusing the environment as its own modality reduce confusions between similar substances?*) and test it with the same tuning budget for every model.
* `01-05` **A top-down project, worked end to end.** Start from the vision the lecture highlights, *one omnimodal model for every modality*, break it into steps with milestones, and build steps 1–3: a common token interface (image patches, words, signal windows), one shared transformer, and modality dropout so any subset of modalities works. Evaluated MultiBench-style on four tasks against specialist models.
* `01-06` **The dataset landscape.** A navigable table of the datasets in the lecture, grouped the way it groups them: new modalities (e.g. MIMIC, smell, touch, manufacturing), general fusion benchmarks (MultiBench), reasoning and compositionality (VQA, NLVR, Winoground, ScienceQA), agents (WebArena, VisualWebArena, OS-Atlas), social intelligence (MELD, Social-IQ) and embodied AI (R2R, EPIC-Kitchens, Ego4D, Open X-Embodiment). For each: modalities, size, task, a good first research question to try on it, and how to get started.
* `01-07` **Getting to know a dataset.** A practical first-day checklist: modality coverage, class balance, how splits were made, and **unimodal baselines**, which tell you how much each modality contributes and which research questions the dataset is best suited for. Plus a Winoground-style compositionality probe on the toy world (swap "red square left of blue circle" for its reverse).
* `01-08` **What is the model actually using?** Plant a background-colour cue in the toy world, train, then test on a split without it, to learn the standard technique for checking which features a model relies on.
* `01-09` *Optional, needs internet, not built yet:* run the `01-07` routine on a small public sample of one real dataset.

**Critical notes this module will raise:**
* Yes/no research questions are easy to verify, but they also make it easy to ask small questions. "Does method A beat method B on benchmark C?" is well posed and can still be uninteresting; the notebook pairs each well-posed question with *why the answer would matter*.
* The bottom-up route is called "safe" in the lecture, but it is safe only if the baseline is run fairly. Under-tuned baselines are the most common way bottom-up papers overstate a gain, so `01-04` tunes the baseline with the same budget as the fix.
* `01-06` presents each dataset constructively: what it is good for and how to start using it. The real datasets are too large to train on here, so the toy world stands in for them in the hands-on notebooks.

### 02 · Heterogeneity (session 2.2) · core · ✅ built
* `02-01` Dimensions of heterogeneity: element type, structure, noise, relevance, measured on the toy world's modalities.
* `02-02` Inductive biases by data type: an MLP vs a CNN on shifted images (translation equivariance), Deep Sets on point sets (permutation invariance), message passing on a small graph.

### 03 · Sequences and attention (session 2.2) · core · ✅ built
* `03-01` Attention from scratch: additive (Bahdanau) vs dot-product attention, visualised alignment matrices on a toy translation task.
* `03-02` A tiny transformer and a tiny ViT: patches as tokens, what positional embeddings buy you, attention maps.

### 04 · Multimodal fusion (sessions 3.2, 4.1) · core · ✅ built
* `04-01` … `04-06` Redundancy / uniqueness / synergy, early vs late, additive vs multiplicative, bilinear and tensor, low-rank, gated and shifting fusion.
* `04-07` Measuring interactions: discrete PID (BROJA solved by mirror descent, compared with MMI) on gates and toy data, a shuffled-label bias control, and the EMAP projection test.
* `04-08` Early-fusion foundation models in miniature: one token stream (Chameleon-style) vs modality experts (MoMa-style) vs late fusion on a binding-trap VQA task, plus a summary-bottleneck test.

### 05 · Alignment (session 4.2) · core
* `05-01` Contrastive learning from scratch: InfoNCE / CLIP loss on the toy world, temperature, batch size, zero-shot classification with prompt ensembles, and compositional generalisation (a held-out combination composes; correlated attributes do not).
* `05-02` What alignment keeps: cross-modal contrastive learning rewards only shared information and drops unique information under capacity pressure; a within-modality (augmentation) term keeps it.
* `05-03` Attribute binding: bag-of-words is at chance on colour/shape swap tests. The "it needs hard negatives" explanation is tested as a hypothesis (it fails in the toy: an order-aware encoder binds anyway), and hard negatives help only the swap type they were built from.
* `05-04` Representation similarity: CKA and mutual k-NN with chance levels and controls; a toy test of the Platonic representation hypothesis where similarity tracks shared supervision.

### 06 · Large multimodal models (sessions 5.1, 5.2) · core
* `06-01` Scaling laws in miniature: fit a Chinchilla-style law on small runs and check it against bigger ones (it over-predicted by 38–78%; the fitted floor E was 3× too high), with a bootstrap band.
* `06-02` Connecting vision to a language model (LLaVA-style): frozen vision encoder, projector, frozen tiny LM; grid vs pooled tokens, linear vs MLP projector, random-encoder and shuffled-image controls, then unfreezing the LM.
* `06-03` Visual instruction tuning: projector only vs LoRA vs zero-initialised adapter (LLaMA-Adapter style) vs full fine-tuning, compared on accuracy, trainable parameters and forgetting, each with its own validated learning rate.
* `06-04` Efficiency: top-1 mixture of experts with and without a load-balancing loss (routing collapse), and post-training weight quantisation per tensor vs per channel, with an outlier filter.
* `06-05` Modality imbalance: the faster-learned modality starves the other encoder; modality dropout, unimodal auxiliary losses and OGM-GE-style gradient modulation over 3 seeds.

### 07 · Multimodal generation (sessions 6.1, 6.2) · core
* `07-01` VAEs on 2-D data: the reconstruction vs KL trade-off over a β sweep, from a faithful autoencoder that generates badly to posterior collapse.
* `07-02` Diffusion (DDPM) from scratch on 2-D data: linear vs cosine schedules, ancestral DDPM vs few-step DDIM, and why clipping the predicted x₀ matters.
* `07-03` Flow matching from scratch, side by side with diffusion at equal step counts, plus one round of reflow (rectified flow) for straight paths.
* `07-04` Text-conditioned toy images with classifier-free guidance: what the guidance scale trades between prompt adherence, diversity and saturation.

### 08 · Reasoning, RL and explainability (sessions 9.1, 9.2) · depth
* `08-01` Learning from preferences: a Bradley–Terry reward model from simulated pairwise comparisons, then exact RLHF vs DPO on a 72-caption captioning policy, across KL penalties.
* `08-02` Reward hacking: a small labeller bias becomes a reward-model bias; true utility peaks and then falls with optimisation pressure while the proxy stays high; DPO inherits the same bias.
* `08-03` RL with verifiable rewards on two-digit addition: REINFORCE, batch baseline and GRPO group baselines; RL vs supervised learning with all answers; pass@k to test "sharpening vs new ability".
* `08-04` Explaining a multimodal model: gradient × input, integrated gradients (with completeness check) and modality ablation with two baselines; where they disagree, and the weight-randomisation sanity check.

### 09 · Interactive agents (sessions 10.1, 12.2) · depth · ✅ built
* `09-01` A vision-language-action toy: picture + instruction → action in a gridworld. Behaviour cloning, a language-blind baseline, compositional generalisation to held-out colour–shape goals (early fusion, FiLM, factorised scoring), and a DAgger test that separates covariate shift from a generalisation gap.
* `09-02` Search for agents: greedy policy vs depth-limited lookahead with a learned value, success vs model calls, and a noisy-oracle study showing the stop decision is the bottleneck.
* `09-03` Evaluating agents: success vs step budget for two agents, train–test leakage, lenient success checkers, and how many tasks are needed to separate two agents (paired bootstrap, seed variance).

### 10 · Cross-modal transfer (session 10.2) · depth · ✅ built
* `10-01` Co-learning: an image teacher helps a signal model with 12–90 labels through paired data (distillation, and contrastive pretraining with no labels); transfer fails, and hurts, on information only the signal has; per-scene vs task-level guards.
* `10-02` Self-training vs co-training across modalities, with a shortcut only one view sees and a shortcut both views share; pseudo-label accuracy and agreement as diagnostics.
* `10-03` Multitask over modalities: alone-vs-together comparison (no transfer without pairing), a planted label-convention conflict, and gradient cosine as a cheap detector.

### 11 · Applications (sessions 11.1–13.2) · optional · ✅ built
No public materials exist for these sessions, so the topics are my own choice and each notebook says so.
* `11-01` Multisensor fusion: GPS + accelerometer with a Kalman filter vs a GRU (data needed, behaviour under sensor and route changes, the one-number fix for a known change).
* `11-02` City traffic nowcasting on a grid: history, interpolation of speeds vs of anomalies, a CNN trained self-supervised on hidden readings vs an oracle CNN; incidents, rain, road type and sensor-network changes.
* `11-03` Prescriptive modelling: newsvendor ordering with predict-then-optimise vs decision-focused training (wrong model, right model, changed costs), and a confounded preventive-maintenance log analysed naively, with adjustment, and against a small randomised trial.

### 12 · Self-evolving AI and new senses (sessions 14.1, 14.2) · depth · ✅ built
* `12-01` Continual learning: class- vs task-incremental forgetting, replay (buffer-size sweep) and EWC (strength sweep), and a linear probe showing the forgetting is mostly in the head.
* `12-02` An evolutionary search loop (AlphaEvolve in miniature): random search vs hill climbing vs evolution on symbolic regression; evaluator score vs true error, bloat, a wider evaluator and a size penalty.
* `12-03` New senses: smell as a set of molecules (concatenation, sum, Deep Sets, set attention; reordering and bigger mixtures) and touch as pressure maps over time (time averaging, MLP, CNN + GRU, 3-D conv; transfer across the pad).

## Size and suggested build order

About 53 notebooks in total. Suggested order: **01 (research method and datasets first, as Arup asked) → 02/03 → 05 → 06 → 07**, which completes the core path, then the `04` additions, then 08, 09, 10 and 12, with 11 last.

## Known weaknesses of this plan

* **Toy scale.** Modules 06 and 07 teach mechanisms with models a few thousand times smaller than real ones. Behaviours that only appear at scale (in-context learning, emergent grounding) will not show up and the notebooks will say so instead of faking them.
* **Module 11 has no lecture videos and no listed readings.** Its notebooks would be built from the topic titles alone, so they reflect my choice of content, not the course's.
* **Not every lecture has a public video** (2.1, 3.2, 5.2, 9.2, 11.x–13.x are slides only). The mapping relies on titles and readings for those.
* **Readings are large.** Many sessions list 5 to 15 papers. Each notebook will cite the one or two it actually implements, not the whole list.
