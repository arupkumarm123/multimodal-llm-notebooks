# Study roadmap

How to work through this repository alongside **Stanford CS336 "Language Modeling from Scratch"** and a few outside resources, in an order where each step makes the next one easier.

The notebooks here teach *mechanisms* on toy data that runs on a laptop CPU. That is their strength and their limit: they show why a fusion operator, a contrastive loss or a DPO update behaves the way it does, but nothing in them is large enough to show what changes at scale. CS336 and the resources below fill that gap, and the capstone project at the end is where the two meet.

All links were checked on 2026-11-29. Hour figures are **rough estimates for self-study**, not measurements; see [where this roadmap is weak](#where-this-roadmap-is-weak).

## What this repo covers, and what it leaves out

| Area | Covered here (toy scale) | Missing, and where to get it |
|---|---|---|
| Neural-net and training basics | 00 (PyTorch tutorial with checked exercises) | more depth and video walkthroughs: Karpathy's Zero to Hero (phase 0) |
| Transformers and attention | 03 | building a real, efficient LM: CS336 A1 |
| Tokenization | not covered | CS336 A1 (BPE); Zero to Hero's tokenizer lecture |
| Fusion, alignment, cross-modal transfer | 04, 05, 10 | nothing at real scale; the capstone re-tests these on a real model |
| Scaling laws | 06-01 (fit on tiny runs) | fitting under a real compute budget: CS336 A3 |
| Efficiency: MoE, quantisation | 06-04 | GPU kernels, distributed training, serving: CS336 A2, the systems reading, MLX/vLLM |
| Pretraining data | 01 (datasets, as a research tool) | turning Common Crawl into training data: CS336 A4 |
| Generation: VAE, DDPM, flow matching, CFG | 07 (2-D and 12×12 images) | the SDE theory and a latent diffusion model: MIT 6.S184 |
| Post-training: preferences, DPO, GRPO | 08 (exact solutions on tiny policies) | SFT and RL on a real LM: CS336 A5, RLHF book, TRL |
| Agents | 09 (gridworld) | tool-using LLM agents and their evaluation |
| Evaluation | 01-07, 09-03 (method) | benchmarking a real model: the capstone |

## The order

Phases follow topic dependencies, not difficulty. CS336 runs underneath most of them, because its assignments build on each other (A2, A3 and A5 reuse the model and code from A1).

### Phase 0 · Foundations (optional, 30–45 h)

Skip this if you can write a causal self-attention block and a training loop in PyTorch without looking anything up.

* **[Neural Networks: Zero to Hero](https://karpathy.ai/zero-to-hero.html)** (Andrej Karpathy; [code](https://github.com/karpathy/nn-zero-to-hero)). About 14 hours of video, from micrograd to GPT and the GPT tokenizer; plan on two to three times that to code along. Its "Activations & Gradients, BatchNorm" lecture pairs well with this repo's module 00 (notebooks 00-04 and 00-07 cover the same diagnostics as exercises).
* For the maths, keep one textbook at hand rather than reading it cover to cover: **[Understanding Deep Learning](https://udlbook.github.io/udlbook/)** (Simon J. D. Prince, free PDF and notebooks) or **[Deep Learning: Foundations and Concepts](https://www.bishopbook.com/)** (Christopher Bishop and Hugh Bishop).

### Phase 1 · Representations and the transformer (≈ 80–110 h)

| This repo | CS336 | Why together |
|---|---|---|
| 01 Challenges, research method, datasets | lectures on tokenization and architecture | 01 sets up the toy world and the research habits every later notebook uses |
| 02 Heterogeneity | | |
| 03 Sequences and attention | **A1 Basics:** BPE tokenizer, transformer, optimizer, training a small LM | 03 shows *why* attention and positional embeddings matter; A1 makes you build a real one with no scaffolding |

You can write and debug A1 on a Mac; the course page recommends checking correctness on CPU first, then using a GPU for the training runs (A1, A4 and A5).

### Phase 2 · Combining modalities and scaling (≈ 90–130 h)

| This repo | CS336 | Outside resource |
|---|---|---|
| 04 Fusion, 05 Alignment | | |
| 06 Large multimodal models (scaling laws, LLaVA-style connector, instruction tuning, MoE and quantisation, imbalance) | **A2 Systems:** profiling, FlashAttention-2 in Triton, distributed training. **A3 Scaling:** fit a scaling law and project it | **[How to Scale Your Model](https://jax-ml.github.io/scaling-book/)** (Google DeepMind) and Hugging Face's **[Ultra-Scale Playbook](https://huggingface.co/spaces/nanotron/ultrascale-playbook)** |

06-01 fits a scaling law on tiny runs and finds it over-predicts larger ones; A3 is the same exercise with real models, so do them back to back and compare how far each extrapolation holds.

**Compute warning.** A2 needs an NVIDIA GPU (Triton does not run on Apple silicon), and its distributed parts need several. A3's hosted training API is for enrolled Stanford students only; self-study students run the training themselves ([assignment README](https://github.com/stanford-cs336/assignment3-scaling/tree/main)). The [course page](https://cs336.stanford.edu/) lists cloud GPU options and prices. Budget for this before starting, or treat A2's distributed part and A3 as reading exercises.

### Phase 3 · Generation (≈ 40–60 h)

| This repo | Outside resource |
|---|---|
| 07 VAE, DDPM, flow matching, classifier-free guidance | **[MIT 6.S184: Flow Matching and Diffusion Models](https://diffusion.csail.mit.edu/)** (Peter Holderrieth and Ezra Erives, IAP 2026): course notes plus three labs, ending with a latent diffusion model built from scratch |

07 already covers the algorithms on 2-D data, so 6.S184 adds the theory (ODEs, SDEs, score matching) and the architecture that real image models use (a diffusion transformer over VAE latents). Its notes assume probability theory; the labs are where the hours go.

### Phase 4 · Post-training and reasoning (≈ 70–100 h)

| This repo | CS336 | Outside resource |
|---|---|---|
| 08 Preferences, reward hacking, GRPO, explainability | **A5 Alignment and reasoning RL:** SFT and RL on math problems; optional part 2 on DPO and safety | **[RLHF book](https://rlhfbook.com/)** (Nathan Lambert, free online) and the **[TRL docs](https://huggingface.co/docs/trl)**: [SFT](https://huggingface.co/docs/trl/sft_trainer), [DPO](https://huggingface.co/docs/trl/dpo_trainer), [GRPO](https://huggingface.co/docs/trl/grpo_trainer) trainers |

08 solves RLHF and DPO *exactly* on a 72-caption policy, so you can see the objective without sampling noise. A5 is the opposite: noisy, sampled, on a real model. Keep 08-02 (reward hacking) and 08-03 (pass@k: "sharpening vs new ability") open while doing A5, and check whether the same effects show up. A5 needs a GPU.

### Phase 5 · Agents, transfer, data, continual learning (≈ 70–100 h)

| This repo | CS336 | Outside resource |
|---|---|---|
| 09 Interactive agents | | **[Building effective agents](https://www.anthropic.com/research/building-effective-agents)** (Anthropic) and the **[Hugging Face Agents Course](https://huggingface.co/learn/agents-course/unit0/introduction)** |
| 10 Cross-modal transfer, 12 Self-evolving AI and new senses | | |
| revisit 01-06, 01-07 (datasets) | **A4 Data:** turn raw Common Crawl into pretraining data, filtering and deduplication | |

A4 is placed late because it does not depend on the other assignments, and processing even a slice of Common Crawl takes a lot of disk and time (plus a GPU for its training runs). It pairs naturally with module 01: 01 treats a dataset as something to *study*, A4 as something to *build*. Doing them months apart is a deliberate trade for a lighter early load; move A4 up if data is your main interest.

### Phase 6 · Systems and serving on your own hardware (≈ 20–40 h)

* **[MLX](https://github.com/ml-explore/mlx)**, **[mlx-lm](https://github.com/ml-explore/mlx-lm)** and **[mlx-vlm](https://github.com/Neywa-Labs/mlx-vlm)**: run, quantise and fine-tune language and vision-language models on Apple silicon.
* **[llama.cpp](https://github.com/ggml-org/llama.cpp)**: quantised inference on CPU and Metal; a good way to see 06-04's per-channel vs per-tensor quantisation in a real format.
* **[vLLM](https://github.com/vllm-project/vllm)**: the serving engine to learn for GPUs (paged attention, batching). On a Mac it runs on CPU only ([install docs](https://docs.vllm.ai/en/latest/getting_started/installation/cpu/)), so try it on a GPU notebook instead.

### Capstone · Re-test the toy findings on a real model (2–3 months, 80–150 h)

Train or fine-tune a small vision-language model, then run this repo's own experiments against it. Two routes:

* **From scratch-ish:** **[nanoVLM](https://github.com/huggingface/nanoVLM)** ([blog post](https://huggingface.co/blog/nanovlm)), a small pure-PyTorch VLM training repo. Needs a GPU for real training runs.
* **On the Mac:** fine-tune a small VLM such as **[SmolVLM-256M-Instruct](https://huggingface.co/HuggingFaceTB/SmolVLM-256M-Instruct)** with mlx-vlm (check mlx-vlm's list of supported models first).

Then ask the questions the notebooks raised, at real scale. Does the binding failure from 05-03 appear on colour/shape swaps? Does modality imbalance (06-05) show up when you ablate the image? Does projector-only training (06-02) get as far as the toy suggested? Several notebooks report a textbook claim *failing* in the toy; the capstone is where you find out whether that was the toy or the claim.

## Running habits

* **One paper a week** with half a page of notes. Start from this repo's [papers cited in the lectures](references/papers-cited.md), then the **[Hugging Face daily papers](https://huggingface.co/papers)** feed.
* **Re-run, don't just read.** Change one thing in each notebook (a seed, a size, a hyperparameter) and check whether its critical notes still hold.

## Time budget

| Block | Estimate |
|---|---|
| This repo (lectures, readings, running and modifying notebooks) | 100–150 h |
| CS336 (lectures and five assignments) | 200–300 h |
| Phase 0 (optional) | 30–45 h |
| 6.S184, RLHF book, systems reading, agents | 80–130 h |
| Capstone | 80–150 h |
| **Total** | **≈ 460–775 h** |

At 10 hours a week that is roughly 11 to 18 months; at 20 hours a week, 6 to 9 months. This is longer than "the two courses" alone (about 7 to 10 months at 10 h/week) because it includes the extras and the capstone.

**If you need a shorter path,** keep: this repo's core modules (01–07), CS336 A1 and A5, the RLHF book, and the capstone on the Mac route. That drops the GPU-heavy A2/A3, A4 and most of the systems reading, and comes to roughly 300–400 h.

## Where this roadmap is weak

* **The hours are guesses.** CS336 is a 5-unit Stanford course, and the course page warns that you will write far more code than in other classes; how long it takes depends heavily on your Python and PyTorch fluency. Track your own hours for phase 1 and rescale the rest.
* **GPU cost is real.** A2, A3 (for self-study), A4 and A5's training runs, and the nanoVLM route all need cloud GPUs. The Mac covers A1, the notebooks, 6.S184's labs at small size and the mlx-vlm capstone.
* **CS336 changes every year.** Assignment contents above are from the Spring 2026 offering. Check the handout before starting each one.
* **Pairings are by topic, not by what each assignment strictly requires.** A2 and module 06 share a theme (efficiency) but neither needs the other.
* **Links rot.** All were checked on 2026-11-29. mlx-vlm has already moved once (from `Blaizzy/mlx-vlm` to `Neywa-Labs/mlx-vlm`).
