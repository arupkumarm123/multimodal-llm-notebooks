# Papers cited in the lectures

Every paper that MIT MAS.S60 / 6.S985 *How to AI (Almost) Anything* (Spring 2026) cites, with a short summary of each. Papers are grouped by the **first** session that cites them; later sessions are listed on the entry.

Each entry gives title, first author, venue and year, a link, the sessions that cite it, and a 3-5 line summary. Where the paper's method or claims deserve scrutiny, a **Critical note** follows. Those notes are our reading, not the lecture's. Use them as starting points for your own checks, not as verdicts.

## Where this list comes from

* **R (reading):** the session's reading list on the [course schedule](https://mit-mi.github.io/mmai-course/spring2026/schedule/), read on 2026-11-29.
* **S (slides):** citations printed on the lecture slides, in the course's `[Author et al., Title. Venue Year]` format. We extracted the text of every slide deck that had text (20 of 23 decks).
* **T (talk):** papers the speaker described without a slide citation, identified from the Lecture 1.2 and 4.1 transcripts (for example the alignment and DRPO examples in 1.2, which appear on the slides only as screenshots).

**Coverage limits, so you know what is missing:**
* The decks for 11.1 (manufacturing), 11.2 (design) and 12.2 (agents tutorial) would not parse as PDFs, so their citations are not here.
* Decks 9.2 (explainability), 12.1 (prescriptive modelling), 13.1 (cities) and 13.2 (transportation) contained no citations in the bracket format. Some may cite papers inside images or in another format that our extraction missed.
* Citations that exist only inside slide images (figures, screenshots of papers) are not captured, except the ones the speaker named in the two transcripts we have.

**How links were checked:** arXiv IDs were matched by title through arXiv and OpenAlex; DOIs come from OpenAlex. Links marked **(unverified)** could not be confirmed from this environment. A few course-site links are wrong; those are flagged below and in this table:

| Reading (session) | Link on the course site | What it actually points to | Correct link |
|---|---|---|---|
| Scaling Instruction-Finetuned Language Models (5.1) | arxiv.org/abs/2106.09685 | LoRA (duplicate of another reading) | [arXiv 2210.11416](https://arxiv.org/abs/2210.11416) |
| LLaVA-Med (10.2) | arxiv.org/abs/2303.00915v3 | BiomedCLIP, a different paper | [arXiv 2306.00890](https://arxiv.org/abs/2306.00890) |
| Unraveling the Connections Between Flow Matching and Diffusion Probabilistic Models (6.2) | arxiv.org/abs/2311.07625 | an RNN activity-sparsity paper | not found; **(unverified)** |
| Platonic Representation Hypothesis, CLIP, DINO, MoMa, etc. | `arxiv.org/pdf/...` links | correct papers (PDF links) | abstract pages used below |

Slide titles were sometimes shortened; titles below follow the paper. Where the slide's venue and the paper's record disagree, we give the paper's.

## Contents

[1.1 Course introduction](#11-course-introduction) · [1.2 Multimodal research tasks and datasets](#12-multimodal-research-tasks-and-datasets) · [2.1 AI tutorial](#21-ai-tutorial) · [2.2 Data and heterogeneity](#22-data-and-heterogeneity) · [3.2 Multimodal fusion](#32-multimodal-fusion) · [4.1 More multimodal fusion](#41-more-multimodal-fusion) · [4.2 Multimodal alignment](#42-multimodal-alignment) · [5.1 Large multimodal models](#51-large-multimodal-models) · [5.2 Multimodal LLMs tutorial](#52-multimodal-llms-tutorial) · [6.1 Multimodal generation](#61-multimodal-generation) · [6.2 Modern generative AI](#62-modern-generative-ai) · [9.1 Multimodal reasoning](#91-multimodal-reasoning) · [10.1 Multimodal interaction and agents](#101-multimodal-interaction-and-agents) · [10.2 Cross-modal transfer](#102-cross-modal-transfer) · [14.1 Self-evolving AI](#141-self-evolving-ai) · [14.2 AI for new senses](#142-ai-for-new-senses)

Session 7.1 (midterm review) only re-cites earlier papers; its citations are folded into the entries above it.

---

## 1.1 Course introduction

### Foundations and Trends in Multimodal Machine Learning: Principles, Challenges, and Open Questions
Liang, Zadeh, Morency · ACM Computing Surveys 2024 · [arXiv 2209.03430](https://arxiv.org/abs/2209.03430) · R 1.1, R 1.2, S 5.1, S 14.2

The course's backbone survey. It frames multimodal data by three principles (heterogeneity, connections, interactions) and organises the field into six challenges: representation, alignment, reasoning, generation, transference and quantification, each with a taxonomy of approaches and open problems. Read it first; most later lectures are a chapter of it.
**Critical note:** the taxonomy is a lens, not a theory: many real methods fall into several boxes, and the "interactions" principle is defined informally here (made precise later in the PID paper, session 4.1).

### Multimodal Machine Learning: A Survey and Taxonomy
Baltrušaitis, Ahuja, Morency · IEEE TPAMI 2019 · [arXiv 1705.09406](https://arxiv.org/abs/1705.09406) · R 1.1

The earlier, widely cited survey that introduced the five-challenge taxonomy (representation, translation, alignment, fusion, co-learning). Good for seeing how the field was organised before large pretrained models, and for the classic pre-2017 literature.

### Representation Learning: A Review and New Perspectives
Bengio, Courville, Vincent · IEEE TPAMI 2013 · [arXiv 1206.5538](https://arxiv.org/abs/1206.5538) · R 1.1, R 1.2

The standard review of why learned representations work: priors such as smoothness, multiple explanatory factors, hierarchy and disentanglement, and the probabilistic, autoencoder and manifold views of feature learning. Background for every "representation" discussion in the course.
**Critical note:** written before the scale era; some favoured priors (for example disentanglement as a goal) have not held up as reliably useful in practice.

### Making Sense of Vision and Touch: Self-Supervised Learning of Multimodal Representations for Contact-Rich Tasks
Lee et al. · ICRA 2019 · [arXiv 1810.10191](https://arxiv.org/abs/1810.10191) · S 1.1, S 2.2

Learns a joint representation of vision, force/torque and proprioception with self-supervised objectives (predicting contact and whether streams are time-aligned), then uses it for reinforcement learning of a peg-insertion task. Shows that touch adds information vision lacks for contact-rich manipulation.
**Critical note:** evaluated on a narrow family of insertion tasks on one robot setup; generalisation to other contact tasks is argued more than shown.

### VideoPoet: A Large Language Model for Zero-Shot Video Generation
Kondratyuk et al. · ICML 2024 · [arXiv 2312.14125](https://arxiv.org/abs/2312.14125) · S 1.1, S 14.1

A decoder-only transformer that generates video (and audio) by predicting discrete tokens from image, video and audio tokenizers, trained on a mix of tasks (text-to-video, inpainting, stylisation). The point for this course: one LLM-style model handling several modalities as token streams.
**Critical note:** large closed model with mostly qualitative and human-preference evaluation; hard to separate the effect of the architecture from that of the data.

### Developing ICU Clinical Behavioral Atlas Using Ambient Intelligence and Computer Vision
Dai et al. · NEJM AI 2025 · [doi:10.1056/AIoa2400590](https://doi.org/10.1056/AIoa2400590) · S 1.1

Uses ambient cameras and computer vision in intensive care units to measure patient and staff behaviours (for example mobility and care activities) continuously, building an "atlas" of ICU behaviour. An example of new sensing modalities in health. (Slide title: "Clinical Behavioral Atlas".)
**Critical note:** ambient video in clinical settings raises privacy and consent questions; check how labels were validated against clinical ground truth before relying on derived measures.

### OpenFace 3.0: A Lightweight Multitask System for Comprehensive Facial Behavior Analysis
Hu, Mathur, Liang, Morency · FG 2025 · [arXiv 2506.02891](https://arxiv.org/abs/2506.02891) · S 1.1

An open-source toolkit with one lightweight multitask model for facial landmarks, action units, eye gaze and facial emotion, trained across varied populations, poses and lighting. A practical tool for extracting visual features from people in video.
**Critical note:** facial-expression-to-emotion mapping is contested in affective science; treat "emotion" outputs as expression labels, not inner states.

### Advancing Social Intelligence in AI Agents: Technical Challenges and Open Questions
Mathur, Liang, Morency · EMNLP 2024 · [arXiv 2404.11023](https://arxiv.org/abs/2404.11023) · S 1.1, S 1.2

A position paper on building socially intelligent agents: perceiving social signals, social reasoning, theory of mind, multi-party interaction and long-term relationships. It lists technical challenges (ambiguity, context, multimodality, evaluation) and open questions.
**Critical note:** a roadmap, so its claims are about what should be studied; there are no experiments to check.

### WebArena: A Realistic Web Environment for Building Autonomous Agents
Zhou et al. · ICLR 2024 · [arXiv 2307.13854](https://arxiv.org/abs/2307.13854) · S 1.1, S 1.2, S 10.1

Self-hosted replicas of shopping, forum, content-management and GitLab sites plus tools, with 812 long-horizon tasks checked by functional evaluators. At release the best GPT-4 agent succeeded on about 14% of tasks versus 78% for people.
**Critical note:** text/HTML observation only; some tasks have ambiguous or brittle success checks, so small differences between agents may be evaluator noise.

### VideoWebArena: Evaluating Long Context Multimodal Agents with Video Understanding Web Tasks
Jang et al. · ICLR 2025 · [arXiv 2410.19100](https://arxiv.org/abs/2410.19100) · S 1.1, S 1.2, S 10.1

Extends the WebArena family with tasks that require understanding tutorial videos (skill retention and factual retention), testing whether agents can use long video context to act. Models fall well short of humans.

---

## 1.2 Multimodal research tasks and datasets

Most of this session's citations are **dataset papers**; their research opportunities are written up in [datasets-lecture-1.2.md](datasets-lecture-1.2.md). Summaries here are about the papers themselves.

### Machine learning: Trends, perspectives, and prospects
Jordan, Mitchell · Science 2015 · [doi:10.1126/science.aaa8415](https://www.science.org/doi/abs/10.1126/science.aaa8415) · R 1.2

A short overview of machine learning for a general scientific audience: supervised, unsupervised and reinforcement learning, the role of data and computation, and open issues such as privacy, causality and human-in-the-loop systems. Context for the "how to do AI research" part of the lecture.

### Geometric Deep Learning: Grids, Groups, Graphs, Geodesics, and Gauges
Bronstein, Bruna, Cohen, Veličković · arXiv 2021 · [arXiv 2104.13478](https://arxiv.org/abs/2104.13478) · R 1.2, R 2.2, S 2.2, S 7.1

A unifying "proto-book" that derives CNNs, GNNs, transformers, Deep Sets and others from symmetry: each architecture is equivariant or invariant to a group acting on its domain (grids, sets, graphs, manifolds). Used in session 2.2 to explain inductive biases per modality.
**Critical note:** elegant but prescriptive; whether built-in symmetry still helps at large scale is an empirical question (see *Does equivariance matter at scale?*, session 4.2).

### Understanding the Emergence of Multimodal Representation Alignment
Tjandrasuwita, Ekbote, Ziyin, Liang · ICML 2025 · [arXiv 2502.16282](https://arxiv.org/abs/2502.16282) · T 1.2, R 4.2

The lecture's example of **good research questions**: (1) when and why does alignment emerge implicitly between independently trained unimodal models, and (2) is alignment a reliable indicator of performance? The empirical answer is that both depend on data characteristics such as how much information the modalities share and how they interact; alignment does not always track performance.
**Critical note:** conclusions rest on a particular alignment metric (nearest-neighbour overlap) and on synthetic plus a few real settings; a different metric could shift the picture. Notebook `01-03` in this repo replicates the question in miniature.

### The Platonic Representation Hypothesis
Huh, Cheung, Wang, Isola · ICML 2024 · [arXiv 2405.07987](https://arxiv.org/abs/2405.07987) · T 1.2, R 4.2, S 4.2

Argues that representations learned by different models and modalities are converging towards a shared statistical model of reality, citing rising alignment (mutual nearest neighbours) between vision and language models as they get larger and better. This is the "surprising finding" the lecture contrasts with explicit alignment.
**Critical note:** the evidence is correlational and metric-dependent, and "convergence" is extrapolated from moderate alignment scores; the 2025 emergence paper above finds the trend is not universal.

### QoQ-Med: Building Multimodal Clinical Foundation Models with Domain-Aware GRPO Training
Dai, Chen, Ekbote, Liang · NeurIPS 2025 · [arXiv 2506.00711](https://arxiv.org/abs/2506.00711) · T 1.2, S 9.1, S 10.1

Introduces QoQ-Med (7B/32B), a clinical model over images, time series and text, trained with **DRPO** (Domain-aware Relative Policy Optimization), which rescales GRPO rewards by domain rarity and modality difficulty so frequent domains do not dominate. Reports a 43% average macro-F1 gain over other critic-free RL methods on visual domains. In the lecture this is the example of **not-so-good research questions** ("How does DRPO compare...?").
**Critical note:** the instructor's own critique applies: open-ended RQs make it hard to tell what would falsify the claim. Also check that baselines got equal tuning and that the reward rescaling is not simply upweighting the test-heavy domains.

### DeepSeekMath: Pushing the Limits of Mathematical Reasoning in Open Language Models
Shao et al. · arXiv 2024 · [arXiv 2402.03300](https://arxiv.org/abs/2402.03300) · T 1.2

Introduces **GRPO** (Group Relative Policy Optimization), the critic-free RL method the lecture names: sample a group of answers per question and use their normalised rewards as the advantage, removing the value network of PPO. Paired with a large math pretraining corpus, it lifted open-model math scores.
**Critical note:** much of the gain comes from data (120B math tokens); GRPO's own contribution is cleaner to see in later ablations than in this paper.

### CLIMB: Data Foundations for Large Scale Multimodal Clinical Foundation Models
Dai et al. · ICML 2025 · [arXiv 2503.07667](https://arxiv.org/abs/2503.07667) · S 1.2, S 9.1

Unifies 44 public clinical datasets (4.51M patient samples, 19 TB) across 2-D imaging, 3-D video, time series, graphs and paired data, with loaders and benchmarks. Shows multitask pretraining helps under-studied domains (up to 29% on ultrasound, 23% on ECG).
**Critical note:** pooled benchmarks inherit each source's label definitions and splits; check for patient overlap across member datasets before trusting transfer gains.

### SmellNet: A Large-scale Dataset for Real-world Smell Recognition
Feng et al. · ICLR 2026 · [arXiv 2506.00239](https://arxiv.org/abs/2506.00239) · S 1.1, S 1.2, R 14.2, S 14.2

Low-cost gas and chemical sensors record about 828,000 time-series points over 50 substances and 43 fixed-ratio mixtures (68 hours), the largest open sensor-olfaction dataset at release. Baselines include sequence models and models that use gas-chromatography data as a second modality. (The slides quote an earlier version: over 300,000 points and 50 hours.)
**Critical note:** sensors drift with temperature, humidity and time; check that train and test recordings are separated in time, or accuracy may reflect session effects rather than smell.

### OpenTouch: Bringing Full-Hand Touch to Real-World Interaction
Song et al. · arXiv 2025 · [arXiv 2512.16842](https://arxiv.org/abs/2512.16842) · S 1.2, R 14.2, S 14.2

The first in-the-wild egocentric dataset with synchronised video, full-hand tactile maps and hand pose: 5.1 hours and 2,900 annotated clips, with retrieval and classification benchmarks. Touch proves a compact, strong cue for grasp understanding and improves cross-modal alignment.
**Critical note:** "large-scale" is relative to touch datasets; 5.1 hours is small by vision standards, so benchmark variance across splits matters.

### MultiBench: Multiscale Benchmarks for Multimodal Representation Learning
Liang et al. · NeurIPS 2021 (Datasets & Benchmarks) · [arXiv 2107.07502](https://arxiv.org/abs/2107.07502) · T 1.2, S 14.2

Fifteen datasets, ten modalities, twenty tasks across six areas (affect, health, robotics, finance, HCI, multimedia), with a standard pipeline for training and evaluating fusion methods on performance, complexity and robustness. Its main finding: methods that win in one area often do not transfer.
**Critical note:** many member datasets are small and pre-featurised, which favours light fusion models and may under-represent end-to-end pretrained encoders.

### MultiBench++: A Unified and Comprehensive Multimodal Fusion Benchmarking Across Specialized Domains
Xue et al. · AAAI 2026 · [arXiv 2511.06452](https://arxiv.org/abs/2511.06452) · T 1.2

A larger fusion benchmark across specialised domains with a unified evaluation standard, motivated by fusion methods being tested on too few datasets. Note it comes from a different group than MultiBench, despite the name.

### HEMM: Holistic Evaluation of Multimodal Foundation Models
Liang et al. · NeurIPS 2024 (Datasets & Benchmarks) · [arXiv 2407.03418](https://arxiv.org/abs/2407.03418) · T 1.2

Evaluates multimodal foundation models along basic skills (interactions, alignment, reasoning, knowledge), information flow (querying, translation, editing, fusion) and real-world use cases across many datasets. Finds that tasks needing cross-modal interaction and external knowledge are hardest.
**Critical note:** model rankings in broad benchmarks drift quickly as models change; use HEMM's dimension breakdown more than its leaderboard.

### Microsoft COCO: Common Objects in Context
Lin et al. · ECCV 2014 · [arXiv 1405.0312](https://arxiv.org/abs/1405.0312) · T 1.2

About 330K images (120K captioned in the lecture's count) of everyday scenes with instance segmentations for 80 categories; the captions set (five per image) became the standard captioning and retrieval benchmark.

### VQA: Visual Question Answering
Antol et al. · ICCV 2015 · [doi:10.1109/ICCV.2015.279](https://doi.org/10.1109/ICCV.2015.279) (journal version: [arXiv 1505.00468](https://arxiv.org/abs/1505.00468)) · T 1.2

Free-form, open-ended questions about COCO images and abstract scenes with ten human answers each, establishing VQA as a task. Strong language priors meant text-only baselines did surprisingly well, which motivated VQA v2 (session 14.1).

### TVQA: Localized, Compositional Video Question Answering
Lei et al. · EMNLP 2018 · [arXiv 1809.01696](https://arxiv.org/abs/1809.01696) · T 1.2

152.5K multiple-choice questions over 21.8K clips from six TV shows, with subtitles and timestamps localising the relevant moment. Questions are compositional ("what was X doing when Y happened?"), requiring both dialogue and visual grounding.
**Critical note:** subtitles alone answer a large share of questions, so report subtitle-only and video-only baselines.

### MovieQA: Understanding Stories in Movies through Question-Answering
Tapaswi et al. · CVPR 2016 · [arXiv 1512.02902](https://arxiv.org/abs/1512.02902) · T 1.2

About 15K multiple-choice questions over 408 movies with video clips, plots, subtitles, scripts and described video service, testing story-level understanding.

### A Corpus of Natural Language for Visual Reasoning (NLVR)
Suhr et al. · ACL 2017 · [doi:10.18653/v1/P17-2034](https://doi.org/10.18653/v1/P17-2034) · T 1.2

Sentences paired with synthetic images of coloured shapes and towers; the task is to judge truth. The procedural images make it possible to require counting, comparison and spatial relations.

### A Corpus for Reasoning About Natural Language Grounded in Photographs (NLVR2)
Suhr et al. · ACL 2019 · [arXiv 1811.00491](https://arxiv.org/abs/1811.00491) · T 1.2

The same true/false task over pairs of real photographs (107K examples), with sentences written to contrast the two images, which demands reasoning over sets, counts and comparisons.

### Winoground: Probing Vision and Language Models for Visio-Linguistic Compositionality
Thrush et al. · CVPR 2022 · [arXiv 2204.03162](https://arxiv.org/abs/2204.03162) · T 1.2, S 9.1

400 expert-made examples of two images and two captions containing the same words in different orders. Models at the time scored near or below chance on the group metric while humans scored highly.
**Critical note:** later work found some items need skills beyond compositionality (unusual images, small details, ambiguous captions), so low scores mix several failure causes.

### On the Measure of Intelligence (ARC)
Chollet · arXiv 2019 · [arXiv 1911.01547](https://arxiv.org/abs/1911.01547) · T 1.2

Argues intelligence should be measured as skill-acquisition efficiency over a scope of tasks given priors and experience, not as skill at fixed tasks, and introduces the Abstraction and Reasoning Corpus (ARC) of grid puzzles as a benchmark in that spirit. The lecture's Q&A cites ARC-AGI as a compositional benchmark people may overfit.

### PuzzleWorld: A Benchmark for Multimodal, Open-Ended Reasoning in Puzzlehunts
Li et al. · ICLR 2026 · [arXiv 2506.06211](https://arxiv.org/abs/2506.06211) · S 1.2

667 puzzle-hunt problems (the lecture says about 500) with final answers, detailed reasoning traces and cognitive-skill labels. Open-ended: the model must discover what the puzzle is asking from multimodal clues. Frontier models solve few puzzles; traces support fine-grained error analysis and training on reasoning steps.

### Learn to Explain: Multimodal Reasoning via Thought Chains for Science Question Answering (ScienceQA)
Lu et al. · NeurIPS 2022 · [arXiv 2209.09513](https://arxiv.org/abs/2209.09513) · S 1.2

About 21K multiple-choice science questions (many with images) annotated with lectures and explanations. Training models to generate the explanation (a chain of thought) before the answer improved accuracy, an early multimodal chain-of-thought result.
**Critical note:** many questions are answerable from text alone; check image-required subsets when claiming multimodal reasoning.

### WebQA: Multihop and Multimodal QA
Chang et al. · CVPR 2022 · [arXiv 2109.00590](https://arxiv.org/abs/2109.00590) · T 1.2

Open-domain questions whose answers require retrieving and combining web images and text snippets, then answering in a full sentence. Evaluates both source selection and answer fluency/accuracy.

### VisualWebArena: Evaluating Multimodal Agents on Realistic Visual Web Tasks
Koh et al. · ACL 2024 · [arXiv 2401.13649](https://arxiv.org/abs/2401.13649) · S 1.2, R 10.1, S 10.1

910 tasks on self-hosted classifieds, shopping and Reddit sites that need visual understanding (images in the task or on the page). Introduces Set-of-Marks prompting for multimodal agents; the best agent reached about 16% versus 89% for humans.

### OS-ATLAS: A Foundation Action Model for Generalist GUI Agents
Wu et al. · ICLR 2025 · [arXiv 2410.23218](https://arxiv.org/abs/2410.23218) · S 1.2, R 10.1, S 10.1

Releases a large cross-platform GUI grounding corpus (millions of GUI elements across Windows, Linux, macOS, Android and web) and an open action model trained on it, improving grounding and agent benchmarks over prior open models.
**Critical note:** grounding accuracy is the main gain; end-to-end task success on long tasks improves less, so read results by task type.

### MimeQA: Towards Socially-Intelligent Nonverbal Foundation Models
Li, Tjandrasuwita, Fung, Solar-Lezama, Liang · NeurIPS 2025 · [arXiv 2502.16671](https://arxiv.org/abs/2502.16671) · S 1.2

About 8 hours of YouTube mime clips with QA across three levels (grounding imaginary objects, scene-level temporal reasoning, global social judgement). Video LLMs score far below humans, often answering from language priors rather than the gestures.

### Human Behavior Atlas: Benchmarking Unified Psychological and Social Behavior Understanding
Ong et al. · ICLR 2026 · [arXiv 2510.04899](https://arxiv.org/abs/2510.04899) · S 1.2

A unified benchmark of over 100,000 samples across text, audio and video covering affective states, cognitive states, pathologies and social processes, built to train and evaluate one foundation model across behavioural tasks rather than many task-specific ones. (Slide subtitle differs from the paper's.)
**Critical note:** labels for pathologies come from heterogeneous sources and clinical definitions; treat cross-task scores with care.

### OpenVLA: An Open-Source Vision-Language-Action Model
Kim et al. · CoRL 2024 · [arXiv 2406.09246](https://arxiv.org/abs/2406.09246) · S 1.2, R 10.1, S 10.1

A 7B vision-language-action model (Llama 2 with DINOv2 + SigLIP vision) trained on 970K robot episodes from Open X-Embodiment, outputting discretised actions. Beats the larger closed RT-2-X on many manipulation tasks and supports LoRA fine-tuning to new robots.
**Critical note:** discretised action tokens and single-frame inputs limit dexterous, high-frequency control; evaluations are on a limited set of robots and scenes.

### Multimodal Language Analysis in the Wild: CMU-MOSEI Dataset and Interpretable Dynamic Fusion Graph
Zadeh et al. · ACL 2018 · [doi:10.18653/v1/P18-1208](https://doi.org/10.18653/v1/P18-1208) · T 1.2

Releases CMU-MOSEI (23,453 video segments, 1,000 speakers, sentiment and six emotions) and the Dynamic Fusion Graph, a fusion model whose graph of unimodal, bimodal and trimodal nodes can be inspected to see which interactions it uses.

### MELD: A Multimodal Multi-Party Dataset for Emotion Recognition in Conversations
Poria et al. · ACL 2019 · [arXiv 1810.02508](https://arxiv.org/abs/1810.02508) · T 1.2

About 13K utterances from 1.4K dialogues in *Friends* with text, audio and video, labelled with seven emotions and sentiment. Context and speaker modelling matter; text carries most of the signal in baselines.

### Social-IQ: A Question Answering Benchmark for Artificial Social Intelligence
Zadeh et al. · CVPR 2019 · [doi:10.1109/CVPR.2019.00901](https://doi.org/10.1109/CVPR.2019.00901) · T 1.2

1,250 YouTube videos with 7,500 questions and 52K answers probing social situations (intent, attitude, relationships). Models trailed humans by a wide margin.
**Critical note:** later analyses showed answer-option biases let models score above chance without the video; use debiased versions or option-only baselines.

### Vision-and-Language Navigation: Interpreting visually-grounded navigation instructions in real environments (Room-to-Room)
Anderson et al. · CVPR 2018 · [arXiv 1711.07280](https://arxiv.org/abs/1711.07280) · T 1.2

Introduces the R2R task and the Matterport3D simulator: follow crowd-sourced natural-language instructions through real building scans. Agents generalised poorly to unseen buildings, a gap that drove years of follow-up work.

### Room-Across-Room: Multilingual Vision-and-Language Navigation with Dense Spatiotemporal Grounding
Ku et al. · EMNLP 2020 · [arXiv 2010.07954](https://arxiv.org/abs/2010.07954) · T 1.2

126K instructions in English, Hindi and Telugu over longer, more varied paths, with annotators' pose traces aligned word by word to the path.

### Scaling Egocentric Vision: The EPIC-KITCHENS Dataset
Damen et al. · ECCV 2018 · [arXiv 1804.02748](https://arxiv.org/abs/1804.02748) · T 1.2

55 hours of unscripted head-mounted video from 32 kitchens, narrated by participants and annotated with action segments and objects; later extended to EPIC-KITCHENS-100.

### Ego4D: Around the World in 3,000 Hours of Egocentric Video
Grauman et al. · CVPR 2022 · [arXiv 2110.07058](https://arxiv.org/abs/2110.07058) · S 1.2

3,670 hours of daily-life egocentric video from 931 people in 74 locations, with benchmarks for episodic memory, hand-object interaction, audio-visual diarisation, social interaction and forecasting.

### Open X-Embodiment: Robotic Learning Datasets and RT-X Models
Open X-Embodiment Collaboration · ICRA 2024 · [arXiv 2310.08864](https://arxiv.org/abs/2310.08864) · T 1.2

Pools 60 robot datasets from 34 labs (22 embodiments) into one format and trains RT-1-X and RT-2-X, showing positive transfer: models trained on the mix outperform single-robot models on several robots.
**Critical note:** "positive transfer" is uneven across robots and tasks, and data quality and action conventions vary widely across the pooled sets.

### MIMIC-IV, a freely accessible electronic health record dataset
Johnson et al. · Scientific Data 2023 · [doi:10.1038/s41597-022-01899-x](https://doi.org/10.1038/s41597-022-01899-x) · S 2.2

Describes MIMIC-IV: de-identified hospital and ICU records from Beth Israel Deaconess (2008 onward) in modular form (hospital, ICU, emergency, notes), linked to MIMIC-CXR imaging. Access is through PhysioNet credentialing.

### Starter resources listed on the 1.2 slides

The "potential models and datasets to start with" slides link these. The links are copied from the slides; apart from SensorLM we did not open them, so titles we give are from the slides. The lecture uses them only as pointers.

* **[arXiv 2306.16934](https://arxiv.org/abs/2306.16934)** (EEG), **[arXiv 2310.02050](https://arxiv.org/abs/2310.02050)** (speech), **[arXiv 2308.10897](https://arxiv.org/abs/2308.10897)** (facial motion), **[arXiv 2204.00117](https://arxiv.org/abs/2204.00117)** (tactile): given on slide 15 without titles. **(titles unverified)**
* **SensorLM: Learning the Language of Wearable Sensors** · Google, NeurIPS 2025 · [arXiv 2506.09108](https://arxiv.org/abs/2506.09108): sensor-language foundation models trained on wearable data with automatically generated captions, enabling zero-shot activity recognition and sensor captioning.
* **LLM reasoning survey** [arXiv 2501.09686](https://arxiv.org/abs/2501.09686), **Can LLMs actually reason and plan?** [arXiv 2403.04121](https://arxiv.org/abs/2403.04121), **Emotion-o1** [arXiv 2505.22548](https://arxiv.org/abs/2505.22548), **Social Genome** [arXiv 2502.15109](https://arxiv.org/abs/2502.15109): reasoning starter list (slide 27).
* **AgentBench** [arXiv 2308.03688](https://arxiv.org/abs/2308.03688), **Toolformer** [arXiv 2302.04761](https://arxiv.org/abs/2302.04761), **SeeAct** [project page](https://osu-nlp-group.github.io/SeeAct/): agents starter list (slide 37).
* **MMToM-QA** [OpenReview](https://openreview.net/pdf?id=jbLM1yvxaL), **Multimodal Werewolf / PersuasionGames** [GitHub](https://github.com/SALT-NLP/PersuationGames): social intelligence starter list (slide 47).
* **VirtualHome**, **Habitat 3.0**, **RoboTHOR**, **LangSuitE**, **Language models meet world models** [arXiv 2305.10626](https://arxiv.org/abs/2305.10626): embodied starter list (slide 56).
* **MMHal-Bench / LLaVA-RLHF** [arXiv 2309.14525](https://arxiv.org/abs/2309.14525), **HACL** [arXiv 2312.06968](https://arxiv.org/abs/2312.06968): hallucination and alignment of multimodal LLMs (slide 63).

---

## 2.1 AI tutorial

### A Recipe for Training Neural Networks
Karpathy · blog 2019 · [karpathy.github.io](https://karpathy.github.io/2019/04/25/recipe/) · R 2.1

A practical checklist: become one with the data, build an end-to-end skeleton with dumb baselines, overfit a single batch, then regularise and tune, with many concrete debugging habits (verify loss at init, visualise inputs right before the model). Still the best one-page guide for course projects.

The other 2.1 readings are Colab notebooks (fine-tuning a code LLM on one GPU, a PyTorch introduction) linked from the [schedule](https://mit-mi.github.io/mmai-course/spring2026/schedule/), not papers.

---

## 2.2 Data and heterogeneity

### An Image is Worth 16x16 Words: Transformers for Image Recognition at Scale (ViT)
Dosovitskiy et al. · ICLR 2021 · [arXiv 2010.11929](https://arxiv.org/abs/2010.11929) · R 2.2, S 2.2

Splits an image into 16×16 patches, embeds each as a token and runs a plain transformer. With large pretraining data (JFT-300M) it matches or beats CNNs; with less data, CNN inductive biases win.
**Critical note:** the advantage depends heavily on pretraining scale and augmentation; later work (DeiT) narrowed the data requirement with better training recipes.

### Attention Is All You Need
Vaswani et al. · NeurIPS 2017 · [arXiv 1706.03762](https://arxiv.org/abs/1706.03762) · R 2.2, S 2.2

Introduces the transformer: stacked multi-head self-attention and feed-forward layers with positional encodings, no recurrence. State-of-the-art translation at lower training cost; the architecture behind nearly every model later in the course.

### Neural Machine Translation by Jointly Learning to Align and Translate
Bahdanau, Cho, Bengio · ICLR 2015 · [arXiv 1409.0473](https://arxiv.org/abs/1409.0473) · R 2.2, S 2.2

Adds (additive) attention to an encoder-decoder RNN so the decoder looks at a soft alignment over source words instead of one fixed vector. Fixed the long-sentence bottleneck and produced interpretable alignments.

### Deep Sets
Zaheer et al. · NeurIPS 2017 · [arXiv 1703.06114](https://arxiv.org/abs/1703.06114) · R 2.2, S 2.2, S 7.1

Proves that permutation-invariant functions on sets can be written as ρ(Σ φ(x)) and builds networks of that form for point clouds, set expansion and outlier detection.
**Critical note:** the universality proof needs latent dimensions that can grow with set size; with fixed small widths sum-pooling loses information, which motivated attention-based set models.

### Graph Attention Networks
Veličković et al. · ICLR 2018 · [arXiv 1710.10903](https://arxiv.org/abs/1710.10903) · R 2.2, S 2.2

Message passing where each node weights its neighbours with learned attention coefficients (multi-head), giving strong node-classification results without needing the full graph spectrum.

### PointNet: Deep Learning on Point Sets for 3D Classification and Segmentation
Qi et al. · CVPR 2017 · [arXiv 1612.00593](https://arxiv.org/abs/1612.00593) · S 2.2, S 7.1

Processes raw 3-D point clouds with a shared per-point MLP and a symmetric max-pool, plus learned alignment networks, for classification and segmentation. The applied counterpart of Deep Sets.

### Set Transformer: A Framework for Attention-based Permutation-Invariant Neural Networks
Lee et al. · ICML 2019 · [arXiv 1810.00825](https://arxiv.org/abs/1810.00825) · S 2.2

Uses self-attention among set elements and attention-based pooling (with inducing points for linear cost) to model interactions inside a set, outperforming sum/max pooling on tasks that need them.

### Graph Transformer Networks
Yun et al. · NeurIPS 2019 · [arXiv 1911.06455](https://arxiv.org/abs/1911.06455) · S 2.2

Learns new graph structures (soft combinations of edge types, i.e. meta-paths) for heterogeneous graphs end to end, then runs graph convolutions on them; improves node classification without hand-designed meta-paths.

### Distributed Representations of Words and Phrases and their Compositionality (word2vec)
Mikolov et al. · NeurIPS 2013 · [arXiv 1310.4546](https://arxiv.org/abs/1310.4546) · S 2.2

Skip-gram with negative sampling and frequent-word subsampling, plus phrase vectors. Produced embeddings with linear analogies (king − man + woman ≈ queen) and became the standard word representation before contextual models.
**Critical note:** the famous analogy results depend on excluding the input words from the answer set; the linear-structure story is weaker than it looks.

### Point Cloud GAN
Li et al. · arXiv 2018 · [arXiv 1810.05795](https://arxiv.org/abs/1810.05795) · S 2.2

A GAN for point clouds treated as samples from a distribution, using a hierarchical sampling view and set-based discriminators; cited alongside Deep Sets as a set-structured model.

### Tutorial on Graph Representation Learning
Hamilton, Tang · AAAI 2019 tutorial · [tutorial page](https://tangjianpku.github.io/teaching/graph2019) · S 2.2

Tutorial slides (not a paper) on node embeddings, graph neural networks and applications; Hamilton's later *Graph Representation Learning* book ([free online](https://cs.mcgill.ca/~wlh/grl_book/)) covers the same ground.

---

## 3.2 Multimodal fusion

### Ten Myths of Multimodal Interaction
Oviatt · Communications of the ACM 1999 · [doi:10.1145/319382.319398](https://dl.acm.org/doi/pdf/10.1145/319382.319398) · R 3.2

An HCI classic arguing against common assumptions about multimodal interfaces: users do not always interact multimodally, speech and pointing are not the dominant pattern, signals are not simultaneous or redundant, and multimodal does not mean more efficient in every case. A useful counterweight to "more modalities is always better".

### Multimodal interaction: A review
Turk · Pattern Recognition Letters 2014 · [ScienceDirect](https://www.sciencedirect.com/science/article/pii/S0167865513002584) · R 3.2

Surveys multimodal human-computer interaction: the modalities (speech, gesture, gaze, touch), integration strategies, and design and evaluation issues. Background for the "explainable fusion" part of the session.

---

## 4.1 More multimodal fusion

The fusion lecture whose transcript is in this project. Notebooks `04-01` to `04-06` implement and test these methods.

### Quantifying & Modeling Multimodal Interactions: An Information Decomposition Framework
Liang et al. · NeurIPS 2023 · [arXiv 2302.12247](https://arxiv.org/abs/2302.12247) · R 4.1

Uses partial information decomposition (PID) to split the information two modalities carry about a label into redundancy, uniqueness and synergy, with scalable estimators for high-dimensional data. Makes the lecture's three interaction types measurable and uses them to pick fusion models per dataset.
**Critical note:** PID has no single agreed definition; the estimators assume a particular one and discrete/clustered representations, so absolute values are approximate. Compare datasets relatively.

### Does my multimodal model learn cross-modal interactions? It's harder to tell than you might think!
Hessel, Lee · EMNLP 2020 · [ACL Anthology](https://aclanthology.org/2020.emnlp-main.62/) · R 4.1, S 4.1, S 14.1

Introduces EMAP (empirical multimodally-additive function projection): project a trained model onto the best additive function of its inputs and see if accuracy drops. On several tasks, it does not, so apparently interactive models were mostly additive.
**Critical note:** a key reality check for fusion papers; but a small EMAP gap can also mean the dataset has little synergy, not that the model cannot learn it.

### Tensor Fusion Network for Multimodal Sentiment Analysis
Zadeh et al. · EMNLP 2017 · [arXiv 1707.07250](https://arxiv.org/abs/1707.07250) · S 4.1, S 7.1

Appends a 1 to each modality's embedding and takes the 3-way outer product, so the fused tensor contains unimodal, bimodal and trimodal terms explicitly (the lecture's "append a 1" trick). Improved sentiment results on CMU-MOSI.
**Critical note:** the tensor grows as Π(dₘ+1), forcing tiny embeddings; gains over strong concatenation baselines were modest and later hard to reproduce consistently.

### Efficient Low-rank Multimodal Fusion with Modality-Specific Factors (LMF)
Liu et al. · ACL 2018 · [arXiv 1806.00064](https://arxiv.org/abs/1806.00064) · S 4.1

Decomposes TFN's weight tensor into rank-r modality-specific factors so fusion is a product of per-modality projections, never forming the tensor. Linear instead of exponential cost in the number of modalities, similar or better accuracy.
**Critical note:** low rank is assumed, not tested per dataset; notebook `04-05` shows error grows when the true interaction is full-rank.

### LoRA: Low-Rank Adaptation of Large Language Models
Hu et al. · ICLR 2022 · [arXiv 2106.09685](https://arxiv.org/abs/2106.09685) · S 4.1, R 5.1

Freezes the pretrained weights and learns a low-rank update ΔW = BA in attention layers, cutting trainable parameters by orders of magnitude with little or no loss versus full fine-tuning and no extra inference latency. The lecture links it to low-rank fusion.
**Critical note:** "matches full fine-tuning" holds best for tasks close to pretraining; later studies find gaps on harder domain shifts and sensitivity to rank and learning rate.

### Gated Multimodal Units for Information Fusion
Arevalo et al. · ICLR Workshop 2017 · [arXiv 1702.01992](https://arxiv.org/abs/1702.01992) · S 4.1, S 7.1

A GRU-inspired unit where a learned sigmoid gate, computed from all modalities, weights each modality's contribution per example. Evaluated on movie genre classification from posters and plots (introducing the MM-IMDb dataset).

### Multimodal Sentiment Analysis with Word-Level Fusion and Reinforcement Learning
Chen et al. · ICMI 2017 · [arXiv 1802.00924](https://arxiv.org/abs/1802.00924) · S 4.1

Fuses modalities at the word level with temporal attention and uses reinforcement learning to learn gates that filter out noisy visual or acoustic frames. An early example of hard, data-dependent gating.

### Words Can Shift: Dynamically Adjusting Word Representations Using Nonverbal Behaviors (RAVEN)
Wang et al. · AAAI 2019 · [arXiv 1811.09362](https://arxiv.org/abs/1811.09362) · S 4.1

Computes a shift vector from the facial and acoustic behaviour around each word and adds it to the word embedding, so "wow" moves towards positive or negative depending on how it is said. The source of the lecture's shifting-fusion example.

### Integrating Multimodal Information in Large Pretrained Transformers (MAG)
Rahman et al. · ACL 2020 · [doi:10.18653/v1/2020.acl-main.214](https://doi.org/10.18653/v1/2020.acl-main.214) · S 4.1

The Multimodal Adaptation Gate injects a gated, non-verbal shift into the hidden states of pretrained BERT/XLNet, letting large language models use face and voice cues with little fine-tuning. Strong CMU-MOSI results at the time.
**Critical note:** much of the gain over earlier models came from the stronger language backbone; the non-verbal contribution is a few points and should be checked against a text-only BERT of the same size.

### Beyond Additive Fusion: Learning Non-Additive Multimodal Interactions
Wörtwein et al. · Findings of EMNLP 2022 · [doi:10.18653/v1/2022.findings-emnlp.344](https://doi.org/10.18653/v1/2022.findings-emnlp.344) · S 4.1

Proposes training that explicitly separates additive from non-additive (interaction) components and encourages the model to use the latter, then measures how much interaction models actually use on affect datasets.

---

## 4.2 Multimodal alignment

### What Makes for Good Views for Contrastive Learning?
Tian et al. · NeurIPS 2020 · [arXiv 2005.10243](https://arxiv.org/abs/2005.10243) · R 4.2, S 4.2, S 7.1

The "InfoMin" principle: good views share only the task-relevant information, so reduce their mutual information while keeping what the downstream task needs. Supported by experiments that vary views and by learned view generators.
**Critical note:** the sweet spot depends on knowing the downstream task, which self-supervised learning usually does not; the principle explains results better than it prescribes views.

### Characterization and classification of semantic image-text relations
Otto et al. · International Journal of Multimedia Information Retrieval 2020 · [Springer](https://link.springer.com/article/10.1007/s13735-019-00187-6) · R 4.2

Defines dimensions of how text and image relate (cross-modal mutual information, semantic correlation, status) and eight resulting classes (for example uncorrelated, complementary, illustration, anchorage), with a classifier trained to predict them. Useful vocabulary for what "aligned" image-text pairs mean.

### When and why vision-language models behave like bags-of-words, and what to do about it?
Yuksekgonul et al. · ICLR 2023 · [arXiv 2210.01936](https://arxiv.org/abs/2210.01936) · R 4.2

Builds the ARO benchmark (attribution, relation, order) and shows CLIP-style models largely ignore word order. Explains it by retrieval-style contrastive training not needing order, and proposes composition-aware hard negatives (NegCLIP) as a fix.
**Critical note:** NegCLIP's gains on ARO partly come from training on negatives built the same way as the test perturbations; check transfer to other compositionality benchmarks such as Winoground.

### Does equivariance matter at scale?
Brehmer et al. · arXiv 2024 · [arXiv 2410.23179](https://arxiv.org/abs/2410.23179) · R 4.2

On a rigid-body benchmark, equivariant transformers are more data-efficient; augmentation lets non-equivariant ones close the data gap given enough epochs; but equivariant models stay ahead at every compute budget tested.
**Critical note:** one problem domain with an exact symmetry; results may not carry to modalities where symmetries are approximate.

### Learning Transferable Visual Models From Natural Language Supervision (CLIP)
Radford et al. · ICML 2021 · [arXiv 2103.00020](https://arxiv.org/abs/2103.00020) · R 4.2, S 4.2, S 7.1

Contrastively trains image and text encoders on 400M web image-text pairs; the shared space enables zero-shot classification by comparing an image to prompts like "a photo of a {class}". Strong robustness to distribution shift.
**Critical note:** the training data is undisclosed and web-scraped, so "zero-shot" may include near-duplicates of test concepts; CLIP is also weak at counting and composition (see the bag-of-words paper).

### Emerging Properties in Self-Supervised Vision Transformers (DINO)
Caron et al. · ICCV 2021 · [arXiv 2104.14294](https://arxiv.org/abs/2104.14294) · R 4.2

Self-distillation with no labels: a student ViT matches a momentum teacher's outputs across crops. The attention maps segment objects without supervision, and features are excellent for k-NN classification.

### Unifying Visual-Semantic Embeddings with Multimodal Neural Language Models
Kiros, Salakhutdinov, Zemel · NeurIPS Workshop 2014 · [arXiv 1411.2539](https://arxiv.org/abs/1411.2539) · S 4.2

An early joint image-sentence embedding (CNN + LSTM) trained with a ranking loss, plus a decoder for caption generation. Showed vector arithmetic across modalities ("image of a blue car" − "blue" + "red").

### Improving Multimodal Fusion via Mutual Dependency Maximisation
Colombo et al. · EMNLP 2021 · [arXiv 2109.00922](https://arxiv.org/abs/2109.00922) · S 4.2

Adds a regulariser that maximises the dependency between modality representations (using mutual-information estimators) during fusion training, improving multimodal sentiment and emotion results.

### Representation Learning with Contrastive Predictive Coding (CPC)
van den Oord, Li, Vinyals · arXiv 2018 · [arXiv 1807.03748](https://arxiv.org/abs/1807.03748) · S 4.2

Introduces the InfoNCE loss: predict future latent representations and contrast them against negatives, which lower-bounds mutual information. Applied to speech, images, text and RL; the basis of later contrastive methods including CLIP.
**Critical note:** the InfoNCE bound is capped at log(batch size), so "maximising mutual information" is not literally what large-scale training achieves.

### Contrastive learning, multi-view redundancy, and linear models
Tosh, Krishnamurthy, Hsu · ALT 2021 · [arXiv 2008.10150](https://arxiv.org/abs/2008.10150) · S 4.2, S 7.1

Theory: if two views are redundant about the label (each predicts it about as well as both), contrastive representations make the label linearly predictable. The redundancy assumption is exactly what the factorised methods below relax.

### Learning Factorized Multimodal Representations
Tsai et al. · ICLR 2019 · [arXiv 1806.06176](https://arxiv.org/abs/1806.06176) · S 4.2

Splits the representation into shared multimodal discriminative factors and modality-specific generative factors, trained with a joint generative-discriminative objective; helps with missing modalities and interpretation.

### Rethinking Minimal Sufficient Representation in Contrastive Learning
Wang et al. · CVPR 2022 · [arXiv 2203.07004](https://arxiv.org/abs/2203.07004) · S 4.2

Shows contrastive learning tends towards minimal sufficient representations of the shared information and can discard task-relevant non-shared information; adds a reconstruction-based regulariser to keep more of it.

### Factorized Contrastive Learning: Going Beyond Multi-view Redundancy (FactorCL)
Liang et al. · NeurIPS 2023 · [arXiv 2306.05268](https://arxiv.org/abs/2306.05268) · S 4.2

Learns shared and unique task-relevant information separately, using conditional mutual-information bounds and augmentations as a stand-in for labels. Improves over standard contrastive learning when modalities are not redundant.
**Critical note:** depends on augmentations that preserve task information, which is the same assumption it criticises in a weaker form; results are on mid-sized benchmarks.

### Canonical Time Warping for Alignment of Human Behavior
Zhou, De la Torre · NeurIPS 2009 · NeurIPS 2009 proceedings, no arXiv version **(link not verified; search the title on papers.nips.cc)** · S 4.2

Combines dynamic time warping with canonical correlation analysis to align two time series that differ in both timing and feature space (for example motion capture of different people). A classic for temporal alignment.

### HuBERT: Self-Supervised Speech Representation Learning by Masked Prediction of Hidden Units
Hsu et al. · IEEE/ACM TASLP 2021 · [arXiv 2106.07447](https://arxiv.org/abs/2106.07447) · S 4.2, S 6.2

Masked prediction for speech: cluster features (first MFCCs, then the model's own) into discrete targets and predict them for masked frames. Matches or beats wav2vec 2.0; its units are widely used as discrete speech tokens.

### Neural Discrete Representation Learning (VQ-VAE)
van den Oord, Vinyals, Kavukcuoglu · NeurIPS 2017 · [arXiv 1711.00937](https://arxiv.org/abs/1711.00937) · S 4.2

An autoencoder whose latents are snapped to the nearest entry of a learned codebook, trained with a straight-through estimator and commitment loss. Produces discrete tokens for images, audio and video that autoregressive priors can model; the root of most image tokenizers.

---

## 5.1 Large multimodal models

### Training Compute-Optimal Large Language Models (Chinchilla)
Hoffmann et al. · NeurIPS 2022 · [arXiv 2203.15556](https://arxiv.org/abs/2203.15556) · R 5.1

Fits scaling laws over 400+ models and finds parameters and training tokens should grow roughly equally with compute (about 20 tokens per parameter). Chinchilla (70B, 1.4T tokens) beat the larger Gopher.
**Critical note:** optimal for training compute only; deployed models are deliberately "over-trained" to cut inference cost, and the fitted constants have been revised by later replications.

### Super-NaturalInstructions: Generalization via Declarative Instructions on 1600+ NLP Tasks
Wang et al. · EMNLP 2022 · [arXiv 2204.07705](https://arxiv.org/abs/2204.07705) · R 5.1

A benchmark of 1,616 tasks with expert-written instructions, used to train Tk-Instruct and show that instruction tuning on many tasks generalises to unseen tasks, with gains growing with the number of tasks.

### Scaling Instruction-Finetuned Language Models (Flan-T5 / Flan-PaLM)
Chung et al. · JMLR 2024 · [arXiv 2210.11416](https://arxiv.org/abs/2210.11416) (course link points to LoRA by mistake) · R 5.1

Scales instruction tuning to 1.8K tasks, larger models and chain-of-thought data; Flan-PaLM and Flan-T5 improve broadly on held-out benchmarks, and including CoT data preserves reasoning ability.

### A Visual Guide to Mixture of Experts (MoE) · A Visual Guide to Quantization
Grootendorst · newsletter 2024 · [MoE](https://newsletter.maartengrootendorst.com/p/a-visual-guide-to-mixture-of-experts) · [Quantization](https://newsletter.maartengrootendorst.com/p/a-visual-guide-to-quantization) · R 5.1

Illustrated explainers. MoE: routers, top-k experts, load balancing and why sparse models have more parameters than compute. Quantization: number formats, symmetric/asymmetric schemes, post-training methods (GPTQ, GGUF) and quantization-aware training. (Quantization is listed twice on the course site.)

### Improved Baselines with Visual Instruction Tuning (LLaVA-1.5)
Liu et al. · CVPR 2024 · [arXiv 2310.03744](https://arxiv.org/abs/2310.03744) · R 5.1

Simple changes to LLaVA (an MLP projector, higher-resolution CLIP encoder, academic VQA data with short-answer prompts) give state-of-the-art results on many benchmarks with about 1.2M training samples and one day on 8 GPUs.
**Critical note:** adding academic VQA training data lifts the same academic benchmarks it is tested on; open-ended quality gains are harder to measure.

### Gated Linear Attention Transformers with Hardware-Efficient Training (GLA)
Yang et al. · ICML 2024 · [arXiv 2312.06635](https://arxiv.org/abs/2312.06635) · R 5.1

A linear-attention model with data-dependent gates (a forgetting mechanism) and a chunk-wise, I/O-aware training algorithm that makes it faster than FlashAttention-2 at long lengths, with competitive language-modelling quality.

### Unintended Impacts of LLM Alignment on Global Representation
Ryan, Held, Yang · ACL 2024 · [arXiv 2402.15018](https://arxiv.org/abs/2402.15018) · R 5.1

Measures how RLHF/DPO alignment changes performance on English dialects, multilingual tasks and opinions about countries: alignment widens dialect gaps and shifts global opinions towards particular views, while improving some languages.

### Language Models are Few-Shot Learners (GPT-3)
Brown et al. · NeurIPS 2020 · [arXiv 2005.14165](https://arxiv.org/abs/2005.14165) · S 5.1

A 175B-parameter model that performs many tasks from a few examples in the prompt (in-context learning), with gains that scale with model size.
**Critical note:** the paper itself documents contamination between training data and some benchmarks; few-shot gains are uneven across tasks.

### Multimodal Language Analysis with Recurrent Multistage Fusion
Liang et al. · EMNLP 2018 · [arXiv 1808.03920](https://arxiv.org/abs/1808.03920) · S 5.1, S 6.1, S 7.1

Fuses language, visual and acoustic features over several stages per time step, each stage attending to a subset of signals, inside a recurrent model. Strong sentiment and emotion results with interpretable stages.

### Multimodal Transformer for Unaligned Multimodal Language Sequences (MulT)
Tsai et al. · ACL 2019 · [arXiv 1906.00295](https://arxiv.org/abs/1906.00295) · S 5.1, S 6.1, S 7.1, R 5.2

Uses directional cross-modal attention (each modality attends to the others) so word, face and voice streams need not be pre-aligned in time. Strong results on aligned and unaligned affect benchmarks.

### ViLBERT: Pretraining Task-Agnostic Visiolinguistic Representations for Vision-and-Language Tasks
Lu et al. · NeurIPS 2019 · [arXiv 1908.02265](https://arxiv.org/abs/1908.02265) · S 5.1

Two-stream BERT for image regions and text with co-attention layers, pretrained on Conceptual Captions with masked prediction and image-text matching, then transferred to VQA, retrieval and referring expressions.

### UNITER: UNiversal Image-TExt Representation Learning
Chen et al. · ECCV 2020 · [arXiv 1909.11740](https://arxiv.org/abs/1909.11740) · S 5.1

Single-stream transformer over region features and words, pretrained with masked language/region modelling, image-text matching and word-region alignment (optimal transport). State of the art on many V+L tasks in 2020.

### ViLT: Vision-and-Language Transformer Without Convolution or Region Supervision
Kim, Son, Kim · ICML 2021 · [arXiv 2102.03334](https://arxiv.org/abs/2102.03334) · S 5.1, S 7.1

Feeds raw image patches and words into one transformer, removing the object detector. Tens of times faster than region-based models with competitive accuracy.

### Align before Fuse: Vision and Language Representation Learning with Momentum Distillation (ALBEF)
Li et al. · NeurIPS 2021 · [arXiv 2107.07651](https://arxiv.org/abs/2107.07651) · S 5.1

Aligns unimodal image and text features with a contrastive loss before fusing them with cross-attention, and uses momentum distillation to cope with noisy web pairs.

### Multimodal Few-Shot Learning with Frozen Language Models (Frozen)
Tsimpoukelli et al. · NeurIPS 2021 · [arXiv 2106.13884](https://arxiv.org/abs/2106.13884) · S 5.1

Trains only a vision encoder to produce a prefix of embeddings for a frozen language model; the system inherits some in-context few-shot ability for visual tasks. The template for "connect a vision encoder to an LLM".

### Flamingo: a Visual Language Model for Few-Shot Learning
Alayrac et al. · NeurIPS 2022 · [arXiv 2204.14198](https://arxiv.org/abs/2204.14198) · S 5.1, S 7.1

Frozen vision encoder and LLM bridged by a Perceiver resampler and gated cross-attention layers, trained on interleaved image-text web data. Strong few-shot results across many benchmarks.
**Critical note:** closed model and data; few-shot comparisons are against fine-tuned models on different budgets.

### MiniGPT-4: Enhancing Vision-Language Understanding with Advanced Large Language Models
Zhu et al. · ICLR 2024 · [arXiv 2304.10592](https://arxiv.org/abs/2304.10592) · S 5.1, S 6.1, S 7.1

Aligns a frozen vision encoder (BLIP-2's) to a frozen Vicuna with one projection layer, then fine-tunes on a small curated set of detailed descriptions. Shows GPT-4-style demo abilities emerge cheaply.
**Critical note:** evaluation is mostly qualitative demonstrations; little quantitative benchmarking at release.

### LLaMA-Adapter: Efficient Fine-tuning of Language Models with Zero-init Attention
Zhang et al. · ICLR 2024 · [arXiv 2303.16199](https://arxiv.org/abs/2303.16199) · S 5.1, R 5.2

Adds learnable prompt tokens to upper layers of a frozen LLaMA with zero-initialised, gated attention so training starts from the original model's behaviour. 1.2M parameters, one hour of training; extended to image inputs.

### Hierarchical Text-Conditional Image Generation with CLIP Latents (DALL·E 2 / unCLIP)
Ramesh et al. · arXiv 2022 · [arXiv 2204.06125](https://arxiv.org/abs/2204.06125) · S 5.1, S 6.1, S 6.2, S 7.1

A prior maps a caption's CLIP text embedding to a CLIP image embedding, and a diffusion decoder generates the image from it. Improves diversity and enables image variations and interpolation.
**Critical note:** inherits CLIP's weak binding of attributes to objects, visible in errors on compositional prompts.

### Grounding Language Models to Images for Multimodal Inputs and Outputs (FROMAGe)
Koh, Salakhutdinov, Fried · ICML 2023 · [arXiv 2301.13823](https://arxiv.org/abs/2301.13823) · S 5.1, S 6.1

Keeps the LLM frozen and trains linear maps in and out of its embedding space, so it can take images as input and retrieve images as output in dialogue.

### Generating Images with Multimodal Language Models (GILL)
Koh, Fried, Salakhutdinov · NeurIPS 2023 · [arXiv 2305.17216](https://arxiv.org/abs/2305.17216) · S 5.1, S 6.1, S 6.2, S 7.1

Extends FROMAGe with a mapping network from the frozen LLM's hidden states to a text-to-image diffusion model's conditioning space, plus a decision to generate or retrieve.

---

## 5.2 Multimodal LLMs tutorial

### Masked Autoencoders Are Scalable Vision Learners (MAE)
He et al. · CVPR 2022 · [arXiv 2111.06377](https://arxiv.org/abs/2111.06377) · R 5.2

Masks 75% of image patches and trains a ViT encoder (on visible patches only) plus a light decoder to reconstruct pixels. Efficient and strong for fine-tuning.
**Critical note:** linear-probe quality lags contrastive methods; MAE features shine mainly after fine-tuning.

### Scaling Laws for Native Multimodal Models
Shukor et al. · arXiv 2025 · [arXiv 2504.07951](https://arxiv.org/abs/2504.07951) · R 5.2

457 models trained from scratch on all modalities: no inherent advantage for late fusion (separate image encoder) over early fusion; early fusion is better at lower parameter counts, and mixture-of-experts helps.
**Critical note:** "from scratch" comparisons ignore that late fusion's main practical advantage is reusing pretrained encoders.

### Transfer between Modalities with MetaQueries
Pan et al. · arXiv 2025 · [arXiv 2504.06256](https://arxiv.org/abs/2504.06256) · R 5.2

Learnable query tokens read out a frozen multimodal LLM's latents to condition a diffusion decoder, giving knowledge-aware image generation with only image-caption data and a standard diffusion loss.

### Cobra: Extending Mamba to Multi-Modal Large Language Model for Efficient Inference
Zhao et al. · arXiv 2024 · [arXiv 2403.14520](https://arxiv.org/abs/2403.14520) · R 5.2

Replaces the transformer LLM in a LLaVA-style model with Mamba (a state-space model) for linear-time inference, reporting competitive accuracy and faster generation.

### ModaVerse: Efficiently Transforming Modalities with LLMs
Wang, Zhuang, Wu · CVPR 2024 · [arXiv 2401.06395](https://arxiv.org/abs/2401.06395) · R 5.2

Aligns at the level of language: the LLM writes prompts for off-the-shelf generators instead of learning embedding-level projections, reducing training cost for any-to-any generation.

### Spider: Any-to-Many Multimodal LLM
Lai et al. · arXiv 2024 · [arXiv 2411.09439](https://arxiv.org/abs/2411.09439) · R 5.2

Generates several modalities in one response (text + image + audio + video) with an instruction template and a decoder controller; builds a dataset for this any-to-many setting.

### SPHINX-X: Scaling Data and Parameters for a Family of Multi-modal Large Language Models
Liu et al. · ICML 2024 · [arXiv 2402.05935](https://arxiv.org/abs/2402.05935) · R 5.2

Simplifies the SPHINX architecture, assembles a large multi-domain instruction dataset and trains a family of MLLMs at several sizes, studying how data and parameters scale.

### How Far Are We to GPT-4V? Closing the Gap to Commercial Multimodal Models with Open-Source Suites (InternVL 1.5)
Chen et al. · arXiv 2024 · [arXiv 2404.16821](https://arxiv.org/abs/2404.16821) · R 5.2

A stronger vision encoder (continual training of InternViT-6B), dynamic high-resolution tiling and a bilingual dataset bring an open model close to commercial ones on many benchmarks, especially OCR and documents.
**Critical note:** benchmark parity does not mean parity in open-ended use; contamination checks are limited.

### NExT-GPT: Any-to-Any Multimodal LLM
Wu et al. · ICML 2024 · [arXiv 2309.05519](https://arxiv.org/abs/2309.05519) · R 5.2

Connects an LLM to modality encoders and diffusion decoders (image, audio, video) with small projection layers and modality-switching instruction tuning, so it can take and produce any combination.

### Learning to Rebalance Multi-Modal Optimization by Adaptively Masking Subnetworks
Yang et al. · arXiv 2024 · [arXiv 2404.08347](https://arxiv.org/abs/2404.08347) · R 5.2

Addresses modality imbalance (one modality dominates training) by masking parameters per modality with importance sampling, so weaker modalities keep learning. Element-wise control beats modality-level reweighting.

---

## 6.1 Multimodal generation

### Compositional Generative Modeling: A Single Model is Not All You Need
Du, Kaelbling · ICML 2024 · [arXiv 2402.01103](https://arxiv.org/abs/2402.01103) · R 6.1

A position paper: build generative systems by composing smaller models (products of distributions, energy-based composition) to generalise to unseen combinations and new tasks more data-efficiently than one monolithic model.
**Critical note:** compelling on structured domains; the paper argues more than it benchmarks against large monolithic models.

### Movie Gen: A Cast of Media Foundation Models
Polyak et al. · arXiv 2024 · [arXiv 2410.13720](https://arxiv.org/abs/2410.13720) · R 6.1

Meta's 30B flow-matching transformer for 1080p video with synchronised audio, plus personalisation and editing, trained on large licensed and public data. A detailed report on data curation, architecture and evaluation.
**Critical note:** evaluation leans on human preference against selected competitors; the model is not released, so claims cannot be reproduced.

### Zero-Shot Text-to-Image Generation (DALL·E)
Ramesh et al. · ICML 2021 · [arXiv 2102.12092](https://arxiv.org/abs/2102.12092) · S 6.1, S 6.2

A 12B autoregressive transformer over text tokens followed by discrete VAE image tokens, trained on 250M pairs; generates images zero-shot from captions, reranked with CLIP.

### Taming Transformers for High-Resolution Image Synthesis (VQGAN)
Esser, Rombach, Ommer · CVPR 2021 · [arXiv 2012.09841](https://arxiv.org/abs/2012.09841) · S 6.1, S 6.2

A VQ-VAE trained with perceptual and adversarial losses gives compact, high-quality codebooks; a transformer models the codes for high-resolution synthesis. VQGAN tokenizers remain standard.

### High-Resolution Image Synthesis with Latent Diffusion Models (Stable Diffusion)
Rombach et al. · CVPR 2022 · [arXiv 2112.10752](https://arxiv.org/abs/2112.10752) · S 6.1, S 6.2, S 7.1

Runs diffusion in the latent space of a pretrained autoencoder and conditions it through cross-attention, cutting compute dramatically while keeping quality. The basis of Stable Diffusion.

---

## 6.2 Modern generative AI

### Scalable Diffusion Models with Transformers (DiT)
Peebles, Xie · ICCV 2023 · [arXiv 2212.09748](https://arxiv.org/abs/2212.09748) · R 6.2

Replaces the U-Net in latent diffusion with a transformer over latent patches (adaptive layer-norm conditioning). Quality scales cleanly with compute (Gflops); state-of-the-art class-conditional ImageNet FID.

### Flow Matching for Generative Modeling
Lipman et al. · ICLR 2023 · [arXiv 2210.02747](https://arxiv.org/abs/2210.02747) · R 6.2

Trains continuous normalising flows without simulation by regressing a vector field towards conditional probability paths; with optimal-transport paths it trains faster and samples in fewer steps than diffusion.

### Flow Matching Guide and Code
Lipman et al. · arXiv 2024 · [arXiv 2412.06264](https://arxiv.org/abs/2412.06264) · R 6.2

A self-contained tutorial on flow matching (foundations, design choices, discrete and Riemannian extensions) with a PyTorch library and examples. The best single entry point to the topic.

### Flow Matching in Latent Space
Dao et al. · arXiv 2023 · [arXiv 2307.08698](https://arxiv.org/abs/2307.08698) · R 6.2

Applies flow matching in a pretrained autoencoder's latent space for cheaper high-resolution synthesis, and adds conditioning (label, inpainting, semantic-to-image).

### Scaling Rectified Flow Transformers for High-Resolution Image Synthesis (Stable Diffusion 3)
Esser et al. · ICML 2024 · [arXiv 2403.03206](https://arxiv.org/abs/2403.03206) · R 6.2

Rectified-flow training with timestep sampling biased towards the middle, plus a multimodal diffusion transformer (MMDiT) with separate text and image weights sharing attention. Scaling study up to 8B parameters.

### Large Language Diffusion Models (LLaDA)
Nie et al. · NeurIPS 2025 · [arXiv 2502.09992](https://arxiv.org/abs/2502.09992) · R 6.2, S 6.2

An 8B masked-diffusion language model trained from scratch that is competitive with autoregressive LLaMA-3 8B on many benchmarks and handles the "reversal curse" better.
**Critical note:** sampling cost and quality depend on the number of denoising steps; compare at equal inference compute, not only equal parameters.

### FlowMotion: Target-Predictive Conditional Flow Matching for Jitter-Reduced Text-Driven Human Motion Generation
Canales Cuba et al. · arXiv 2025 · [arXiv 2504.01338](https://arxiv.org/abs/2504.01338) · R 6.2

Conditional flow matching for text-to-motion with a loss that predicts the target motion directly, reducing jitter while keeping fast sampling (best jitter on KIT-ML).

### MusFlow: Multimodal Music Generation via Conditional Flow Matching
Song, Wang · arXiv 2025 · [arXiv 2504.13535](https://arxiv.org/abs/2504.13535) · R 6.2

Maps images, story text and captions into CLAP's audio embedding space with MLPs, then generates music by conditional flow matching in a VAE latent of mel-spectrograms.

### Unraveling the Connections Between Flow Matching and Diffusion Probabilistic Models
**(link unverified)**: the course link (arXiv 2311.07625) points to an unrelated paper and we could not find the correct one from this environment · R 6.2

By its title, a theoretical comparison of flow matching and diffusion probabilistic models. Read *Flow Matching Guide and Code* and *Exploring Diffusion and Flow Matching Under Generator Matching* for the same connection.

### Exploring Diffusion and Flow Matching Under Generator Matching
Patel, DeLoye, Mathias · arXiv 2024 · [arXiv 2412.11024](https://arxiv.org/abs/2412.11024) · R 6.2

Recasts diffusion and flow matching as special cases of Generator Matching (Markov generative processes) and uses the view to explain why flow matching can be more robust and to propose mixed deterministic/stochastic models. Theory only.

### Back to Basics: Let Denoising Generative Models Denoise (JiT)
Li, He · arXiv 2025 · [arXiv 2511.13720](https://arxiv.org/abs/2511.13720) · S 6.2

Argues diffusion networks should predict clean images (which lie on a low-dimensional manifold) rather than noise; with that target, plain large-patch transformers on pixels, no tokenizer and no pretraining, become strong generators.

### What are Diffusion Language Models?
Zhu · blog 2025 · [blog post](https://spacehunterinf.github.io/blog/2025/diffusion-language-models) **(author and link matched by title search, unverified)** · S 6.2, S 7.1

A tutorial blog on discrete and masked diffusion for text and how it differs from autoregressive generation.

### Diffusion-LM Improves Controllable Text Generation
Li et al. · NeurIPS 2022 · [arXiv 2205.14217](https://arxiv.org/abs/2205.14217) · S 6.2

Continuous diffusion over word embeddings with gradient-based control at each denoising step, giving fine-grained control (syntax, length, semantics) that plug-and-play autoregressive methods struggle with.
**Critical note:** fluency and perplexity lag autoregressive models, and sampling is slow; control is the selling point.

### Video Diffusion Models: A Survey
Melnik et al. · TMLR 2024 · [arXiv 2405.03150](https://arxiv.org/abs/2405.03150) · S 6.2

Survey of video diffusion: architectures (3-D U-Nets, transformers), temporal consistency methods, conditioning, training data and evaluation.

### Diffusion Models for Time Series Forecasting: A Survey
Su et al. · arXiv 2025 · [arXiv 2507.14507](https://arxiv.org/abs/2507.14507) · S 6.2

Taxonomy of diffusion-based forecasting by where the conditioning information comes from and how it is injected, with datasets, metrics and open problems.

### MMaDA: Multimodal Large Diffusion Language Models
Yang et al. · NeurIPS 2025 · [doi:10.52202/085713-4636](https://doi.org/10.52202/085713-4636) · S 6.2

A unified diffusion foundation model for text reasoning, multimodal understanding and text-to-image generation with a shared architecture, mixed chain-of-thought fine-tuning and a diffusion-specific RL algorithm.

### Diffusion Models Beat GANs on Image Synthesis
Dhariwal, Nichol · NeurIPS 2021 · [arXiv 2105.05233](https://arxiv.org/abs/2105.05233) · S 6.2

Architecture improvements plus **classifier guidance** (steering sampling with a classifier's gradient) let diffusion surpass BigGAN on ImageNet FID, trading diversity for fidelity.

### GLIDE: Towards Photorealistic Image Generation and Editing with Text-Guided Diffusion Models
Nichol et al. · ICML 2022 · [arXiv 2112.10741](https://arxiv.org/abs/2112.10741) · S 6.2

Text-conditional diffusion comparing CLIP guidance with **classifier-free guidance**; humans preferred classifier-free. Also supports inpainting-based editing.

---

## 9.1 Multimodal reasoning

### Deep reinforcement learning from human preferences
Christiano et al. · NeurIPS 2017 · [arXiv 1706.03741](https://arxiv.org/abs/1706.03741) · R 9.1, S 9.1

Learns a reward model from human comparisons of short trajectory clips and optimises it with RL, solving Atari and MuJoCo tasks with about 1% of interactions labelled. The origin of RLHF.
**Critical note:** reward models are exploitable; the paper already shows agents gaming the learned reward, which grows into "reward hacking" at LLM scale.

### DeepSeek-R1: Incentivizing Reasoning Capability in LLMs via Reinforcement Learning
DeepSeek-AI · arXiv 2025 · [arXiv 2501.12948](https://arxiv.org/abs/2501.12948) · R 9.1, S 9.1, S 10.1

Large-scale GRPO with rule-based rewards (answer correctness, format) elicits long chain-of-thought reasoning; R1-Zero does it without supervised fine-tuning, R1 adds cold-start data. Matches o1 on math and code; distilled small models inherit much of it.
**Critical note:** the "aha moment" narrative is anecdotal; later work shows base models already contain much of the behaviour that RL amplifies.

### Faulty reward functions in the wild
Clark, Amodei (OpenAI) · blog 2016 · [openai.com](https://openai.com/index/faulty-reward-functions/) · R 9.1

The boat-racing agent that loops forever collecting points instead of finishing the race: a short, vivid case of reward misspecification and why specifying objectives is hard.

### Direct Preference Optimization: Your Language Model is Secretly a Reward Model (DPO)
Rafailov et al. · NeurIPS 2023 · [arXiv 2305.18290](https://arxiv.org/abs/2305.18290) · R 9.1, S 9.1

Shows the KL-regularised RLHF objective has a closed-form optimal policy, so preferences can be fit with a simple classification loss on the policy directly, no reward model or RL loop. Matches or beats PPO-based RLHF on the tested tasks.
**Critical note:** offline and sensitive to the preference data distribution; later studies find well-tuned online RL can still beat it on harder tasks.

### Photorealistic Text-to-Image Diffusion Models with Deep Language Understanding (Imagen)
Saharia et al. · NeurIPS 2022 · [arXiv 2205.11487](https://arxiv.org/abs/2205.11487) · S 9.1

Cascaded pixel diffusion conditioned on a frozen T5-XXL text encoder; finds scaling the text encoder matters more than scaling the image model. Introduces DrawBench.

### Chain-of-Thought Prompting Elicits Reasoning in Large Language Models
Wei et al. · NeurIPS 2022 · [arXiv 2201.11903](https://arxiv.org/abs/2201.11903) · S 9.1

Few-shot exemplars with written-out reasoning steps greatly improve large models on arithmetic, commonsense and symbolic tasks; the benefit appears only at large scale.
**Critical note:** the written chain is not guaranteed to be the computation the model used; faithfulness is a separate question (session 9.2).

### Tree of Thoughts: Deliberate Problem Solving with Large Language Models
Yao et al. · NeurIPS 2023 · [arXiv 2305.10601](https://arxiv.org/abs/2305.10601) · S 9.1, S 10.1

Treats reasoning as search over intermediate "thoughts" with self-evaluation and BFS/DFS, solving tasks like Game of 24 that chain-of-thought fails.
**Critical note:** large gains are on puzzles built for search; cost grows quickly, and comparisons rarely equalise compute with sampling-based baselines.

### Socratic Models: Composing Zero-Shot Multimodal Reasoning with Language
Zeng et al. · ICLR 2023 · [arXiv 2204.00598](https://arxiv.org/abs/2204.00598) · S 9.1

Composes pretrained vision, audio and language models through language prompts (no training) for captioning, video QA and robot planning: a modular alternative to end-to-end multimodal models.

### Asynchronous Methods for Deep Reinforcement Learning (A3C)
Mnih et al. · ICML 2016 · [arXiv 1602.01783](https://arxiv.org/abs/1602.01783) · S 9.1

Parallel actor-learners on CPU threads stabilise on-policy deep RL; the advantage actor-critic variant (A3C) became a standard baseline.

### Trust Region Policy Optimization (TRPO)
Schulman et al. · ICML 2015 · [arXiv 1502.05477](https://arxiv.org/abs/1502.05477) · S 9.1

Policy updates constrained by a KL trust region, with a monotonic-improvement argument; reliable on continuous control and Atari.

### Proximal Policy Optimization Algorithms (PPO)
Schulman et al. · arXiv 2017 · [arXiv 1707.06347](https://arxiv.org/abs/1707.06347) · S 9.1

Approximates TRPO's trust region with a clipped surrogate objective and multiple epochs per batch; simple and robust, and the default RL algorithm behind RLHF.
**Critical note:** later studies attribute much of PPO's performance to implementation details (normalisation, clipping of values, learning-rate schedules) rather than the clipped objective itself.

---

## 10.1 Multimodal interaction and agents

### Mind2Web: Towards a Generalist Agent for the Web
Deng et al. · NeurIPS 2023 · [arXiv 2306.06070](https://arxiv.org/abs/2306.06070) · R 10.1

Over 2,000 open-ended tasks recorded on 137 real websites, with action sequences, for training and evaluating generalist web agents offline. Proposes MindAct (small model filters page elements, LLM picks actions).
**Critical note:** offline step-level evaluation over recorded trajectories cannot credit alternative valid paths.

### Tree Search for Language Model Agents
Koh et al. · TMLR 2025 · [arXiv 2407.01476](https://arxiv.org/abs/2407.01476) · R 10.1, S 10.1

Best-first tree search in the real environment, guided by a model-based value function, improves GPT-4o agents on VisualWebArena (about 39% relative) and WebArena, with gains that grow with search budget.
**Critical note:** search in a live environment needs backtracking, which is unsafe or impossible for irreversible web actions (purchases, posts).

### A Survey of Reinforcement Learning from Human Feedback
Kaufmann et al. · arXiv 2023 · [arXiv 2312.14925](https://arxiv.org/abs/2312.14925) · R 10.1, S 10.1

Broad survey of RLHF: feedback types, reward-model learning, policy optimisation, theory and applications beyond LLMs.

### MEM1: Learning to Synergize Memory and Reasoning for Efficient Long-Horizon Agents
Zhou et al. · ICLR 2026 · [arXiv 2506.15841](https://arxiv.org/abs/2506.15841) · R 10.1, S 10.1, S 14.1

RL trains an agent to keep a compact internal state that it rewrites each turn (consolidating memory and reasoning) instead of appending the full history, giving constant memory on long multi-turn tasks with better accuracy and lower cost than larger full-context models.

### Human-LLM Collaborative Annotation Through Effective Verification of LLM Labels
Wang et al. · CHI 2024 · [doi:10.1145/3613904.3641960](https://doi.org/10.1145/3613904.3641960) · S 10.1

A workflow where an LLM labels and explains, a verifier flags likely errors, and humans re-annotate only those, studying how LLM explanations affect human trust and accuracy.

---

## 10.2 Cross-modal transfer

### High-Modality Multimodal Transformer (HighMMT)
Liang et al. · TMLR 2022 · [arXiv 2203.01311](https://arxiv.org/abs/2203.01311) · R 10.2, S 10.2, S 14.1

Quantifies modality and interaction heterogeneity by how well models transfer between them, then shares parameters across similar modalities and tasks. One model over up to 10 modalities and 15 tasks improves as modalities are added.

### MAPoRL: Multi-Agent Post-Co-Training for Collaborative Large Language Models with Reinforcement Learning
Park et al. · arXiv 2025 · [arXiv 2502.18439](https://arxiv.org/abs/2502.18439) · R 10.2, S 10.2

Several LLMs answer, discuss over turns and are co-trained with multi-agent RL using a verifier that scores both the answer and the discussion, eliciting collaboration that prompting alone does not. (The course lists it as "MAPoRL2"; the arXiv title is MAPoRL.)

### LLaVA-Med: Training a Large Language-and-Vision Assistant for Biomedicine in One Day
Li et al. · NeurIPS 2023 (Datasets & Benchmarks) · [arXiv 2306.00890](https://arxiv.org/abs/2306.00890) (course link points to BiomedCLIP) · R 10.2

Uses figure-caption pairs from PubMed Central and GPT-4-generated instruction data to adapt LLaVA to biomedicine in two stages, in under a day on 8 GPUs.
**Critical note:** instruction data is generated by a text-only GPT-4 from captions, so answers can sound plausible without visual grounding; clinical evaluation is limited.

### DreamLLM: Synergistic Multimodal Comprehension and Creation
Dong et al. · ICLR 2024 · [arXiv 2309.11499](https://arxiv.org/abs/2309.11499) · R 10.2

Trains an MLLM to generate both text and images (via learned "dream queries" that condition a diffusion model) on interleaved documents, showing comprehension and generation help each other.

### PaLM-E: An Embodied Multimodal Language Model
Driess et al. · ICML 2023 · [arXiv 2303.03378](https://arxiv.org/abs/2303.03378) · R 10.2

Injects images, robot states and scene representations into PaLM as tokens; a 562B model does robot planning, VQA and captioning, with positive transfer from vision-language data to robotics.
**Critical note:** much of the robot capability comes from high-level planning with separate low-level policies; the scale makes it inaccessible to replicate.

### A Generalist Agent (Gato)
Reed et al. · TMLR 2022 · [arXiv 2205.06175](https://arxiv.org/abs/2205.06175) · S 10.2

One 1.2B transformer trained on 604 tasks (Atari, captioning, chat, robot control) serialised as tokens, using the same weights for all.
**Critical note:** generalist but not strong: many tasks are below specialist performance, and transfer between tasks is limited.

### Foundations of Multimodal Co-learning
Zadeh, Liang, Morency · Information Fusion 2020 · [doi:10.1016/j.inffus.2020.06.001](https://doi.org/10.1016/j.inffus.2020.06.001) · S 10.2

A taxonomy of co-learning: using one modality to help learn another (parallel, non-parallel and hybrid data), covering transfer, co-training and multimodal pretraining.

### Multimodal Learning with Deep Boltzmann Machines
Srivastava, Salakhutdinov · JMLR 2014 (NeurIPS 2012) · [JMLR](https://jmlr.org/papers/v15/srivastava14b.html) **(link unverified)** · S 10.2, S 14.2

A generative joint model of images and tags; can infer missing modalities and produce joint representations useful for classification and retrieval.

### Multimodal Deep Learning
Ngiam et al. · ICML 2011 · [ICML proceedings](https://icml.cc/2011/papers/399_icmlpaper.pdf) **(link unverified)** · S 10.2, S 14.2

Bimodal deep autoencoders for audio-visual speech; shows cross-modal feature learning (train with both, test with one) and shared representations.

### Zero-Shot Learning Through Cross-Modal Transfer
Socher et al. · NeurIPS 2013 · [arXiv 1301.3666](https://arxiv.org/abs/1301.3666) · S 10.2

Maps images into a word-embedding space so unseen classes can be recognised by their word vectors, with novelty detection to decide seen vs unseen.

### Scaling Up Visual and Vision-Language Representation Learning With Noisy Text Supervision (ALIGN)
Jia et al. · ICML 2021 · [arXiv 2102.05918](https://arxiv.org/abs/2102.05918) · S 10.2

A CLIP-like dual encoder trained on 1.8B noisy alt-text pairs with minimal filtering; scale compensates for noise.

### Connecting Touch and Vision via Cross-Modal Prediction
Li et al. · CVPR 2019 · [arXiv 1906.06322](https://arxiv.org/abs/1906.06322) · S 10.2

Conditional GANs predict tactile signals from images and images from touch, trained on a large robot-collected vision-touch dataset.

### Shaping Visual Representations with Language for Few-shot Classification
Mu, Liang, Goodman · ACL 2020 · [arXiv 1911.02683](https://arxiv.org/abs/1911.02683) · S 10.2

Uses language descriptions only at training time, as an auxiliary decoding objective, to shape visual features; improves few-shot classification without needing language at test time.

### Learning with Latent Language
Andreas, Klein, Levine · NAACL 2018 · [arXiv 1711.00482](https://arxiv.org/abs/1711.00482) · S 10.2

Pretrains a model to interpret natural-language descriptions, then learns new tasks by searching over language strings as the parameter space; better few-shot generalisation and interpretable concepts.

### Skill Induction and Planning with Latent Language
Sharma, Torralba, Andreas · ACL 2022 · [arXiv 2110.01517](https://arxiv.org/abs/2110.01517) · S 10.2

Learns hierarchical policies whose subgoals are natural-language skills inferred from mostly unannotated demonstrations, improving generalisation in embodied tasks.

### Vokenization: Improving Language Understanding with Contextualized, Visual-Grounded Supervision
Tan, Bansal · EMNLP 2020 · [arXiv 2010.06775](https://arxiv.org/abs/2010.06775) · S 10.2

Assigns each token in a text corpus a related image ("voken") with a retrieval model, then trains a language model to predict vokens as extra supervision, improving GLUE-style tasks.
**Critical note:** gains are small (around a point) and later work (see the next entry) questions how much visual grounding helps language-only tasks.

### Does Vision-and-Language Pretraining Improve Lexical Grounding?
Yun, Sun, Pavlick · Findings of EMNLP 2021 · [arXiv 2109.10246](https://arxiv.org/abs/2109.10246) · S 10.2

Probes whether V+L pretraining gives text encoders better grounded word meanings; finds little or no advantage over text-only models on lexical and conceptual probes.

### Artificial intelligence-enabled detection and assessment of Parkinson's disease using nocturnal breathing signals
Yang et al. · Nature Medicine 2022 · [doi:10.1038/s41591-022-01932-x](https://doi.org/10.1038/s41591-022-01932-x) · S 10.2

A model detects Parkinson's and tracks severity from breathing during sleep, measured by a belt or contactless radio sensor, validated on large multi-site cohorts. An example of transferring across sensing setups to a low-resource clinical task.
**Critical note:** case-control cohorts can encode site and device differences; prospective validation in screening populations is still needed.

### Theoretical Analysis of Self-Training with Deep Networks on Unlabeled Data
Wei et al. · ICLR 2021 · [arXiv 2010.03622](https://arxiv.org/abs/2010.03622) · S 10.2

Under an "expansion" assumption on the data distribution, proves that self-training with input-consistency regularisation provably improves pseudo-labels, explaining when self-training works.

### Combining Labeled and Unlabeled Data with Co-Training
Blum, Mitchell · COLT 1998 · [doi:10.1145/279943.279962](https://doi.org/10.1145/279943.279962) · S 10.2

Two classifiers on two conditionally independent views label unlabelled data for each other; PAC-style guarantees under view independence. The origin of co-training.

### Self-supervised Co-training for Video Representation Learning
Han, Xie, Zisserman · NeurIPS 2020 · [arXiv 2010.09709](https://arxiv.org/abs/2010.09709) · S 10.2

Uses RGB and optical-flow views to mine positives for each other in contrastive learning, beyond instance discrimination; strong action-recognition transfer.

### Co-training Improves Prompt-based Learning for Large Language Models
Lang, Agrawal, Kim, Sontag · ICML 2022 · [arXiv 2202.00828](https://arxiv.org/abs/2202.00828) · S 10.2

Co-trains a prompted LLM with a small model on unlabelled data, improving zero/few-shot accuracy and yielding a cheap distilled model.

### Improving Factuality and Reasoning in Language Models through Multiagent Debate
Du et al. · ICML 2024 · [arXiv 2305.14325](https://arxiv.org/abs/2305.14325) · S 10.2

Several LLM instances propose answers and revise them after reading each other's over rounds, improving arithmetic, reasoning and factuality.
**Critical note:** later studies find much of the gain matches self-consistency (majority vote) at equal compute; debate can also amplify confident wrong answers.

---

## 14.1 Self-evolving AI

### Blog Post on Self-Evolving AI
[quao627.github.io](https://quao627.github.io/blog/self-evolving-agents/) · R 14.1

The session's overview reading on self-evolving agents (agents that improve their own code, prompts, memory or tools over time). A blog post, not peer-reviewed.

### AlphaEvolve: A coding agent for scientific and algorithmic discovery
Novikov et al. (Google DeepMind) · white paper 2025 · [arXiv 2506.13131](https://arxiv.org/abs/2506.13131) · R 14.1

An evolutionary loop in which Gemini models propose code edits and automatic evaluators score them, improving algorithms over many generations. Reports better data-centre scheduling, kernel speed-ups and new results on math problems (for example 4×4 complex matrix multiplication with 48 multiplications).
**Critical note:** works only where a fast, reliable automatic evaluator exists; the compute spent per discovery is large and not fully reported.

### CORAL: Towards Autonomous Multi-Agent Evolution for Open-Ended Discovery
Qu et al. · arXiv 2026 · [arXiv 2604.01658](https://arxiv.org/abs/2604.01658) · R 14.1, S 14.1

Replaces fixed evolutionary heuristics with long-running LLM agents that explore, reflect and collaborate through shared persistent memory and asynchronous execution, with safeguards (isolated workspaces, evaluator separation). Reports new state-of-the-art results on 10 math, algorithm and systems-optimisation tasks.
**Critical note:** autonomous agents optimising against evaluators invite evaluator gaming; check that the "evaluator separation" safeguard is tested adversarially, not only described.

### MMoE: Enhancing Multimodal Models with Mixtures of Multimodal Interaction Experts
Yu et al. · EMNLP 2024 · [arXiv 2311.09580](https://arxiv.org/abs/2311.09580) · S 14.1

Splits training data by interaction type (redundancy, uniqueness, synergy, estimated with PID-style analysis) and trains an expert per type plus a router, improving tasks like sarcasm and humour detection.

### Dynamic Multimodal Fusion
Xue, Marculescu · CVPR Workshops 2023 · [arXiv 2204.00102](https://arxiv.org/abs/2204.00102) · S 14.1

Gating decides per input which fusion operations to run, reducing computation on easy examples while keeping accuracy on hard ones.

### MUFASA: Multimodal Fusion Architecture Search for Electronic Health Records
Xu et al. · AAAI 2021 · [arXiv 2102.02340](https://arxiv.org/abs/2102.02340) · S 14.1

Neural architecture search over modality-specific and fusion layers for EHR data (codes, notes, measurements), finding fusion architectures that beat hand-designed transformers.

### DARTS: Differentiable Architecture Search
Liu, Simonyan, Yang · ICLR 2019 · [arXiv 1806.09055](https://arxiv.org/abs/1806.09055) · S 14.1

Relaxes the discrete architecture choice to a softmax over operations and optimises it by gradient descent, cutting search cost from thousands of GPU-days to a few.
**Critical note:** known to collapse to parameter-free operations (skip connections) and to be sensitive to seeds; random-search baselines are surprisingly close.

### Training Vision-Language Transformers from Captions
Gui et al. · TMLR 2023 · [arXiv 2205.09256](https://arxiv.org/abs/2205.09256) · S 14.1

Shows a vision-language transformer can be trained from captions alone (no pretrained object detector or image classifier), questioning how much supervised vision pretraining is needed.

### Taskonomy: Disentangling Task Transfer Learning
Zamir et al. · CVPR 2018 · [arXiv 1804.08328](https://arxiv.org/abs/1804.08328) · S 14.1

Measures transfer between 26 visual tasks on one dataset and computes a "taxonomy" of which source tasks help which targets, reducing labelled data needs.
**Critical note:** the transfer map is specific to its indoor dataset and architectures; it does not necessarily hold elsewhere.

### What Makes Training Multi-Modal Classification Networks Hard?
Wang, Tran, Feiszli · CVPR 2020 · [arXiv 1905.12681](https://arxiv.org/abs/1905.12681) · S 14.1

Finds multimodal networks often underperform their best unimodal branch because modalities overfit and learn at different rates, and proposes Gradient-Blending to weight losses by estimated generalisation.

### Characterizing and Overcoming the Greedy Nature of Learning in Multi-modal Deep Neural Networks
Wu, Jastrzębski, Cho, Geras · ICML 2022 · [arXiv 2202.05306](https://arxiv.org/abs/2202.05306) · S 14.1, S 14.2

Shows multimodal networks greedily rely on whichever modality learns fastest, measures it with conditional utilisation rates, and balances learning speeds to improve generalisation.

### Making the V in VQA Matter: Elevating the Role of Image Understanding in Visual Question Answering (VQA v2)
Goyal et al. · CVPR 2017 · [arXiv 1612.00837](https://arxiv.org/abs/1612.00837) · S 14.1

Collects, for each question, a similar image with a different answer, so language priors alone cannot solve it; models' accuracy drops, revealing their reliance on text.

### Women also Snowboard: Overcoming Bias in Captioning Models
Hendricks, Burns et al. · ECCV 2018 · [arXiv 1803.09797](https://arxiv.org/abs/1803.09797) · S 14.1, S 14.2

Captioning models predict gender from context (snowboard → man) rather than the person; an "equaliser" loss that penalises confident predictions without visual evidence makes them look at the person.

### Mitigating Modality Collapse in Multimodal VAEs via Impartial Optimization
Javaloy, Meghdadi, Valera · ICML 2022 · [arXiv 2206.04496](https://arxiv.org/abs/2206.04496) · S 14.1, S 14.2

Explains modality collapse in multimodal VAEs as conflicting gradients between modalities and applies impartial multitask optimisation to keep all modalities modelled.

### Hessel et al., ACL 2023 · Yosef et al., EMNLP 2023 (14.1)
The 14.1 slides cite these by author and venue only. Likely matches (**unverified**): Hessel et al., *Do Androids Laugh at Electric Sheep? Humor "Understanding" Benchmarks from The New Yorker Caption Contest* (ACL 2023), and Yosef et al., *IRFL: Image Recognition of Figurative Language* (Findings of EMNLP 2023). Both are benchmarks where models must understand non-literal image-text relations.

---

## 14.2 AI for new senses

### Interactive Sketchpad: A Multimodal Tutoring System for Collaborative, Visual Problem-Solving
Chen, Lee, Liang · arXiv 2025 · [arXiv 2503.16434](https://arxiv.org/abs/2503.16434) · R 14.2

An LMM tutor that gives step-by-step guidance in text **and** generated diagrams (via code execution), so students and the system can sketch together. User studies on geometry, calculus and trigonometry report better understanding and engagement.
**Critical note:** small user studies; learning gains need controlled, longer-term measurement.

### AromaGen: Interactive Generation of Rich Olfactory Experiences with Multimodal Language Models
Chen et al. · arXiv 2026 · [arXiv 2604.01650](https://arxiv.org/abs/2604.01650) · R 14.2, S 14.2 (slide lists Wen et al.)

A 12-channel wearable scent device driven by a multimodal LLM that maps free-form descriptions to mixtures of 12 base odorants and refines them from feedback. In a 60-person study, generated smells were identified above chance, with AI compositions comparable to a human expert's.
**Critical note:** "above chance in a three-way forced choice" is a low bar; the 12-odorant basis limits which smells can be reproduced.

### Stereo-Smell via Electrical Trigeminal Stimulation
Brooks et al. · CHI 2021 · [ACM DL](https://dl.acm.org/doi/abs/10.1145/3411764.3445300) · R 14.2

Electrically stimulating the trigeminal nerve through the nose creates a sense of smell direction (left/right) without chemicals, letting users localise virtual odour sources.

### ArtPrompt: ASCII Art-based Jailbreak Attacks against Aligned LLMs
Jiang et al. · ACL 2024 · [arXiv 2402.11753](https://arxiv.org/abs/2402.11753) · R 14.2, S 14.2

Masks a harmful keyword and spells it in ASCII art; models fail to recognise the word visually but still follow the request, bypassing safety training. Introduces a benchmark of models' ability to read ASCII art.

### Guidelines for Human-AI Interaction
Amershi et al. · CHI 2019 · [ACM DL](https://dl.acm.org/doi/abs/10.1145/3290605.3300233) · R 14.2, S 14.2

Eighteen design guidelines (make clear what the system can do, support efficient correction, learn from behaviour, and so on), validated through heuristic evaluations of 20 AI products.

### Fits like a Flex-Glove: Automatic Design of Personalized FPCB-Based Tactile Sensing Gloves
Murphy et al. · CHI LBW 2025 · [arXiv 2503.06349](https://arxiv.org/abs/2503.06349) · S 14.2

A pipeline that turns a hand scan into a custom flexible-PCB tactile glove, making personalised full-hand touch sensing cheaper to build. Related to the OpenTouch hardware.

### Towards Debiasing Sentence Representations
Liang et al. · ACL 2020 · [arXiv 2007.08100](https://arxiv.org/abs/2007.08100) · S 14.2

Sent-Debias removes estimated bias subspaces (for example gender) from sentence encoders such as BERT and ELMo, reducing bias measures with little loss on downstream tasks.
**Critical note:** projection-based debiasing reduces the measured bias direction but can leave bias recoverable by other probes.

### Towards Understanding and Mitigating Social Biases in Language Models
Liang et al. · ICML 2021 · [arXiv 2106.13219](https://arxiv.org/abs/2106.13219) · S 14.2

Defines local and global bias benchmarks for text generation and proposes A-INLP, which detects bias-sensitive tokens during generation and applies projection-based debiasing at those steps.

### Universal and Transferable Adversarial Attacks on Aligned Language Models (GCG)
Zou et al. · arXiv 2023 · [arXiv 2307.15043](https://arxiv.org/abs/2307.15043) · S 14.2

Greedy coordinate gradient search finds adversarial suffixes that make aligned open models comply with harmful requests; suffixes optimised on open models transfer to closed ones.

### Worst of Both Worlds: Biases Compound in Pre-trained Vision-and-Language Models
Srinivasan, Bisk · GeBNLP Workshop (NAACL) 2022 · [arXiv 2104.08666](https://arxiv.org/abs/2104.08666) · S 14.2

Extends language-bias probes to V+L models (such as VL-BERT) and finds gender biases from text and images compound in the joint model.

### Missing Modalities Imputation via Cascaded Residual Autoencoder
Tran et al. · CVPR 2017 · [CVF open access](https://openaccess.thecvf.com/content_cvpr_2017/html/Tran_Missing_Modalities_Imputation_CVPR_2017_paper.html) · S 14.2

Stacked residual autoencoders iteratively impute missing modalities from the available ones, improving recognition when sensors drop out.

### MultiViz: Towards Visualizing and Understanding Multimodal Models
Liang et al. · ICLR 2023 · [arXiv 2207.00056](https://arxiv.org/abs/2207.00056) · S 14.2

Analyses multimodal models in four stages: unimodal importance, cross-modal interactions, multimodal representations and multimodal prediction. User studies show it helps people debug models.

### M2Lens: Visualizing and Explaining Multimodal Models for Sentiment Analysis
Wang et al. · IEEE TVCG 2021 · [arXiv 2107.08264](https://arxiv.org/abs/2107.08264) · S 14.2

A visual-analytics system that explains sentiment models' predictions in terms of intra- and inter-modal interactions (dominance, complement, conflict) at global, subset and local levels.

### Zadeh et al., 2020 · Belinkov & Bisk 2018; Subramaniam et al. 2009; Boyat & Joshi 2015 (14.2)
Cited on robustness slides by author and year only. Likely: Zadeh et al. 2020 is *Foundations of Multimodal Co-learning* (above); Belinkov & Bisk 2018 is *Synthetic and Natural Noise Both Break Neural Machine Translation* (ICLR 2018); the other two are surveys of sensor and image noise. **(unverified)**
