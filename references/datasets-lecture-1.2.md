# Datasets from Lecture 1.2, "Multimodal Research Tasks"

A reference sheet for every dataset (and dataset-like resource) mentioned in MIT MAS.S60 / 6.S985 *How to AI (Almost) Anything*, Spring 2026, session 1.2 ([video](https://youtu.be/zlTCAER4z9A), [slides](https://mit-mi.github.io/mmai-course/spring2026/schedule/lec1.2%20-%20data.pdf)). It is the companion to notebook [`01-06 The dataset landscape`](../course/01-foundations-research-datasets/06_dataset_landscape.ipynb), which turns the same list into a searchable map.

For each dataset you get: what it is, the modalities, **where to get it**, and **the research opportunities the lecture points to** (with a timestamp into the video so you can hear it in context). Where the lecture did not name an opportunity, a suggested starting question is marked *(our suggestion)*.

## How the links were checked

* **Link source** says where each link comes from:
  * **slides**: the link (or citation) is printed on the lecture slide itself. These are the course's own pointers.
  * **paper**: the official arXiv / venue page of the dataset paper, matched by title on arXiv.
  * **known**: the dataset's well-known project page, written from our own knowledge and **not** re-checked from this environment. Open it before you rely on it.
* Full citations, links and summaries for every dataset paper are in the companion [papers-cited.md](papers-cited.md).
* Several slide links are old (for example `mscoco.org`, `lic.nlp.cornell.edu`); the note says where the dataset lives now when we know.
* Access rules change. Clinical data (MIMIC) needs PhysioNet credentialing; some video datasets need a signed licence form. Plan a week for that.
* The transcript is auto-generated captions, so dataset names were checked against the slides (for example "window ground" is Winoground, "Mel" is MELD, "ego 40" is Ego4D, "climb" is CLiMB).

## Quick index

| Theme (lecture order) | Datasets |
|---|---|
| 1. New modalities and applications | starter resources (EEG, speech, face, touch, wearables), CLiMB, MIMIC-IV / MIMIC-CXR, SmellNet, New York Smells, OpenTouch, Intel MiniFab |
| 2. Fusion, alignment, foundation models | MultiBench, MultiBench++, HEMM |
| 3. Reasoning and compositionality | MS COCO, VQA, TVQA, MovieQA, NLVR, NLVR2, Winoground, ARC-AGI, PuzzleWorld, ScienceQA |
| 4. Interactive agents | WebQA, WebArena, VisualWebArena, OS-Atlas, VideoWebArena |
| 5. Socially intelligent AI | AVEC challenges, CMU-MOSEI, MELD, Social-IQ, MimeQA, Human Behavior Atlas |
| 6. Embodied AI | Room-to-Room, Room-Across-Room, EPIC-KITCHENS, Ego4D, OpenVLA / Open X-Embodiment (RT-X) |
| 7. Human-AI interaction, ethics, safety | no single dataset; starter papers listed |

The lecture's framing for choosing among them (15:18 to 19:10): every dataset here is "just" a set of modalities, each made of elements (words, objects or frames, sensor readings over time). Pick a theme that matches your background, then ask the theme's characteristic question:

* **Application datasets** (theme 1): *where do existing methods fail when moved to this new domain, and why?* Limited data? High-frequency signals that look nothing like speech or music? (34:53)
* **Method datasets** (theme 2): show results on **several** datasets across domains, so the conclusion generalises. (38:41)

---

## 1. New modalities and applications

The lecture's motivation (19:17): many ways of sensing the world, each with complementary information and different privacy, invasiveness and efficiency trade-offs. The recurring challenge is **little unimodal data and even less paired multimodal data**.

### Starter resources on the "new modalities" slide

Slide 15 lists these as models and datasets to start with. They are papers or blog posts that point to data, not single datasets.

| Area | Link (slides) | What it is |
|---|---|---|
| Brain EEG | [arXiv 2306.16934](https://arxiv.org/abs/2306.16934) | EEG resource listed on the slide (lecture: "increasingly larger EEG datasets for brain sensing", 21:13) |
| Speech | [arXiv 2310.02050](https://arxiv.org/pdf/2310.02050.pdf) | speech resource listed on the slide |
| Facial motion | [arXiv 2308.10897](https://arxiv.org/abs/2308.10897) | face and gesture resource (lecture: "speech and face and gestures", 21:22) |
| Tactile | [arXiv 2204.00117](https://arxiv.org/pdf/2204.00117.pdf) | touch resource (lecture: touch matters for robots that "feel and interact", 21:31) |
| Wearables | [SensorLM blog (Google Research)](https://research.google/blog/sensorlm-learning-the-language-of-wearable-sensors/) | language models over wearable sensor data (21:38) |

### CLiMB (clinical multimodal collection)

* **What:** a curated, open collection of clinical datasets packaged with common loaders: "you can load any of these datasets in a couple of lines of code". The slide reports 4.57M annotated samples from 44 datasets (19.01 TB).
* **Modalities:** 1-D signals (EEG, ECG, ICU vitals), 2-D images (X-ray, histopathology), 3-D (CT, ultrasound video), graphs (proteins, genomes, brain networks), and paired text + imaging.
* **Get it:** [github.com/DDVD233/climb](https://github.com/DDVD233/climb) (slides). Paper: Dai et al., *CLIMB: Data Foundations for Large Scale Multimodal Clinical Foundation Models*, ICML 2025, [arXiv 2503.07667](https://arxiv.org/abs/2503.07667). Some member datasets keep their own access rules (MIMIC needs credentialing).
* **Research opportunities from the lecture (21:50 to 24:16):**
  * Training multimodal models across many clinical modalities in one place (health as a domain where "multimodal is super important").
  * Data from **under-represented regions and hospitals** with different disease profiles: a natural testbed for generalisation and fairness across sites.
  * Tasks from COVID and pneumonia to cancer; a good choice for health-focused course projects and homework.

### MIMIC-IV and MIMIC-CXR

* **What:** de-identified records from Beth Israel Deaconess ICU and emergency patients. The lecture singles it out as "one of the very few multimodal datasets for healthcare out there and extremely comprehensive."
* **Modalities:** text (radiology reports, discharge summaries), tabular (labs, medications), time series (vitals, IV inputs), imaging (chest X-rays in MIMIC-CXR).
* **Labels mentioned:** diagnoses, length of stay, mortality.
* **Get it (known):** [PhysioNet MIMIC-IV](https://physionet.org/content/mimiciv/) and [MIMIC-CXR](https://physionet.org/content/mimic-cxr/). Requires a free PhysioNet account, CITI human-subjects training and a signed data use agreement. Paper: Johnson et al., *MIMIC-IV, a freely accessible electronic health record dataset*, Scientific Data 2023 (cited in Lecture 2.2). MIMIC is also included in CLiMB.
* **Research opportunities from the lecture (24:16 to 25:10):** combining text, tabular, time-series and imaging modalities for diagnosis, length-of-stay and mortality prediction. *(Our suggestion)* a clean first question: does adding the radiology report or vitals to the X-ray improve a diagnosis over the X-ray alone, and for which conditions?

### SmellNet

* **What:** the lecture group's dataset "digitizing how various foods and substances smell". Small gas-sensing chips record volatile compounds (CO, ethanol, alcohol and similar) over time, plus temperature, humidity and pressure. About 50 substances (nuts, spices, herbs, fruits, vegetables), each logged multiple times. The slide reports more than 50 hours and over 300,000 data points; the current paper version reports about 828,000 data points over 68 hours, plus 43 fixed-ratio **mixtures**.
* **Modalities:** multichannel gas-sensor time series + environmental sensors.
* **Get it:** [github.com/MIT-MI/SmellNet](https://github.com/MIT-MI/SmellNet) (slides). Paper: Feng et al., *SmellNet: A Large-scale Dataset for Real-world Smell Recognition*, ICLR 2026, [arXiv 2506.00239](https://arxiv.org/abs/2506.00239) (course reading, session 14.2).
* **Research opportunities from the lecture (25:16 to 28:38):**
  * Start with **substance detection**, then push to **mixtures** of substances.
  * Detect **peanuts at trace amounts** (useful for allergies).
  * Signal processing (Fourier transforms, classic time-series analysis) combined with modern transformer sequence models: "to our knowledge, first of its kind... lots of possibilities". The authors had done no preprocessing yet, so feature design is open.
  * A good dataset for the **"what is a modality?"** question (26:35): are gas channels one modality or several? The lecture's answer is to place them along heterogeneity, connections and interactions rather than to pick one definition.
* In this repo: notebook [`01-04`](../course/01-foundations-research-datasets/04_bottom_up_project_smell_sensors.ipynb) is a simulated electronic nose built in the same spirit.

### New York Smells

* **What:** a dataset from a Columbia group that carried smell sensors around New York (subway, Central Park and so on) while **also taking photos**, giving paired image + smell data "in the wild". The paper reports 7,000 smell-image pairs from 3,500 distinct objects, indoors and outdoors.
* **Get it (paper):** [smell.cs.columbia.edu](https://smell.cs.columbia.edu/); paper: Ozguroglu et al., *New York Smells: A Large Multimodal Dataset for Olfaction*, [arXiv 2511.20544](https://arxiv.org/abs/2511.20544). Not linked on the slides; found by title search.
* **Research opportunity from the lecture (29:06 to 29:39):** paired vision and smell, so cross-modal questions become possible. The paper's own benchmark tasks are a ready starting point: smell-to-image retrieval, recognising scenes, objects and materials from smell alone, and fine-grained discrimination between grass species.

### OpenTouch

* **What:** a large dataset pairing **touch** with **egocentric vision** and **3-D hand pose**. Participants wear camera glasses (what they see) and high-resolution tactile gloves (pressure maps across the whole hand), and IMU sensors give the hand pose. Recorded across many objects, indoors and outdoors, with different people.
* **Modalities:** tactile pressure maps, egocentric video, 3-D hand pose. The paper reports 5.1 hours of synchronised recordings and 2,900 clips with text annotations, plus retrieval and classification benchmarks. That is large for touch data, though modest by video standards, so it suits careful, well-controlled experiments.
* **Get it:** [opentouch-tactile.github.io](https://opentouch-tactile.github.io) (slides). Paper: *OpenTouch: Bringing Full-hand Touch to Real-world Interaction*, [arXiv 2512.16842](https://arxiv.org/abs/2512.16842) (course reading, session 14.2). The paper also surveys earlier touch datasets, a good starting list (31:38).
* **Research opportunities from the lecture (30:06 to 32:32):**
  * **Robotics:** good touch models help train robots that interact and feel the world like people.
  * **World models:** generate images or video conditioned on touch and physical interaction.
  * **Haptics:** from recorded touch to haptic gloves, so someone elsewhere can feel the force that was applied.

### Intel MiniFab (manufacturing)

* **What:** manufacturing data the course has access to through industry partners, presented on two slides:
  * A **discrete-event simulation** of a semiconductor mini-fab (Python, SimPy), with stations for diffusion, ion implantation and lithography. Targets: wafers per hour, quality rate, costs. Control levers: material flow and maintenance timing. Focus on **contingencies**: machine breakdowns, supply-chain gaps, power or workforce issues, quality problems.
  * **Real machine process data** from a partner: hundreds of hours of grinding data (acoustic emission, force) and turning/milling data (accelerometer, microphone, dynamometer), with quality evaluations.
* **Get it:** not a public download. The lecture says to contact the course staff, who have mentors for this domain (33:47). Status: **access through the course only**.
* **Research opportunities from the lecture (32:32 to 34:34):**
  * Predict system state and events; predict breakdowns and whether maintenance is needed.
  * Recommend **how to repair and who should be assigned**, and eventually agents that fix faults automatically.
  * The slide's stated goal: a **turning/milling or grinding foundation model**, possibly with cross-attention to public knowledge about the processes.
  * The lecture's general question for application projects (35:10): audio-visual models trained on YouTube have never seen factory audio. Where do they fail? Limited data, or high-frequency audio unlike speech and music?

---

## 2. Fusion, alignment and foundation models

The lecture's motivation (35:55): bridge spatial and temporal, discrete and continuous data. Open problems it names: multimodal deep learning combined with time-series and tabular models; tokenising continuous signals so they align with other modalities, or doing fusion and alignment **without** tokenising; and **omnimodal** models (one architecture and one set of weights for any combination of modalities, 37:47). Method claims need many datasets across domains.

### MultiBench

* **What:** a large-scale benchmark that packages many multimodal datasets behind one interface: affective computing, healthcare, robotics (vision + touch), finance (high-frequency time series) and multimedia (language, vision, audio), with standard training and evaluation code.
* **Get it (known):** [github.com/pliang279/MultiBench](https://github.com/pliang279/MultiBench). Paper: Liang et al., *MultiBench: Multiscale Benchmarks for Multimodal Representation Learning*, NeurIPS 2021 Datasets and Benchmarks, [arXiv 2107.07502](https://arxiv.org/abs/2107.07502). Each member dataset keeps its own licence.
* **Research opportunities from the lecture (39:04 to 40:18):**
  * Test whether a supposedly general (omnimodal) model really is general: "you need a generalizable dataset to quickly test the performance on all of them."
  * Controlled comparisons of fusion methods across domains, not on one application.

### MultiBench++

* **What:** a follow-up with "an even larger collection of datasets, even more modalities and also various fusion paradigms" (40:18).
* **Get it (paper):** Xue et al., *MultiBench++: A Unified and Comprehensive Multimodal Fusion Benchmarking Across Specialized Domains*, AAAI 2026, [arXiv 2511.06452](https://arxiv.org/abs/2511.06452). The slide is a figure without a link; we matched it by title. It comes from a different group than MultiBench, so check its repository link in the paper.
* **Research opportunity from the lecture (40:18 to 40:58):** well-specified comparative questions such as **"is fusion method A better than fusion method B?"**, answered by running controlled experiments across many datasets at once. (This is also the lecture's model of a good, yes/no research question.)

### HEMM

* **What:** *Holistic Evaluation of Multimodal Foundation Models*, a benchmark for evaluating multimodal foundation models across basic skills, information flow and real-world use cases. It appears on slide 26 of the fusion section; the speaker skipped over it in the recording.
* **Get it (known):** [github.com/pliang279/HEMM](https://github.com/pliang279/HEMM); paper: Liang et al., NeurIPS 2024 Datasets and Benchmarks, [arXiv 2407.03418](https://arxiv.org/abs/2407.03418).
* **Research opportunity** *(our suggestion)*: profile where today's multimodal LLMs break, for example by modality pair or by the kind of interaction a task needs, before choosing what to improve.

---

## 3. Reasoning and compositionality

The lecture's motivation (41:02): move from perception (what is this?) to synthesising information over multiple steps and modalities. Challenges it names: fine-grained and compositional reasoning, neuro-symbolic methods versus emergent reasoning at scale. Starter papers on slide 27: [LLM reasoning survey](https://arxiv.org/abs/2501.09686), [Can LLMs actually reason and plan?](https://arxiv.org/abs/2403.04121), [Emotion-o1](https://arxiv.org/abs/2505.22548), [Social Genome](https://arxiv.org/abs/2502.15109).

### MS COCO (captions)

* **What:** Microsoft Common Objects in Context. About 120,000 images, each with five crowd-sourced captions (at least 8 words), plus object detections, segmentation boundaries and keypoints.
* **Get it:** slide link [mscoco.org/dataset](http://mscoco.org/dataset/); the dataset now lives at [cocodataset.org](https://cocodataset.org) (known). Paper: Lin et al., ECCV 2014.
* **Research opportunities from the lecture (43:09 to 44:30):**
  * Captioning sits **between perception and reasoning**: a coherent summary needs more than recognising objects.
  * Extensions to video, time-series and audio captioning, and to captions at other levels (for example the **intentions** of people in the image).
  * **Caption evaluation is hard**: many different captions can be correct, so reference-based metrics fall short. Human evaluation was the fallback; LLM-based evaluation is the modern option and is itself worth studying.

### VQA

* **What:** answer a free-form question about an image ("What is the mustache made of?" "Bananas").
* **Get it:** [visualqa.org](http://www.visualqa.org/) (slides). Paper: Antol et al., ICCV 2015. VQA v2 (Goyal et al., CVPR 2017, cited in Lecture 14.1) balances answers so a text-only guess does worse.
* **Research opportunities from the lecture (44:21 to 45:00):** targeted questions are easier to evaluate than whole captions. Performance is now "pretty much saturated", so VQA is best used as a **starting point or baseline** rather than a headline result. *(Our suggestion)* measure how far a text-only model gets, as notebook [`01-07`](../course/01-foundations-research-datasets/07_getting_to_know_a_dataset.ipynb) does on a toy version.

### TVQA and MovieQA

* **What:** video question answering on long content. TVQA: 152.5K QA pairs from 21.8K clips of six popular TV shows, with subtitles (slide). MovieQA: questions about full-length movies.
* **Get it:** TVQA at [tvqa.cs.unc.edu](http://tvqa.cs.unc.edu/) (slides). MovieQA has no slide link; it is the Tapaswi et al. CVPR 2016 dataset, and its original download page may no longer be maintained (status: **unverified**).
* **Research opportunities from the lecture (45:00 to 45:55):** questions range from perceptual (what is happening?) to **long-term, compositional and temporal reasoning** that needs context from earlier episodes, such as who the characters are and how they relate.

### Cornell NLVR and NLVR2

* **What:** decide whether a sentence is true of an image (NLVR) or a pair of images (NLVR2). NLVR: 92,244 sentence-image pairs over **procedurally generated** synthetic scenes of coloured blocks ("there is at least one tower with four blocks with a yellow block at the base..."). NLVR2: the same idea with over 100K real photographs.
* **Get it:** slide link `lic.nlp.cornell.edu/nlvr`; the project page is at [lil.nlp.cornell.edu/nlvr](https://lil.nlp.cornell.edu/nlvr/) (known; the slide spelling looks like a typo). Papers: Suhr et al., ACL 2017 and ACL 2019.
* **Research opportunities from the lecture (45:55 to 48:15):**
  * Procedural generation gives **controllable, effectively unlimited complexity**: models handle two objects easily but fail quickly as objects and relations grow. Use that knob to find where a model breaks.
  * Counting, colour, relative position and relative size in one question; NLVR2's twice-as-many-dogs example "is actually pretty challenging for today's AI models."

### Winoground

* **What:** pairs of images and captions that use **the same words in a different order** ("some plants surrounding a lightbulb" vs "a lightbulb surrounding some plants"). Models must match each caption to the right image.
* **Get it:** [huggingface.co/datasets/facebook/winoground](https://huggingface.co/datasets/facebook/winoground) (slides); you accept the licence on Hugging Face before downloading. Paper: Thrush et al., CVPR 2022 (the lecture recalls "late 2023"; the paper is from 2022).
* **Research opportunities from the lecture (48:15 to 50:57):**
  * Models match the common image to the common caption but **struggle with the unusual one**; it "still remains a challenge". The same issue shows up in generation ("a horse riding an astronaut").
  * A student asked about **guardrails**; the lecture calls it a good project topic, with the caveat that explicit checks are hard to enforce (you cannot draw a bounding box around "surrounding") and risk overfitting to the benchmark.
* In this repo: notebook [`01-07`](../course/01-foundations-research-datasets/07_getting_to_know_a_dataset.ipynb) runs a Winoground-style word-order probe on the toy world.

### ARC-AGI (mentioned in discussion)

* **What:** abstract, procedurally generated grid puzzles, raised in the Q&A as another compositional reasoning benchmark that "people claim is a good test for AGI".
* **Get it (known):** [arcprize.org](https://arcprize.org) and the original [github.com/fchollet/ARC](https://github.com/fchollet/ARC). Paper: Chollet, *On the Measure of Intelligence*, 2019.
* **Research opportunity from the lecture (51:01 to 51:38):** the open question is whether solutions that do well on such benchmarks (often with guardrails or neuro-symbolic components) **generalise** to other tasks, or only fit the benchmark. Designing studies that answer that is itself a project.

### Intuitive physics (mentioned in discussion)

* No dataset was named (53:03 to 53:52). The lecture suggests that many intuitive-physics tasks have been proposed for **world models**, checking physical consistency and geometry, and that this is a good area to look for datasets.

### PuzzleWorld

* **What:** introductory **puzzle-hunt** puzzles (about 500 in the lecture; the paper reports 667) with no explicit instructions, only clues. Each is **annotated with human reasoning steps**. Solving one needs visual recognition, external (often cultural) knowledge and text manipulation; in the slide's example, flags read top-down spell BOTSWANA.
* **Get it:** [github.com/MIT-MI/PuzzleWorld](https://github.com/MIT-MI/PuzzleWorld) (slides). Paper: Li et al., *PuzzleWorld: A Benchmark for Multimodal, Open-ended Reasoning in Puzzlehunts*, ICLR 2026, [arXiv 2506.06211](https://arxiv.org/abs/2506.06211).
* **Research opportunities from the lecture (54:11 to 56:42):**
  * Multimodal understanding, diverse reasoning strategies and **extensive exploration** (try, fail, try again).
  * The step annotations give **intermediate human supervision** for fine-tuning or training models on reasoning traces.

### ScienceQA

* **What:** science questions, many with diagrams or images (forces on a cabinet, geometry), including math such as geometry and calculus.
* **Get it (known):** [scienceqa.github.io](https://scienceqa.github.io). Paper: Lu et al., *Learn to Explain: Multimodal Reasoning via Thought Chains for Science Question Answering*, NeurIPS 2022 (slides).
* **Research opportunity from the lecture (56:42 to 57:16):** whether models can understand the visuals and answer complicated multi-step science and math questions. The paper's annotated lectures and explanations make it useful for chain-of-thought style training.

---

## 4. Interactive agents

The lecture's motivation (57:31): models that take sequences of actions in an environment to reach a long-term goal. Challenges: grounding instructions in images, tools and APIs; long action sequences (longer is harder); asking for clarification; and **risks**, such as attacks that make an agent leak passwords or send malicious email. Starter links on slide 37: [WebArena](https://arxiv.org/pdf/2307.13854.pdf), [AgentBench](https://arxiv.org/pdf/2308.03688.pdf), [Toolformer](https://arxiv.org/abs/2302.04761), [SeeAct](https://osu-nlp-group.github.io/SeeAct/), [socially intelligent AI agents](https://arxiv.org/abs/2404.11023).

### WebQA

* **What:** open-domain QA over web sources (text and images). Given a question and a list of sources, a system must pick the sources that support the answer and generate the answer as a full sentence.
* **Get it:** [webqna.github.io](https://webqna.github.io/) (slides). Paper: Chang et al., CVPR 2022.
* **Research opportunity from the lecture (58:51 to 59:09):** the starting point of the agent line: QA extended to websites and news articles, which then grew into acting on websites.

### WebArena

* **What:** a self-hosted, realistic web environment with four site types (shopping clone of Amazon, CMS, Reddit-like forum, GitLab), built from real site data so agents can be tested without rate limits. Example task: buy earphones with at least 4.5 stars and ship them to me. Tasks were given as **HTML/text only**.
* **Get it (known):** [webarena.dev](https://webarena.dev) and the code on GitHub; paper: Zhou et al., ICLR 2024, [arXiv 2307.13854](https://arxiv.org/abs/2307.13854) (slides).
* **Research opportunities from the lecture (59:09 to 1:00:39):**
  * Tasks are easy for people (78% success) and were hard for LLM agents (14% at release; the lecture says "now hovering about 50-ish%"). The remaining gap is the research target.
  * Raw HTML is a poor medium: pages run to tens of thousands of tokens, so five or six pages approach 100K tokens and models "start forgetting". Better state representations are an open problem.

### VisualWebArena

* **What:** WebArena extended with tasks that **need vision**, giving agents screenshots, HTML and accessibility trees (a cleaned-up HTML). Example: "buy the cheapest colour photo printer and send it to Emily's place (address shown in the image)", which needs OCR, search, comparison and checkout.
* **Get it (known):** project page [jykoh.com/vwa](https://jykoh.com/vwa) and code at [github.com/web-arena-x/visualwebarena](https://github.com/web-arena-x/visualwebarena). Paper: Koh et al., ACL 2024, [arXiv 2401.13649](https://arxiv.org/abs/2401.13649) (course reading, session 10.1).
* **Research opportunities from the lecture (1:00:39 to 1:02:16):** visual input is more compact and more spatial than HTML (layout, colour, embedded images), so it is the natural route to **multimodal web agents**. Compare representations (screenshot, HTML, accessibility tree) for success and cost.

### OS-Atlas

* **What:** a foundation action model for GUI agents and a large open dataset of **GUI grounding** across web, desktop and mobile (Linux, Windows, macOS, Android).
* **Get it (known):** project page [osatlas.github.io](https://osatlas.github.io). Paper: Wu et al., ICLR 2025, [arXiv 2410.23218](https://arxiv.org/abs/2410.23218) (course reading, session 10.1).
* **Research opportunity from the lecture (1:02:32 to 1:03:11):** benchmark and train **generalist** agents that work across operating systems and apps, not just one website.

### VideoWebArena (on the slides, skipped in the talk)

* **What:** web tasks that require understanding **videos** (for example, follow a tutorial video to complete a task).
* **Paper:** Jang et al., ICLR 2025 (slides), [arXiv 2410.19100](https://arxiv.org/abs/2410.19100).
* **Research opportunity** *(our suggestion)*: long-context video memory for agents: what must be remembered from a video, and when.

---

## 5. Socially intelligent AI

The lecture's motivation (1:03:15): AI that perceives what people think and feel, interacts at the right time with the right tone, and has social common sense and **theory of mind**. Starter links on slide 47: [Multimodal Werewolf / PersuasionGames](https://github.com/SALT-NLP/PersuationGames), [Ego4D](https://arxiv.org/abs/2110.07058), [MMToM-QA](https://openreview.net/pdf?id=jbLM1yvxaL), and CMU's [Artificial Social Intelligence course](https://cmu-multicomp-lab.github.io/asi-course/spring2023/).

### AVEC challenge datasets (affect recognition)

* **What:** the Audio/Visual Emotion Challenge series (2011 to 2018): audio-visual recordings labelled for **dimensional emotion per frame**. 2011/12 includes transcripts; 2013/14/16 add depression labels; 2015/16 add physiological data; 2017/18 add depression and bipolar labels.
* **Get it:** challenge pages linked on the slide: [AVEC 2011](http://sspnet.eu/avec2011/challenge-data/), [AVEC 2014](http://sspnet.eu/avec2014/challenge-guidelines/), [AVEC 2015](http://sspnet.eu/avec2015/challenge-guidelines/). These are old pages; data was distributed by request to the organisers, so availability today is **unverified**.
* **Research opportunities from the lecture (1:04:11 to 1:04:52):** recognising affect from spoken language, facial expression, tone of voice, and physiological signals (skin conductance, heart rate from wearables), and how these combine.

### CMU-MOSEI (multimodal sentiment)

* **What:** 23,453 annotated video segments from 1,000 speakers and 250 topics, labelled for sentiment and emotion. People review movies and topics to camera, so opinions line up with ratings. (CMU-MOSI is its smaller predecessor.)
* **Get it:** [CMU-MultimodalSDK](https://github.com/A2Zadeh/CMU-MultimodalSDK) (slides). Paper: Zadeh et al., ACL 2018.
* **Research opportunity from the lecture (1:04:52 to 1:05:16):** sentiment as a text + face + voice problem. It is also the dataset behind the fusion methods in Lecture 4.1 (Tensor Fusion, Low-rank Fusion, shifting fusion), so it suits fusion experiments.

### MELD

* **What:** multi-party conversations from the TV show *Friends*, labelled per utterance for emotion (seven classes) and sentiment.
* **Get it:** [affective-meld.github.io](https://affective-meld.github.io/) (slides). Paper: Poria et al., ACL 2019.
* **Research opportunities from the lecture (1:05:16 to 1:05:53):** emotion **in dialogue**: what each person feels at each moment, about the other person, and how it moves back and forth. The lecture notes the label space is still small (positive/negative or a handful of basic emotions), which leaves room for richer targets.

### Social-IQ

* **What:** open-ended QA about social situations in videos: 1.2K videos, 7.5K questions, 50K answers (for example, is this conversation romantic, an argument, or is one person blaming the other?).
* **Get it:** [thesocialiq.com](https://www.thesocialiq.com/) (slides). Paper: Zadeh et al., CVPR 2019.
* **Research opportunity from the lecture (1:05:53 to 1:06:27):** move beyond classifying emotion to reasoning about attitudes, judgements and relationships.

### MimeQA

* **What:** QA over **mime** videos: actors tell stories with gestures and expressions only, no speech. Questions span three levels: recognising imaginary objects ("what is he holding?", a heavy stone), scene-level temporal reasoning ("what caused the person to trip?"), and global social judgement ("what does this say about his personality?").
* **Get it:** [github.com/MIT-MI/MimeQA](https://github.com/MIT-MI/MimeQA) (slides). Paper: Li et al., NeurIPS 2025, [arXiv 2502.16671](https://arxiv.org/abs/2502.16671).
* **Research opportunities from the lecture (1:06:27 to 1:08:50):**
  * The **long tail** of expression: when people say something positive or negative (about 90% of the time) emotion is easy; MimeQA targets the hard non-verbal cases.
  * **"Grounding the imaginary"**: object recognition when the object is not there, which the lecture calls a good challenge for computer-vision experts.

### Human Behavior Atlas (on the slides, skipped in the talk)

* **What:** a unified benchmark for psychological and social behaviour understanding from Ong et al. (ICLR 2026, per the slide).
* **Get it (paper):** [arXiv 2510.04899](https://arxiv.org/abs/2510.04899); over 100,000 samples across text, audio and video, covering affective states, cognitive states, pathologies and social processes.
* **Research opportunity** *(our suggestion)*: train or evaluate one model across many social-behaviour tasks instead of one task at a time.

---

## 6. Embodied AI

The lecture's motivation (1:08:51): perceive and act in the real world. Challenges: noisy real-world perception, linking perception to action, efficient models for real hardware, and **safety**, since mistakes hurt people, so models must predict how actions change the world. Starter links on slide 56: [VirtualHome](http://virtual-home.org/paper/virtualhome.pdf), [Habitat 3.0](https://ai.meta.com/static-resource/habitat3), [RoboTHOR](https://ai2thor.allenai.org/robothor), [LangSuitE](https://github.com/bigai-nlco/langsuite), [language models and world models](https://arxiv.org/pdf/2305.10626.pdf).

### Room-to-Room (R2R)

* **What:** follow natural-language navigation instructions ("head upstairs, walk past the piano, turn right where the hallway ends") in photo-realistic scans of real homes. 21,567 crowd-sourced instructions.
* **Get it:** [bringmeaspoon.org](https://bringmeaspoon.org/) (slides). Paper: Anderson et al., CVPR 2018.
* **Research opportunity from the lecture (1:09:54 to 1:10:34):** can a model turn an instruction into the right sequence of actions in a simulated house?

### Room-Across-Room (RxR)

* **What:** like R2R but larger, **multilingual** (English, Hindi, Telugu) and with longer, more varied paths.
* **Get it:** [github.com/google-research-datasets/RxR](https://github.com/google-research-datasets/RxR) (slides). Paper: Ku et al., EMNLP 2020.
* **Research opportunity from the lecture (1:10:34 to 1:10:46):** whether agents can perceive and navigate across languages and longer routes.

### EPIC-KITCHENS

* **What:** large-scale **egocentric** (first-person) video of people cooking and cleaning in their own kitchens, unscripted, with audio and narrated action descriptions.
* **Get it:** [epic-kitchens.github.io](https://epic-kitchens.github.io/2022) (slides). Paper: Damen et al., ECCV 2018 (later EPIC-KITCHENS-100).
* **Research opportunity from the lecture (1:10:46 to 1:11:08):** "people are really excited about whether robots can cook for us": learning actions from demonstrations of real kitchen activity.

### Ego4D

* **What:** thousands of hours of egocentric video from participants around the world wearing cameras during daily life: chores, cooking, sports, social interaction, strategy games.
* **Get it (known):** [ego4d-data.org](https://ego4d-data.org) (requires signing a licence agreement). Paper: Grauman et al., CVPR 2022, [arXiv 2110.07058](https://arxiv.org/abs/2110.07058) (slides).
* **Research opportunities from the lecture (1:11:08 to 1:12:08):** video and audio processing combined with **models that act**, using people's demonstrations. The social settings (games, conversations) make it a meeting point of social and physical intelligence.
* Note: the lecture says EPIC-KITCHENS is "a subset of" Ego4D. They are separate datasets (EPIC-KITCHENS came first, and several of its authors are in the Ego4D consortium), so treat them as related, not nested.

### OpenVLA and Open X-Embodiment (RT-X)

* **What:** open data and models for robot manipulation. Open X-Embodiment pools many robot-arm datasets (vision, sometimes audio and touch, proprioception, and the action taken); RT-X models are trained on it. OpenVLA is an open-source vision-language-action model trained on that data.
* **Get it (known):** [robotics-transformer-x.github.io](https://robotics-transformer-x.github.io) for Open X-Embodiment; [openvla.github.io](https://openvla.github.io) for OpenVLA. Slide links: [DeepMind RT-X blog post](https://deepmind.google/discover/blog/scaling-up-learning-across-many-different-robot-types/); OpenVLA paper Kim et al., 2024, [arXiv 2406.09246](https://arxiv.org/abs/2406.09246) (course reading, session 10.1).
* **Research opportunity from the lecture (1:12:10 to 1:12:52):** build large-scale open **vision-language-action** models for robots, combining vision, proprioception and touch to predict actions.

---

## 7. Human-AI interaction, ethics and safety

The lecture names no single dataset here (1:12:52): "these are much more open-ended, much more human-centric tasks", so plan for **user studies**. Questions it raises: which tasks AI should and should not help with, and what sequence of human and robot actions solves a task fastest. For ethics: biases can appear in **any** modality (text generation, recognising race and gender in images) and can **compound** across modalities.

Starter links on slide 63: [MMHal-Bench / aligning multimodal LLMs](https://arxiv.org/pdf/2309.14525.pdf) and [HACL, hallucination](https://arxiv.org/pdf/2312.06968.pdf). Lecture 14.2 covers this area in depth (see [papers-cited.md](papers-cited.md), for example *Worst of Both Worlds: Biases Compound in Pre-trained Vision-and-Language Models*).

---

## Practical advice from the slides

* **Literature review** (slide 65): Google Scholar; Papers with Code, GitHub, Hugging Face; recent proceedings; blog posts; surveys, tutorials and courses.
* **Testing an idea** (slide 66): get the data and visualise it, build the simplest working pipeline, change one component at a time, scale up across several datasets, then ablate carefully.
* **Storage and compute** (slide 69): image and video datasets can be hundreds of GB compressed; features may not fit in memory; plan on a subset first if you are on a laptop.
* **More resources** (slide 67): [awesome-phd-advice](https://github.com/pliang279/awesome-phd-advice), [awesome-tips](https://github.com/jbhuang0604/awesome-tips), [Harvard CS197](https://www.cs197.seas.harvard.edu/), [The Hexagon of Ideas](https://medium.com/spotprobe/the-hexagon-of-ideas-02e5b770d75e).
