"""Toy world: a tiny procedural multimodal dataset shared across the course.

Each *scene* has one or two objects. Every scene is observed through three modalities:

* **image**   - a 24x24 RGB picture (numpy, float32 in [0, 1], shape (3, 24, 24))
* **caption** - a short sentence, e.g. "large red circle top left"
* **signal**  - a 64-step 1-D "sensor" time series

What each modality knows (by design, so later notebooks can reason about it):

| attribute | image | caption | signal |
|-----------|-------|---------|--------|
| shape     | yes   | yes     | yes (frequency)  |
| size      | yes   | yes     | yes (amplitude)  |
| colour    | yes   | yes     | **no**           |
| position  | yes   | yes     | **no**           |
| material  | no    | no      | **only signal** (decay rate) |

`material` is hidden from the image and the caption on purpose: it is information
that is unique to the signal.

No dependencies beyond numpy. Everything is seeded and deterministic.
"""
from __future__ import annotations

from dataclasses import dataclass, field
import numpy as np

SHAPES = ["square", "circle", "triangle"]
COLORS = ["red", "green", "blue"]
SIZES = ["small", "large"]
POSITIONS = ["top left", "top right", "bottom left", "bottom right"]
MATERIALS = ["wood", "metal"]

RGB = {"red": (1.0, 0.15, 0.15), "green": (0.15, 0.85, 0.2), "blue": (0.2, 0.35, 1.0)}
FREQ = {"square": 3, "circle": 6, "triangle": 9}
AMP = {"small": 0.5, "large": 1.0}
DECAY = {"wood": 0.0, "metal": 3.0}

IMG = 24
SIG = 64


@dataclass
class Obj:
    shape: str
    color: str
    size: str
    position: str
    material: str


@dataclass
class Scene:
    objects: list
    background: tuple = (0.0, 0.0, 0.0)
    meta: dict = field(default_factory=dict)


# ----------------------------------------------------------------------------- rendering
def _mask(shape: str, size: str, cx: float, cy: float) -> np.ndarray:
    r = 3.0 if size == "small" else 5.0
    yy, xx = np.mgrid[0:IMG, 0:IMG] + 0.5
    if shape == "square":
        return (np.abs(xx - cx) <= r) & (np.abs(yy - cy) <= r)
    if shape == "circle":
        return (xx - cx) ** 2 + (yy - cy) ** 2 <= r ** 2
    if shape == "triangle":  # apex up
        top, bottom = cy - r, cy + r
        frac = np.clip((yy - top) / (bottom - top), 0, 1)
        return (yy >= top) & (yy <= bottom) & (np.abs(xx - cx) <= frac * r)
    raise ValueError(shape)


def _center(position: str) -> tuple:
    cx = 6.0 if "left" in position else 18.0
    cy = 6.0 if "top" in position else 18.0
    return cx, cy


def render(scene: Scene, rng: np.random.Generator | None = None, pixel_noise: float = 0.05) -> np.ndarray:
    img = np.empty((3, IMG, IMG), dtype=np.float32)
    for c in range(3):
        img[c] = scene.background[c]
    for o in scene.objects:
        m = _mask(o.shape, o.size, *_center(o.position))
        for c in range(3):
            img[c][m] = RGB[o.color][c]
    if rng is not None and pixel_noise > 0:
        img = img + pixel_noise * rng.standard_normal(img.shape).astype(np.float32)
    return np.clip(img, 0, 1)


def caption(scene: Scene) -> str:
    parts = [f"{o.size} {o.color} {o.shape} {o.position}" for o in scene.objects]
    return " and ".join(parts)


def signal(scene: Scene, rng: np.random.Generator, noise: float = 0.3) -> np.ndarray:
    t = np.arange(SIG) / SIG
    x = np.zeros(SIG)
    for o in scene.objects:
        phase = rng.uniform(0, 2 * np.pi)
        x += AMP[o.size] * np.exp(-DECAY[o.material] * t) * np.sin(2 * np.pi * FREQ[o.shape] * t + phase)
    return (x + noise * rng.standard_normal(SIG)).astype(np.float32)


# ----------------------------------------------------------------------------- sampling
def random_object(rng: np.random.Generator, position: str | None = None) -> Obj:
    return Obj(
        shape=SHAPES[rng.integers(3)],
        color=COLORS[rng.integers(3)],
        size=SIZES[rng.integers(2)],
        position=position or POSITIONS[rng.integers(4)],
        material=MATERIALS[rng.integers(2)],
    )


def sample_scene(rng: np.random.Generator, n_objects: int = 1) -> Scene:
    if n_objects == 1:
        return Scene([random_object(rng)])
    pos = rng.permutation(POSITIONS)[:n_objects]
    return Scene([random_object(rng, p) for p in pos])


# ----------------------------------------------------------------------------- text
VOCAB = ["<pad>", "and"] + SIZES + COLORS + SHAPES + ["top", "bottom", "left", "right"]
WORD2ID = {w: i for i, w in enumerate(VOCAB)}


def tokenize(text: str, max_len: int = 12) -> np.ndarray:
    ids = [WORD2ID[w] for w in text.split()][:max_len]
    return np.array(ids + [0] * (max_len - len(ids)), dtype=np.int64)


def bag_of_words(text: str) -> np.ndarray:
    v = np.zeros(len(VOCAB), dtype=np.float32)
    for w in text.split():
        v[WORD2ID[w]] += 1
    return v


# ----------------------------------------------------------------------------- datasets
def make_dataset(n: int, seed: int = 0, n_objects: int = 1, pixel_noise: float = 0.05,
                 signal_noise: float = 0.3) -> dict:
    """Return a dict of arrays: images (n,3,24,24), tokens (n,12), bow (n,|V|), signals (n,64),
    captions (list of str), and one integer label array per attribute of the first object."""
    rng = np.random.default_rng(seed)
    scenes = [sample_scene(rng, n_objects) for _ in range(n)]
    out = {
        "scenes": scenes,
        "images": np.stack([render(s, rng, pixel_noise) for s in scenes]),
        "captions": [caption(s) for s in scenes],
        "signals": np.stack([signal(s, rng, signal_noise) for s in scenes]),
    }
    out["tokens"] = np.stack([tokenize(c) for c in out["captions"]])
    out["bow"] = np.stack([bag_of_words(c) for c in out["captions"]])
    first = [s.objects[0] for s in scenes]
    out["shape"] = np.array([SHAPES.index(o.shape) for o in first])
    out["color"] = np.array([COLORS.index(o.color) for o in first])
    out["size"] = np.array([SIZES.index(o.size) for o in first])
    out["position"] = np.array([POSITIONS.index(o.position) for o in first])
    out["material"] = np.array([MATERIALS.index(o.material) for o in first])
    return out


DATASHEET = """\
Toy world datasheet
-------------------
Motivation   Teaching dataset for the course; small enough to train on a laptop CPU in seconds.
Composition  Scenes of 1-2 objects. Attributes sampled independently and uniformly:
             shape (3), colour (3), size (2), position (4 quadrants), material (2).
             In 2-object scenes, the two objects occupy different quadrants.
Modalities   image 3x24x24 RGB with Gaussian pixel noise (default std 0.05);
             caption: template sentence, no noise, no paraphrases;
             signal: 64-step sum of damped sines, Gaussian noise (default std 0.3).
Labels       Attributes of the first object; captions list objects in sampling order.
Known biases Captions are perfect and templated (unrealistically easy text modality).
             Uniform, independent attributes: no natural correlations at all, unless a
             notebook plants one on purpose (see module 01-08).
             Signal phase is random, so a model must use frequency, not raw values.
Uses         Fusion, alignment, auditing and shortcut demos. Not a benchmark: results on it
             say what a method *can* do, not how well it does on real data.
"""
