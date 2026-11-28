"""Small, fast encoders and training helpers shared by course notebooks (CPU friendly)."""
from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


def T(x, dtype=None):
    """numpy -> torch, keeping integer arrays as int64."""
    if isinstance(x, torch.Tensor):
        return x
    x = np.asarray(x)
    if dtype is None:
        dtype = torch.long if np.issubdtype(x.dtype, np.integer) else torch.float32
    return torch.tensor(x, dtype=dtype)


class ImageEncoder(nn.Module):
    """Tiny CNN for 3x24x24 images -> d-dim vector."""
    def __init__(self, d=32, width=16):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(3, width, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),          # 12x12
            nn.Conv2d(width, width, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),      # 6x6
            nn.Flatten(), nn.Linear(width * 36, d))
    def forward(self, x): return self.net(x)


class SignalEncoder(nn.Module):
    """Tiny 1-D CNN for 64-step signals -> d-dim vector."""
    def __init__(self, d=32, width=16):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv1d(1, width, 7, padding=3), nn.ReLU(), nn.MaxPool1d(2),
            nn.Conv1d(width, width, 5, padding=2), nn.ReLU(), nn.AdaptiveAvgPool1d(8),
            nn.Flatten(), nn.Linear(width * 8, d))
    def forward(self, x): return self.net(x.unsqueeze(1))


class BowEncoder(nn.Module):
    """Bag-of-words MLP for captions -> d-dim vector (ignores word order)."""
    def __init__(self, vocab, d=32, hidden=64):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(vocab, hidden), nn.ReLU(), nn.Linear(hidden, d))
    def forward(self, x): return self.net(x)


class Classifier(nn.Module):
    """encoder -> ReLU -> linear head."""
    def __init__(self, encoder, d, n_classes):
        super().__init__()
        self.encoder, self.head = encoder, nn.Sequential(nn.ReLU(), nn.Linear(d, n_classes))
    def forward(self, x): return self.head(self.encoder(x))


def fit(model, X, y, epochs=30, lr=3e-3, batch=128, seed=0, weight_decay=0.0):
    """Mini-batch Adam with cross-entropy. X can be a tensor or a tuple of tensors."""
    g = torch.Generator().manual_seed(seed)
    Xs = X if isinstance(X, tuple) else (X,)
    n = len(y)
    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
    model.train()
    for _ in range(epochs):
        perm = torch.randperm(n, generator=g)
        for i in range(0, n, batch):
            idx = perm[i:i + batch]
            opt.zero_grad()
            F.cross_entropy(model(*[x[idx] for x in Xs]), y[idx]).backward()
            opt.step()
    model.eval()
    return model


@torch.no_grad()
def accuracy(model, X, y):
    Xs = X if isinstance(X, tuple) else (X,)
    return (model(*Xs).argmax(-1) == y).float().mean().item()


def majority_baseline(y_train, y_test):
    vals, counts = np.unique(np.asarray(y_train), return_counts=True)
    return float((np.asarray(y_test) == vals[counts.argmax()]).mean())
