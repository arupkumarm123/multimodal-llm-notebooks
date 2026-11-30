"""Reference solutions for 00-07 (debugging drills and the training recipe).

The drill fixes are one-line changes. Each fixed function below has a comment that names the bug.
"""
import math
import torch
from torch import nn


def expected_initial_loss(num_classes):
    # uniform prediction p = 1/C for the true class  ⇒  cross-entropy = -log(1/C) = log C
    return math.log(num_classes)


def make_model(n_out=2):
    return nn.Sequential(nn.Linear(2, 64), nn.ReLU(), nn.Linear(64, 64), nn.ReLU(), nn.Linear(64, n_out))


def train_fixed(X, y, seed, epochs=40, batch=64):
    """The correct version every drill should end up as (drill 3 may keep its 1-output model, see below)."""
    torch.manual_seed(seed)
    model = make_model()                                         # drill 2: no Softmax layer at the end
    opt = torch.optim.SGD(model.parameters(), lr=0.1, momentum=0.9)   # drill 5: build the optimiser on THIS model
    sched = torch.optim.lr_scheduler.StepLR(opt, step_size=10, gamma=0.5)
    loss_fn = nn.CrossEntropyLoss()                              # drill 7: mean, not sum
    hist = []
    for _ in range(epochs):
        perm = torch.randperm(len(X))
        Xs, ys = X[perm], y[perm]                                # drill 4: the SAME permutation for X and y
        for i in range(0, len(X), batch):
            xb, yb = Xs[i:i + batch], ys[i:i + batch]
            opt.zero_grad()                                      # drill 1: clear old gradients
            loss = loss_fn(model(xb), yb)
            loss.backward()
            opt.step()
            hist.append(loss.item())
        sched.step()                                             # drill 6: StepLR counts epochs, so step once per epoch
    return model, hist


def train_fixed_mse(X, y, seed, epochs=40, batch=64):
    """Drill 3 fixed while keeping its regression-style setup: squeeze (N, 1) → (N,) before comparing."""
    torch.manual_seed(seed)
    model = make_model(n_out=1)
    opt = torch.optim.SGD(model.parameters(), lr=0.1, momentum=0.9)
    sched = torch.optim.lr_scheduler.StepLR(opt, step_size=10, gamma=0.5)
    hist = []
    for _ in range(epochs):
        perm = torch.randperm(len(X))
        Xs, ys = X[perm], y[perm]
        for i in range(0, len(X), batch):
            xb, yb = Xs[i:i + batch], ys[i:i + batch]
            opt.zero_grad()
            loss = ((model(xb).squeeze(1) - yb.float()) ** 2).mean()
            loss.backward()
            opt.step()
            hist.append(loss.item())
        sched.step()
    return model, hist


def lr_range_test(model_fn, X, y, lr_min=1e-5, lr_max=10.0, steps=100, batch=64, diverge=4.0):
    model = model_fn()
    opt = torch.optim.SGD(model.parameters(), lr=lr_min, momentum=0.9)
    loss_fn = nn.CrossEntropyLoss()
    factor = (lr_max / lr_min) ** (1 / (steps - 1))
    g = torch.Generator().manual_seed(0)
    lrs, losses, best = [], [], float("inf")
    for t in range(steps):
        lr = lr_min * factor ** t
        for group in opt.param_groups:
            group["lr"] = lr
        idx = torch.randint(0, len(X), (batch,), generator=g)
        opt.zero_grad()
        loss = loss_fn(model(X[idx]), y[idx])
        if not math.isfinite(loss.item()) or loss.item() > diverge * best:
            break
        loss.backward()
        opt.step()
        lrs.append(lr)
        losses.append(loss.item())
        best = min(best, loss.item())
    return lrs, losses


SOLUTIONS = {
    "07.expected_initial_loss": expected_initial_loss,
    "07.drill1": train_fixed,
    "07.drill2": train_fixed,
    "07.drill3": train_fixed_mse,
    "07.drill4": train_fixed,
    "07.drill5": train_fixed,
    "07.drill6": train_fixed,
    "07.drill7": train_fixed,
    "07.lr_range_test": lr_range_test,
}
