"""Tests for the checker itself ("who checks the checker?").

For every exercise:
  1. the reference solution in solutions/ must PASS,
  2. an unattempted stub (raises NotImplementedError) must be reported as TODO,
  3. every deliberately buggy version below must FAIL.

The buggy versions are the mistakes people actually make (forgetting keepdim, a transpose
in the wrong place, eps before the bias correction, ...). If a check let one of them through,
it would be telling you your code is right when it is not.

The 07 debugging drills are tested against the buggy training functions exactly as they appear
in 07_debugging_drills_and_training_recipe.ipynb (cells starting with "# DRILL").

Run:  python test_exercises.py      (or: pytest test_exercises.py)
"""
import glob
import json
import math
import os
import sys

import torch
from torch import nn

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import ptcheck  # noqa: E402

for f in sorted(glob.glob(os.path.join(HERE, "solutions", "nb0*.py"))):
    ptcheck.load_solutions(open(f).read(), os.path.basename(f))
S = ptcheck.REFERENCE

# ---------------------------------------------------------------------------------------------
# buggy versions, per exercise
# ---------------------------------------------------------------------------------------------
MUTANTS = {}


def mutant(name):
    def deco(fn):
        MUTANTS.setdefault(name, []).append(fn)
        return fn
    return deco


# 01 ------------------------------------------------------------------------------------------
@mutant("01.pairwise_sq_dists")
def _no_clamp(X, Y):
    return (X * X).sum(-1, keepdim=True) + (Y * Y).sum(-1) - 2 * X @ Y.T


@mutant("01.pairwise_sq_dists")
def _no_keepdim(X, Y):          # (N,) + (M,) broadcasts wrongly or crashes
    return ((X * X).sum(-1) + (Y * Y).sum(-1)[:, None] - 2 * X @ Y.T).clamp_min(0).T


@mutant("01.pairwise_sq_dists")
def _uses_cdist(X, Y):
    return torch.cdist(X, Y) ** 2


@mutant("01.stable_softmax")
def _naive_softmax(x, dim=-1):
    e = x.exp()
    return e / e.sum(dim, keepdim=True)


@mutant("01.stable_softmax")
def _no_keepdim_softmax(x, dim=-1):
    e = (x - x.amax()).exp()                      # global max: stable but wrong when rows differ hugely
    return e / e.sum(dim, keepdim=True)


@mutant("01.stable_softmax")
def _uses_builtin(x, dim=-1):
    return torch.softmax(x, dim)


@mutant("01.stable_softmax")
def _wrong_dim(x, dim=-1):
    m = x.amax(dim=-1, keepdim=True)
    e = (x - m).exp()
    return e / e.sum(dim=-1, keepdim=True)


@mutant("01.gather_last_valid")
def _off_by_one(h, lengths):
    return h[torch.arange(h.shape[0]), lengths.clamp_max(h.shape[1] - 1)]


@mutant("01.gather_last_valid")
def _last_position(h, lengths):
    return h[:, -1]


def _split_view_without_transpose(x, H):
    B, T, D = x.shape
    return x.view(B, H, T, D // H)                # the classic bug: right shape, scrambled content


def _merge_without_transpose(x):
    B, H, T, Dh = x.shape
    return x.reshape(B, T, H * Dh)                # forgot to transpose back


MUTANTS["01.split_merge_heads"] = [
    (_split_view_without_transpose, S["01.split_merge_heads"][1]),
    (S["01.split_merge_heads"][0], _merge_without_transpose),
]


@mutant("01.attention_einsum")
def _no_scale(q, k, v, mask=None):
    s = torch.einsum("bhqd,bhkd->bhqk", q, k)
    if mask is not None:
        s = s.masked_fill(~mask, float("-inf"))
    return torch.einsum("bhqk,bhkd->bhqd", s.softmax(-1), v)


@mutant("01.attention_einsum")
def _softmax_wrong_axis(q, k, v, mask=None):
    s = torch.einsum("bhqd,bhkd->bhqk", q, k) / q.shape[-1] ** 0.5
    if mask is not None:
        s = s.masked_fill(~mask, float("-inf"))
    return torch.einsum("bhqk,bhkd->bhqd", s.softmax(-2), v)


@mutant("01.attention_einsum")
def _mask_inverted(q, k, v, mask=None):
    s = torch.einsum("bhqd,bhkd->bhqk", q, k) / q.shape[-1] ** 0.5
    if mask is not None:
        s = s.masked_fill(mask & ~mask.all(-1, keepdim=True), float("-inf"))
    return torch.einsum("bhqk,bhkd->bhqd", s.softmax(-1), v)


@mutant("01.attention_einsum")
def _uses_matmul(q, k, v, mask=None):
    s = q @ k.transpose(-1, -2) / q.shape[-1] ** 0.5
    if mask is not None:
        s = s.masked_fill(~mask, float("-inf"))
    return s.softmax(-1) @ v


@mutant("01.patchify")
def _patchify_naive_reshape(x, p):
    B, C, H, W = x.shape
    return x.reshape(B, (H // p) * (W // p), C * p * p)     # right shape, wrong pixels


@mutant("01.patchify")
def _patchify_channel_last(x, p):
    B, C, H, W = x.shape
    x = x.reshape(B, C, H // p, p, W // p, p).permute(0, 2, 4, 3, 5, 1)   # flattens as (p, p, C)
    return x.reshape(B, -1, C * p * p)


# 02 ------------------------------------------------------------------------------------------
def _value_variant(**overrides):
    Base = S["02.value_engine"]
    return type("BuggyValue", (Base,), overrides)


def _mul_overwrites(self, other):
    other = other if isinstance(other, S["02.value_engine"]) else type(self)(other)
    out = type(self)(self.data * other.data, (self, other), "*")

    def _backward():
        self.grad = other.data * out.grad          # = instead of += : breaks a*a and shared nodes
        other.grad = self.data * out.grad
    out._backward = _backward
    return out


def _tanh_wrong(self):
    t = math.tanh(self.data)
    out = type(self)(t, (self,), "tanh")

    def _backward():
        self.grad += (1 - t) * out.grad
    out._backward = _backward
    return out


def _backward_no_topo(self):
    self.grad = 1.0
    stack = [self]                                  # depth-first, no topological sort
    while stack:
        v = stack.pop()
        v._backward()
        stack.extend(v._prev)


def _pow_wrong(self, k):
    out = type(self)(self.data ** k, (self,), "**")

    def _backward():
        self.grad += k * self.data ** k * out.grad
    out._backward = _backward
    return out


MUTANTS["02.value_engine"] = [
    _value_variant(__mul__=_mul_overwrites),
    _value_variant(tanh=_tanh_wrong),
    _value_variant(backward=_backward_no_topo),
    _value_variant(__pow__=_pow_wrong),
]


@mutant("02.numerical_grad")
def _forward_difference(f, x, eps=1e-6):
    g = torch.zeros_like(x)
    f0 = float(f(x))
    for i in range(x.numel()):
        xp = x.clone().view(-1)
        xp[i] += eps
        g.view(-1)[i] = (float(f(xp.view_as(x))) - f0) / eps
    return g + 1e-3      # forward differences are O(eps) accurate; exaggerate a systematic error to be sure


@mutant("02.numerical_grad")
def _mutates_x(f, x, eps=1e-6):
    g = torch.zeros_like(x)
    for i in range(x.numel()):
        x.view(-1)[i] += eps
        fp = float(f(x))
        x.view(-1)[i] -= 2 * eps
        fm = float(f(x))
        g.view(-1)[i] = (fp - fm) / (2 * eps)       # never restores x[i]
    return g


@mutant("02.numerical_grad")
def _uses_autograd(f, x, eps=1e-6):
    x = x.clone().requires_grad_(True)
    f(x).backward()
    return x.grad


# 03 ------------------------------------------------------------------------------------------
@mutant("03.linear_backward")
def _dW_transposed(x, W, b, dy):
    return dy @ W, x.T @ dy, dy.sum(0)


@mutant("03.linear_backward")
def _db_mean(x, W, b, dy):
    return dy @ W, dy.T @ x, dy.mean(0)


@mutant("03.softmax_ce_backward")
def _ce_no_mean(z, y):
    p = z.softmax(-1)
    p[torch.arange(len(y)), y] -= 1
    return p


@mutant("03.softmax_ce_backward")
def _ce_sign(z, y):
    p = z.softmax(-1)
    p[torch.arange(len(y)), y] -= 1
    return -p / len(y)


@mutant("03.layernorm_backward")
def _ln_ignore_mean_terms(x, gamma, dy, eps=1e-5):
    mu = x.mean(-1, keepdim=True)
    sigma = (x.var(-1, unbiased=False, keepdim=True) + eps).sqrt()
    xhat = (x - mu) / sigma
    return dy * gamma / sigma, (dy * xhat).sum(0), dy.sum(0)


@mutant("03.layernorm_backward")
def _ln_unbiased_var(x, gamma, dy, eps=1e-5):
    mu = x.mean(-1, keepdim=True)
    sigma = (x.var(-1, unbiased=True, keepdim=True) + eps).sqrt()
    xhat = (x - mu) / sigma
    g = dy * gamma
    dx = (g - g.mean(-1, keepdim=True) - xhat * (g * xhat).mean(-1, keepdim=True)) / sigma
    return dx, (dy * xhat).sum(0), dy.sum(0)


@mutant("03.mlp_grads")
def _mlp_wrong_tanh_grad(P, x, y):
    loss, g = S["03.mlp_grads"](P, x, y)
    h = torch.tanh(x @ P["W1"].T + P["b1"])
    dz = S["03.softmax_ce_backward"](h @ P["W2"].T + P["b2"], y)
    da1 = (dz @ P["W2"]) * (1 - h)                  # forgot the square
    g["W1"], g["b1"] = da1.T @ x, da1.sum(0)
    return loss, g


class _SiLUNoChain(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x):
        ctx.save_for_backward(x)
        return x * torch.sigmoid(x)

    @staticmethod
    def backward(ctx, g):
        (x,) = ctx.saved_tensors
        s = torch.sigmoid(x)
        return s * (1 + x * (1 - s))                 # forgot to multiply by grad_out


class _SiLUOverflow(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x):
        ctx.save_for_backward(x)
        return x / (1 + torch.exp(-x))

    @staticmethod
    def backward(ctx, g):
        (x,) = ctx.saved_tensors
        e = torch.exp(-x)
        return g * ((1 + e) + x * e) / (1 + e) ** 2  # exp(50)² overflows float64? no: 5e43 is fine, so kept out


MUTANTS["03.silu_function"] = [_SiLUNoChain]


@mutant("03.hvp")
def _hvp_no_create_graph(f, x, v):
    x = x.detach().requires_grad_(True)
    (g,) = torch.autograd.grad(f(x), x)
    return g * v                                     # "elementwise" guess: wrong for non-diagonal Hessians


@mutant("03.hvp")
def _hvp_uses_library(f, x, v):
    return torch.autograd.functional.hvp(f, x, v)[1]


# 04 ------------------------------------------------------------------------------------------
class _LinearPlainTensor(nn.Module):
    def __init__(self, i, o, bias=True):
        super().__init__()
        self.weight = torch.empty(o, i).uniform_(-1 / math.sqrt(i), 1 / math.sqrt(i))   # not an nn.Parameter
        self.bias = torch.zeros(o) if bias else None

    def forward(self, x):
        return x @ self.weight.T + (self.bias if self.bias is not None else 0)


class _LinearRandn(nn.Module):
    def __init__(self, i, o, bias=True):
        super().__init__()
        self.weight = nn.Parameter(torch.randn(o, i))                                    # std 1: far too big
        self.bias = nn.Parameter(torch.zeros(o)) if bias else None

    def forward(self, x):
        return x @ self.weight.T + (self.bias if self.bias is not None else 0)


class _LinearTransposed(nn.Module):
    def __init__(self, i, o, bias=True):
        super().__init__()
        b = 1 / math.sqrt(i)
        self.weight = nn.Parameter(torch.empty(i, o).uniform_(-b, b))                    # (in, out) layout
        self.bias = nn.Parameter(torch.empty(o).uniform_(-b, b)) if bias else None

    def forward(self, x):
        return x @ self.weight + (self.bias if self.bias is not None else 0)


MUTANTS["04.my_linear"] = [_LinearPlainTensor, _LinearRandn, _LinearTransposed]


class _MLPPythonList(nn.Module):
    def __init__(self, sizes):
        super().__init__()
        self.layers = [nn.Linear(a, b) for a, b in zip(sizes[:-1], sizes[1:])]          # not registered!

    def forward(self, x):
        for i, l in enumerate(self.layers):
            x = l(x)
            if i < len(self.layers) - 1:
                x = torch.relu(x)
        return x


class _MLPReluAtEnd(nn.Module):
    def __init__(self, sizes):
        super().__init__()
        self.layers = nn.ModuleList(nn.Linear(a, b) for a, b in zip(sizes[:-1], sizes[1:]))

    def forward(self, x):
        for l in self.layers:
            x = torch.relu(l(x))
        return x


MUTANTS["04.mlp_modulelist"] = [_MLPPythonList, _MLPReluAtEnd]


class _SGDDampened(S["04.my_sgd"]):
    @torch.no_grad()
    def step(self):
        for gr in self.param_groups:
            for p in gr["params"]:
                if p.grad is None:
                    continue
                g = p.grad + gr["weight_decay"] * p
                st = self.state[p]
                st["buf"] = gr["momentum"] * st.get("buf", torch.zeros_like(p)) + (1 - gr["momentum"]) * g
                p.add_(st["buf"] if gr["momentum"] else g, alpha=-gr["lr"])


class _SGDDecayAfterMomentum(S["04.my_sgd"]):
    @torch.no_grad()
    def step(self):
        for gr in self.param_groups:
            for p in gr["params"]:
                if p.grad is None:
                    continue
                st = self.state[p]
                buf = st["buf"] = gr["momentum"] * st["buf"] + p.grad if "buf" in st else p.grad.clone()
                p.add_(buf + gr["weight_decay"] * p, alpha=-gr["lr"])


MUTANTS["04.my_sgd"] = [_SGDDampened, _SGDDecayAfterMomentum]


def _adamw_variant(no_bias_correction=False, eps_inside=False, coupled_decay=False):
    class _A(torch.optim.Optimizer):
        def __init__(self, params, lr=1e-3, betas=(0.9, 0.999), eps=1e-8, weight_decay=1e-2):
            super().__init__(params, dict(lr=lr, betas=betas, eps=eps, weight_decay=weight_decay))

        @torch.no_grad()
        def step(self):
            for gr in self.param_groups:
                lr, (b1, b2), eps, wd = gr["lr"], gr["betas"], gr["eps"], gr["weight_decay"]
                for p in gr["params"]:
                    if p.grad is None:
                        continue
                    st = self.state[p]
                    if not st:
                        st.update(t=0, m=torch.zeros_like(p), v=torch.zeros_like(p))
                    st["t"] += 1
                    t, g = st["t"], p.grad
                    if coupled_decay:
                        g = g + wd * p
                    else:
                        p.mul_(1 - lr * wd)
                    st["m"].mul_(b1).add_(g, alpha=1 - b1)
                    st["v"].mul_(b2).addcmul_(g, g, value=1 - b2)
                    if no_bias_correction:
                        mh, vh = st["m"], st["v"]
                    else:
                        mh, vh = st["m"] / (1 - b1 ** t), st["v"] / (1 - b2 ** t)
                    denom = (vh + eps).sqrt() if eps_inside else vh.sqrt() + eps
                    p.add_(-lr * mh / denom)
    return _A


MUTANTS["04.my_adamw"] = [_adamw_variant(no_bias_correction=True), _adamw_variant(eps_inside=True),
                          _adamw_variant(coupled_decay=True)]


@mutant("04.warmup_cosine")
def _warmup_from_zero(step, warmup, total, base_lr, min_lr=0.0):
    if step < warmup:
        return base_lr * step / warmup
    return S["04.warmup_cosine"](step, warmup, total, base_lr, min_lr)


@mutant("04.warmup_cosine")
def _cosine_ignores_min(step, warmup, total, base_lr, min_lr=0.0):
    if step < warmup:
        return base_lr * (step + 1) / warmup
    prog = min(1.0, (step - warmup) / max(1, total - warmup))
    return 0.5 * base_lr * (1 + math.cos(math.pi * prog))


@mutant("04.warmup_cosine")
def _no_clamp_after_total(step, warmup, total, base_lr, min_lr=0.0):
    if step < warmup:
        return base_lr * (step + 1) / warmup
    prog = (step - warmup) / max(1, total - warmup)
    return min_lr + 0.5 * (base_lr - min_lr) * (1 + math.cos(math.pi * prog))


@mutant("04.clip_grad_norm")
def _clip_per_param(params, max_norm):
    tot = 0.0
    for p in params:
        if p.grad is None:
            continue
        n = p.grad.norm()
        tot += float(n) ** 2
        if n > max_norm:
            p.grad.mul_(max_norm / n)
    return torch.tensor(tot ** 0.5)


@mutant("04.clip_grad_norm")
def _clip_returns_after(params, max_norm):
    S["04.clip_grad_norm"](params, max_norm)
    return torch.sqrt(sum((p.grad ** 2).sum() for p in params if p.grad is not None))


@mutant("04.clip_grad_norm")
def _clip_always_rescale(params, max_norm):
    grads = [p.grad for p in params if p.grad is not None]
    tot = torch.sqrt(sum((g ** 2).sum() for g in grads))
    for g in grads:
        g.mul_(max_norm / (tot + 1e-6))                  # also scales small gradients UP
    return tot


# 05 ------------------------------------------------------------------------------------------
@mutant("05.pad_collate")
def _collate_left_pad(batch):
    out = S["05.pad_collate"](batch)
    L = out["tokens"].shape[1]
    out["tokens"] = torch.stack([torch.cat([torch.zeros(L - len(s), dtype=torch.long), s]) for s, _ in batch])
    return out


@mutant("05.pad_collate")
def _collate_float(batch):
    out = S["05.pad_collate"](batch)
    out["tokens"] = out["tokens"].float()
    return out


@mutant("05.pad_collate")
def _collate_int_mask(batch):
    out = S["05.pad_collate"](batch)
    out["mask"] = out["mask"].long()
    return out


@mutant("05.train_one_epoch")
def _epoch_mean_of_means(model, loader, opt, loss_fn, device):
    model.train()
    losses = []
    for X, y in loader:
        opt.zero_grad()
        loss = loss_fn(model(X), y)
        loss.backward()
        opt.step()
        losses.append(loss.item())
    return sum(losses) / len(losses)


@mutant("05.train_one_epoch")
def _epoch_no_zero_grad(model, loader, opt, loss_fn, device):
    model.train()
    tot, n = 0.0, 0
    for X, y in loader:
        loss = loss_fn(model(X), y)
        loss.backward()
        opt.step()
        tot += loss.item() * len(y); n += len(y)
    return tot / n


@mutant("05.train_one_epoch")
def _epoch_no_train_mode(model, loader, opt, loss_fn, device):
    tot, n = 0.0, 0
    for X, y in loader:
        opt.zero_grad()
        loss = loss_fn(model(X), y)
        loss.backward()
        opt.step()
        tot += loss.item() * len(y); n += len(y)
    return tot / n


@mutant("05.evaluate")
def _eval_no_eval_mode(model, loader, loss_fn, device):
    with torch.no_grad():
        tot = cor = n = 0
        for X, y in loader:
            o = model(X)
            tot += loss_fn(o, y).item() * len(y); cor += (o.argmax(1) == y).sum().item(); n += len(y)
    return tot / n, cor / n


@mutant("05.evaluate")
def _eval_grad_on(model, loader, loss_fn, device):
    model.eval()
    tot = cor = n = 0
    for X, y in loader:
        o = model(X)
        tot += loss_fn(o, y).item() * len(y); cor += (o.argmax(1) == y).sum().item(); n += len(y)
    return tot / n, cor / n


@mutant("05.evaluate")
def _eval_mean_of_means(model, loader, loss_fn, device):
    model.eval()
    with torch.no_grad():
        ls, accs = [], []
        for X, y in loader:
            o = model(X)
            ls.append(loss_fn(o, y).item()); accs.append((o.argmax(1) == y).float().mean().item())
    return sum(ls) / len(ls), sum(accs) / len(accs)


def _ckpt_model_only():
    def save(f, model, opt, epoch):
        torch.save({"model": model.state_dict(), "epoch": epoch, "rng": torch.get_rng_state()}, f)

    def load(f, model, opt):
        ck = torch.load(f)
        model.load_state_dict(ck["model"]); torch.set_rng_state(ck["rng"])
        return ck["epoch"]
    return save, load


def _ckpt_no_rng():
    def save(f, model, opt, epoch):
        torch.save({"model": model.state_dict(), "opt": opt.state_dict(), "epoch": epoch}, f)

    def load(f, model, opt):
        ck = torch.load(f)
        model.load_state_dict(ck["model"]); opt.load_state_dict(ck["opt"])
        return ck["epoch"]
    return save, load


MUTANTS["05.checkpoint_roundtrip"] = [_ckpt_model_only(), _ckpt_no_rng()]


class _AttnNoMask(S["05.causal_self_attention"]):
    def forward(self, x):
        B, T, D = x.shape
        q, k, v = self.qkv(x).split(D, dim=-1)
        q, k, v = (t.view(B, T, self.h, D // self.h).transpose(1, 2) for t in (q, k, v))
        att = (torch.einsum("bhqd,bhkd->bhqk", q, k) / (D // self.h) ** 0.5).softmax(-1)
        return self.proj(torch.einsum("bhqk,bhkd->bhqd", att, v).transpose(1, 2).reshape(B, T, D))


class _AttnBadMerge(S["05.causal_self_attention"]):
    def forward(self, x):
        B, T, D = x.shape
        q, k, v = self.qkv(x).split(D, dim=-1)
        q, k, v = (t.view(B, T, self.h, D // self.h).transpose(1, 2) for t in (q, k, v))
        att = torch.einsum("bhqd,bhkd->bhqk", q, k) / (D // self.h) ** 0.5
        att = att.masked_fill(~torch.ones(T, T, dtype=torch.bool).tril(), float("-inf")).softmax(-1)
        return self.proj(torch.einsum("bhqk,bhkd->bhqd", att, v).reshape(B, T, D))     # no transpose back


MUTANTS["05.causal_self_attention"] = [_AttnNoMask, _AttnBadMerge]


# 06 ------------------------------------------------------------------------------------------
@mutant("06.pick_device")
def _device_string():
    return "cpu"


@mutant("06.pick_device")
def _device_ignores_mps():
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


@mutant("06.training_memory")
def _mem_forgets_grads(n, optimizer="adamw", param_bytes=4, master_weights=False):
    return S["06.training_memory"](n, optimizer, param_bytes, master_weights) - n * param_bytes


@mutant("06.training_memory")
def _mem_states_in_param_dtype(n, optimizer="adamw", param_bytes=4, master_weights=False):
    slots = {"sgd": 0, "sgd_momentum": 1, "adamw": 2}[optimizer]
    return n * param_bytes * (2 + slots) + (4 * n if master_weights else 0)


@mutant("06.grad_accumulation")
def _accum_no_rescale(model, opt, loss_fn, X, y, k):
    opt.zero_grad()
    for xb, yb in zip(X.chunk(k), y.chunk(k)):
        loss_fn(model(xb), yb).backward()
    opt.step()


@mutant("06.grad_accumulation")
def _accum_divide_by_k(model, opt, loss_fn, X, y, k):
    opt.zero_grad()
    for xb, yb in zip(X.chunk(k), y.chunk(k)):
        (loss_fn(model(xb), yb) / k).backward()     # right only when all micro-batches have equal size
    opt.step()


@mutant("06.grad_accumulation")
def _accum_no_zero(model, opt, loss_fn, X, y, k):
    for xb, yb in zip(X.chunk(k), y.chunk(k)):
        (loss_fn(model(xb), yb) * len(xb) / len(X)).backward()
    opt.step()


@mutant("06.loss_scaling_step")
def _scale_no_unscale(model, opt, closure, scale):
    opt.zero_grad()
    (closure() * scale).backward()
    if not all(bool(torch.isfinite(p.grad).all()) for p in model.parameters()):
        return scale / 2, False
    opt.step()
    return scale, True


@mutant("06.loss_scaling_step")
def _scale_steps_anyway(model, opt, closure, scale):
    opt.zero_grad()
    (closure() * scale).backward()
    ok = True
    for p in model.parameters():
        p.grad.div_(scale); ok &= bool(torch.isfinite(p.grad).all())
    opt.step()
    return (scale if ok else scale / 2), ok


# 07 ------------------------------------------------------------------------------------------
@mutant("07.expected_initial_loss")
def _init_loss_log2(C):
    return math.log2(C)


@mutant("07.expected_initial_loss")
def _init_loss_inverse(C):
    return 1 / C


@mutant("07.lr_range_test")
def _lr_linear(model_fn, X, y, lr_min, lr_max, steps):
    lrs = [lr_min + (lr_max - lr_min) * t / (steps - 1) for t in range(steps)]
    return lrs, [1.0 - 0.001 * t for t in range(steps)]


@mutant("07.lr_range_test")
def _lr_never_sets_lr(model_fn, X, y, lr_min, lr_max, steps):
    model = model_fn()
    opt = torch.optim.SGD(model.parameters(), lr=lr_min)
    f = (lr_max / lr_min) ** (1 / (steps - 1))
    lrs, losses = [], []
    for t in range(steps):
        opt.zero_grad()
        loss = nn.functional.cross_entropy(model(X), y)
        loss.backward(); opt.step()
        lrs.append(lr_min * f ** t); losses.append(loss.item())   # records an lr it never used
    return lrs, losses


def _drills_from_notebook():
    path = os.path.join(HERE, "07_debugging_drills_and_training_recipe.ipynb")
    if not os.path.exists(path):
        return {}
    nb = json.load(open(path))
    out = {}
    ns = {"torch": torch, "nn": nn}
    for cell in nb["cells"]:
        src = "".join(cell["source"])
        if cell["cell_type"] != "code" or not src.startswith("# DRILL "):
            continue
        if src.startswith("# DRILL SETUP"):
            exec(src.split("def val_accuracy")[0], ns)          # make_model only (val_accuracy needs notebook data)
            continue
        k = int(src.split()[2].rstrip(":"))
        exec(src.split("\nmodel, hist =")[0], ns)                # just the (buggy) function definition
        out[k] = ns[f"train_drill{k}"]
    return out


for _k, _fn in _drills_from_notebook().items():
    MUTANTS.setdefault(f"07.drill{_k}", []).append(_fn)


# ---------------------------------------------------------------------------------------------
def _stub(*a, **k):
    raise NotImplementedError


def run():
    problems = []
    for name in ptcheck.CHECKS:
        ref = S.get(name)
        if ref is None:
            problems.append(f"{name}: no reference solution")
            continue
        r = ptcheck.run_quiet(name, ref)
        if r != "pass":
            ptcheck.check(name, ref)
            problems.append(f"{name}: reference solution does not pass ({r})")
        stub = (_stub, _stub) if isinstance(ref, tuple) else _stub
        if name == "02.value_engine":
            stub = type("StubValue", (), {"__init__": lambda self, *a, **k: _stub()})
        elif isinstance(ref, type) and issubclass(ref, torch.autograd.Function):
            stub = type("StubFn", (torch.autograd.Function,), {"forward": staticmethod(_stub), "backward": staticmethod(_stub)})
        elif isinstance(ref, type):
            stub = type("Stub", (ref,), {"__init__": lambda self, *a, **k: _stub()})
        r = ptcheck.run_quiet(name, stub)
        if r != "todo":
            problems.append(f"{name}: an unattempted stub is reported as {r}, expected todo")
        muts = MUTANTS.get(name, [])
        if not muts:
            problems.append(f"{name}: no buggy versions to test the check with")
        for i, m in enumerate(muts):
            r = ptcheck.run_quiet(name, m)
            if r != "fail":
                problems.append(f"{name}: buggy version #{i} ({getattr(m, '__name__', m)}) was reported as {r}")
    n_mut = sum(len(v) for v in MUTANTS.values())
    print(f"{len(ptcheck.CHECKS)} exercises, {n_mut} buggy versions")
    for p in problems:
        print("PROBLEM:", p)
    return problems


def test_checker():
    assert not run()


if __name__ == "__main__":
    sys.exit(1 if run() else 0)
