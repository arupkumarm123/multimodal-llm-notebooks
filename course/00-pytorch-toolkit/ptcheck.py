"""ptcheck: tiny auto-checker for the module 00 PyTorch exercises.

How it works
------------
* Every exercise has a name such as ``"01.stable_softmax"`` and a check function
  registered with ``@register``. A check calls *your* function on several inputs
  (including nasty edge cases) and compares the result with an independent
  computation, usually PyTorch's own built-in.
* ``check(name, your_fn)`` runs the check and returns the function that later
  cells should use:
    - your function if it passed,
    - the reference solution if you have not attempted it yet
      (it still raises ``NotImplementedError``) or if it failed,
  so you can always keep reading the notebook and come back later.
* Some exercises forbid shortcuts (for example ``torch.softmax`` inside your
  softmax). While your function runs, those names are temporarily replaced by a
  stub that raises ``Forbidden``.

The check functions are deliberately written against PyTorch built-ins or
closed-form maths, *not* against the reference solutions, so a wrong reference
solution would also fail. ``test_exercises.py`` verifies that every reference
solution passes and that a set of deliberately buggy versions fail.

Only depends on torch. Reference solutions live in ``solutions/`` and are loaded
with ``load_solutions``.
"""
from __future__ import annotations

import contextlib
import importlib
import math
import traceback
import types

import torch

__all__ = ["check", "register", "load_solutions", "Forbidden", "REFERENCE", "CHECKS", "status"]

CHECKS: dict = {}       # name -> (check_fn, forbid tuple, hint)
REFERENCE: dict = {}    # name -> reference implementation (from solutions/)
_STATUS: dict = {}      # name -> "pass" | "todo" | "fail"
VERBOSE_TRACEBACK = False


class Forbidden(RuntimeError):
    """Raised when an exercise calls a function it was asked not to use."""


class CheckFailed(AssertionError):
    pass


def register(name, forbid=(), hint=""):
    def deco(fn):
        CHECKS[name] = (fn, tuple(forbid), hint)
        return fn
    return deco


# ----------------------------------------------------------------------------------------------
# forbidding shortcuts
# ----------------------------------------------------------------------------------------------
def _resolve(path):
    parts = path.split(".")
    obj = importlib.import_module(parts[0])
    for i, p in enumerate(parts[1:-1], start=1):
        try:
            obj = getattr(obj, p)
        except AttributeError:
            obj = importlib.import_module(".".join(parts[: i + 1]))
    return obj, parts[-1]


@contextlib.contextmanager
def forbidden(paths):
    saved = []
    try:
        for path in paths:
            owner, attr = _resolve(path)
            if not hasattr(owner, attr):
                continue
            original = getattr(owner, attr)
            own = isinstance(owner, type) and attr in owner.__dict__ or not isinstance(owner, type)

            def _stub(*a, _p=path, **k):
                raise Forbidden(f"this exercise asks you not to use `{_p}`; write it yourself")

            try:
                setattr(owner, attr, _stub)
            except (TypeError, AttributeError):
                continue
            saved.append((owner, attr, original, own))
        yield
    finally:
        for owner, attr, original, own in reversed(saved):
            if own:
                setattr(owner, attr, original)
            else:
                delattr(owner, attr)


class Ctx:
    """Passed to every check. ``ctx.call`` runs the student's function with shortcuts forbidden."""

    def __init__(self, fn, forbid):
        self.fn = fn
        self.forbid = forbid

    def call(self, *args, **kwargs):
        with forbidden(self.forbid):
            return self.fn(*args, **kwargs)

    @contextlib.contextmanager
    def guard(self):
        with forbidden(self.forbid):
            yield


# ----------------------------------------------------------------------------------------------
# assertion helpers (raise CheckFailed with a readable message)
# ----------------------------------------------------------------------------------------------
def expect(cond, msg):
    if not cond:
        raise CheckFailed(msg)


def expect_tensor(x, what="output"):
    expect(isinstance(x, torch.Tensor), f"{what} should be a torch.Tensor, got {type(x).__name__}")


def expect_shape(x, shape, what="output"):
    expect_tensor(x, what)
    expect(tuple(x.shape) == tuple(shape), f"{what} has shape {tuple(x.shape)}, expected {tuple(shape)}")


def expect_close(got, want, what="output", atol=1e-5, rtol=1e-4):
    expect_tensor(got, what)
    want = torch.as_tensor(want)
    expect(tuple(got.shape) == tuple(want.shape),
           f"{what} has shape {tuple(got.shape)}, expected {tuple(want.shape)}")
    if got.dtype != want.dtype and got.is_floating_point() and want.is_floating_point():
        got = got.to(want.dtype)
    expect(bool(torch.isfinite(got).all()) or not bool(torch.isfinite(want).all()),
           f"{what} contains nan/inf but the expected value is finite")
    if not torch.allclose(got.detach().cpu(), want.detach().cpu(), atol=atol, rtol=rtol, equal_nan=True):
        diff = (got.detach().cpu().double() - want.detach().cpu().double()).abs()
        i = int(torch.nan_to_num(diff, nan=float("inf")).flatten().argmax())
        idx = tuple(int(v) for v in torch.unravel_index(torch.tensor(i), want.shape)) if want.dim() else ()
        raise CheckFailed(
            f"{what} differs from the expected value: max abs error {float(torch.nan_to_num(diff, nan=float('inf')).max()):.3g} "
            f"at index {idx} (got {float(got.detach().cpu().flatten()[i]):.6g}, expected {float(want.detach().cpu().flatten()[i]):.6g})")


# ----------------------------------------------------------------------------------------------
# the public entry point
# ----------------------------------------------------------------------------------------------
def _not_implemented_inside(exc):
    return isinstance(exc, NotImplementedError)


def check(name, fn, quiet=False):
    """Run the check for exercise ``name`` on ``fn``; return the implementation later cells should use."""
    if name not in CHECKS:
        raise KeyError(f"unknown exercise {name!r}")
    check_fn, forbid, hint = CHECKS[name]
    ref = REFERENCE.get(name)
    ctx = Ctx(fn, forbid)
    torch_state = torch.get_rng_state()
    try:
        check_fn(ctx)
    except NotImplementedError:
        _STATUS[name] = "todo"
        if not quiet:
            print(f"⏳ {name}: not attempted yet (something raised NotImplementedError). "
                  f"Later cells use the reference solution for now.")
        return ref
    except (CheckFailed, Forbidden) as e:
        _STATUS[name] = "fail"
        if not quiet:
            print(f"❌ {name}: {e}")
            if hint:
                print(f"   hint: {hint}")
            print("   Later cells use the reference solution until this passes.")
        return ref
    except Exception as e:  # the student's code crashed
        _STATUS[name] = "fail"
        if not quiet:
            print(f"❌ {name}: your code raised {type(e).__name__}: {e}")
            if VERBOSE_TRACEBACK:
                traceback.print_exc()
            if hint:
                print(f"   hint: {hint}")
            print("   Later cells use the reference solution until this passes.")
        return ref
    finally:
        torch.set_rng_state(torch_state)
    _STATUS[name] = "pass"
    if not quiet:
        print(f"✅ {name}: passed")
    return fn


def status(prefix=""):
    """Print a one-line summary per exercise checked so far."""
    names = [n for n in CHECKS if n.startswith(prefix)]
    sym = {"pass": "✅", "todo": "⏳", "fail": "❌", None: "·"}
    for n in names:
        print(f"{sym[_STATUS.get(n)]} {n}")


def load_solutions(source, name="solutions"):
    """Execute a solutions module (given as source text) and register its SOLUTIONS dict."""
    mod = types.ModuleType(name)
    exec(compile(source, f"<{name}>", "exec"), mod.__dict__)
    REFERENCE.update(mod.SOLUTIONS)
    return mod


def run_quiet(name, fn):
    """Used by tests: return 'pass' / 'todo' / 'fail' without printing."""
    check(name, fn, quiet=True)
    return _STATUS[name]


# ==============================================================================================
# 01 · tensors, shapes, broadcasting, einsum
# ==============================================================================================
def _g(seed):
    return torch.Generator().manual_seed(seed)


@register("01.pairwise_sq_dists", forbid=("torch.cdist", "torch.nn.functional.pairwise_distance"),
          hint="(x - y)^2 = x^2 + y^2 - 2xy, or broadcast X[:, None, :] - Y[None, :, :]")
def _c(ctx):
    for (n, m, d) in [(5, 7, 3), (1, 4, 2), (6, 1, 16)]:
        X = torch.randn(n, d, generator=_g(n * 100 + m))
        Y = torch.randn(m, d, generator=_g(m * 100 + n))
        got = ctx.call(X, Y)
        want = ((X[:, None, :].double() - Y[None, :, :].double()) ** 2).sum(-1)
        expect_close(got, want.float(), f"dists for X{tuple(X.shape)}, Y{tuple(Y.shape)}", atol=1e-4)
    X = torch.randn(64, 3, generator=_g(1)) * 0.1 + 300.0   # close points far from the origin: cancellation danger
    got = ctx.call(X, X)
    expect(bool((got >= 0).all()), "squared distances must never be negative (clamp tiny negatives from round-off)")
    expect(float(got.diagonal().abs().max()) < 1e-1, "distance from a point to itself should be ~0")


@register("01.stable_softmax",
          forbid=("torch.softmax", "torch.nn.functional.softmax", "torch.Tensor.softmax",
                  "torch.special.softmax", "torch.log_softmax", "torch.nn.functional.log_softmax"),
          hint="subtract the max along `dim` (keepdim=True) before exp")
def _c(ctx):
    x = torch.randn(3, 4, 5, generator=_g(0))
    for dim in (-1, 0, 1):
        expect_close(ctx.call(x, dim=dim), torch.softmax(x, dim=dim), f"softmax along dim={dim}")
    big = torch.tensor([[1000.0, 1001.0, 1002.0], [-1000.0, -1000.0, -1000.0]])
    got = ctx.call(big, dim=-1)
    expect(bool(torch.isfinite(got).all()), "softmax of large logits (±1000) produced nan/inf: not stable")
    expect_close(got, torch.softmax(big, dim=-1), "softmax of large logits")
    ninf = torch.tensor([[0.0, float("-inf"), 1.0]])
    expect_close(ctx.call(ninf, dim=-1), torch.softmax(ninf, dim=-1), "softmax with a -inf (masked) logit")


@register("01.gather_last_valid", hint="index with h[torch.arange(B), lengths - 1], or use gather")
def _c(ctx):
    B, T, D = 4, 6, 3
    h = torch.randn(B, T, D, generator=_g(3))
    lengths = torch.tensor([6, 1, 3, 4])
    got = ctx.call(h, lengths)
    want = torch.stack([h[b, int(lengths[b]) - 1] for b in range(B)])
    expect_close(got, want, "last valid hidden state")


@register("01.split_merge_heads", hint="view as (B, T, H, Dh) then transpose(1, 2); merging needs .contiguous() or reshape")
def _c(ctx):
    split, merge = ctx.fn
    B, T, H, Dh = 2, 5, 3, 4
    x = torch.randn(B, T, H * Dh, generator=_g(4))
    with ctx.guard():
        s = split(x, H)
    expect_shape(s, (B, H, T, Dh), "split_heads(x)")
    for h in range(H):
        expect_close(s[:, h], x[..., h * Dh:(h + 1) * Dh], f"head {h} should hold channels {h*Dh}:{(h+1)*Dh} of every token")
    with ctx.guard():
        m = merge(s)
    expect_shape(m, (B, T, H * Dh), "merge_heads(split_heads(x))")
    expect_close(m, x, "merge_heads(split_heads(x)) should give back x")


@register("01.attention_einsum",
          forbid=("torch.nn.functional.scaled_dot_product_attention", "torch.matmul", "torch.bmm",
                  "torch.Tensor.__matmul__", "torch.Tensor.matmul", "torch.Tensor.bmm"),
          hint="scores = einsum('bhqd,bhkd->bhqk'); masked_fill(~mask, -inf); softmax; einsum('bhqk,bhkd->bhqd')")
def _c(ctx):
    F = torch.nn.functional
    B, H, T, D = 2, 3, 5, 4
    q, k, v = (torch.randn(B, H, T, D, generator=_g(i)) for i in range(3))
    expect_close(ctx.call(q, k, v), F.scaled_dot_product_attention(q, k, v), "attention without a mask")
    causal = torch.ones(T, T).tril().bool()
    expect_close(ctx.call(q, k, v, causal), F.scaled_dot_product_attention(q, k, v, is_causal=True),
                 "attention with a causal mask")
    kv = torch.randn(B, H, 7, D, generator=_g(9))
    expect_close(ctx.call(q, kv, kv), F.scaled_dot_product_attention(q, kv, kv),
                 "cross-attention (5 queries, 7 keys)")
    pad = torch.ones(B, 1, 1, 7, dtype=torch.bool); pad[0, ..., 5:] = False
    expect_close(ctx.call(q, kv, kv, pad), F.scaled_dot_product_attention(q, kv, kv, attn_mask=pad),
                 "cross-attention with a broadcast padding mask of shape (B, 1, 1, 7)")


@register("01.patchify", forbid=("torch.nn.functional.unfold", "torch.Tensor.unfold"),
          hint="reshape to (B, C, H/p, p, W/p, p), permute to (B, H/p, W/p, C, p, p), flatten")
def _c(ctx):
    B, C, Hh, W, p = 2, 3, 8, 12, 4
    x = torch.randn(B, C, Hh, W, generator=_g(5))
    got = ctx.call(x, p)
    want = torch.nn.functional.unfold(x, kernel_size=p, stride=p).transpose(1, 2)  # (B, N, C*p*p), row-major patches
    expect_close(got, want, "patches (row-major order; each patch flattened as C, p, p)")


# ==============================================================================================
# 02 · autograd from scratch
# ==============================================================================================
def _value_vs_torch(Value, build, inputs):
    """build(ops) must use only + - * / ** tanh exp relu log on the given leaves."""
    vs = [Value(x) for x in inputs]
    out = build(vs)
    out.backward()
    ts = [torch.tensor(x, dtype=torch.float64, requires_grad=True) for x in inputs]
    tout = build(ts)
    tout.backward()
    return out, vs, tout, ts


class _TorchOps:
    @staticmethod
    def tanh(x): return x.tanh() if isinstance(x, torch.Tensor) else x.tanh()
    @staticmethod
    def exp(x): return x.exp()
    @staticmethod
    def relu(x): return torch.relu(x) if isinstance(x, torch.Tensor) else x.relu()
    @staticmethod
    def log(x): return x.log()


def _expr_cases():
    o = _TorchOps
    return [
        ("a*b + c", lambda v: v[0] * v[1] + v[2], [2.0, -3.0, 10.0]),
        ("a*a (a used twice)", lambda v: v[0] * v[0], [3.0, 0.0, 0.0]),
        ("tanh(a*b + c)", lambda v: o.tanh(v[0] * v[1] + v[2]), [0.5, -1.5, 0.3]),
        ("exp(a) / b", lambda v: o.exp(v[0]) / v[1], [0.7, 2.5, 0.0]),
        ("a**3 - 2*b", lambda v: v[0] ** 3 - 2 * v[1], [1.3, 0.4, 0.0]),
        ("relu(a) + relu(b)", lambda v: o.relu(v[0]) + o.relu(v[1]), [1.5, -2.0, 0.0]),
        ("log(a*b)", lambda v: o.log(v[0] * v[1]), [2.0, 3.0, 0.0]),
        ("diamond: d=a*b; (d+a)*(d-c), d computed once and reused",
         lambda v: (lambda d: (d + v[0]) * (d - v[2]))(v[0] * v[1]), [1.5, -0.5, 2.0]),
        ("shared chain: d=a*b; e=d*d+d; e*e", lambda v: (lambda d: (lambda e: e * e)(d * d + d))(v[0] * v[1]), [0.7, -1.2, 0.0]),
        ("1 - a and 2 / a (reflected ops)", lambda v: (1 - v[0]) * (2 / v[0]), [0.8, 0.0, 0.0]),
    ]


@register("02.value_engine", hint="every op creates a node with a _backward closure that does child.grad += local_grad * out.grad")
def _c(ctx):
    Value = ctx.fn
    for desc, build, inputs in _expr_cases():
        with ctx.guard():
            out, vs, tout, ts = _value_vs_torch(Value, build, inputs)
        expect(abs(out.data - tout.item()) < 1e-9, f"forward of {desc}: got {out.data:.6g}, expected {tout.item():.6g}")
        for i, (v, t) in enumerate(zip(vs, ts)):
            want = 0.0 if t.grad is None else float(t.grad)
            expect(abs(v.grad - want) < 1e-6,
                   f"d({desc})/d{'abc'[i]}: got {v.grad:.6g}, expected {want:.6g}")


@register("02.numerical_grad", forbid=("torch.autograd.grad", "torch.Tensor.backward", "torch.func.grad"),
          hint="central difference: (f(x + eps*e_i) - f(x - eps*e_i)) / (2*eps), one coordinate at a time")
def _c(ctx):
    A = torch.randn(4, 4, generator=_g(0), dtype=torch.float64)
    A = A @ A.T
    f = lambda x: 0.5 * x @ A @ x + torch.sin(x).sum()
    x = torch.randn(4, generator=_g(1), dtype=torch.float64)
    got = ctx.call(f, x.clone(), 1e-6)
    expect_close(got, A @ x + torch.cos(x), "numerical gradient of 0.5 xᵀAx + Σ sin(x)", atol=1e-5)
    X = torch.randn(2, 3, generator=_g(2), dtype=torch.float64)
    got = ctx.call(lambda z: (z ** 2).sum(), X.clone(), 1e-6)
    expect_close(got, 2 * X, "numerical gradient for a 2-D input (same shape as x)", atol=1e-5)
    x0 = x.clone()
    ctx.call(f, x, 1e-6)
    expect(torch.equal(x, x0), "numerical_grad must leave x unchanged when it returns")


# ==============================================================================================
# 03 · backprop by hand, custom autograd functions
# ==============================================================================================
def _autograd(fn, *tensors, grad_out=None):
    ts = [t.detach().clone().requires_grad_(True) for t in tensors]
    out = fn(*ts)
    out.backward(grad_out if grad_out is not None else torch.ones_like(out))
    return [t.grad for t in ts]


@register("03.linear_backward", forbid=("torch.autograd.grad", "torch.Tensor.backward"),
          hint="y = x Wᵀ + b  ⇒  dx = dy W,  dW = dyᵀ x,  db = dy summed over the batch")
def _c(ctx):
    for shape in [(5, 3, 4), (1, 2, 1)]:
        N, Din, Dout = shape
        x = torch.randn(N, Din, generator=_g(0), dtype=torch.float64)
        W = torch.randn(Dout, Din, generator=_g(1), dtype=torch.float64)
        b = torch.randn(Dout, generator=_g(2), dtype=torch.float64)
        dy = torch.randn(N, Dout, generator=_g(3), dtype=torch.float64)
        dx, dW, db = ctx.call(x, W, b, dy)
        gx, gW, gb = _autograd(lambda x, W, b: x @ W.T + b, x, W, b, grad_out=dy)
        expect_close(dx, gx, f"dx for N,Din,Dout={shape}", atol=1e-9)
        expect_close(dW, gW, f"dW for N,Din,Dout={shape}", atol=1e-9)
        expect_close(db, gb, f"db for N,Din,Dout={shape}", atol=1e-9)


@register("03.softmax_ce_backward", forbid=("torch.autograd.grad", "torch.Tensor.backward"),
          hint="d(mean CE)/dlogits = (softmax(logits) - onehot(targets)) / N")
def _c(ctx):
    F = torch.nn.functional
    for N, C in [(6, 4), (1, 3)]:
        z = torch.randn(N, C, generator=_g(N), dtype=torch.float64) * 3
        y = torch.randint(0, C, (N,), generator=_g(N + 1))
        got = ctx.call(z, y)
        (want,) = _autograd(lambda z: F.cross_entropy(z, y), z)
        expect_close(got, want, f"dlogits for N={N}, C={C}", atol=1e-9)


@register("03.layernorm_backward", forbid=("torch.autograd.grad", "torch.Tensor.backward"),
          hint="with x̂ = (x-μ)/σ and g = dy·γ:  dx = (g - mean(g) - x̂·mean(g·x̂)) / σ  (means over the last dim)")
def _c(ctx):
    F = torch.nn.functional
    for N, D in [(4, 6), (3, 1), (2, 32)]:
        x = torch.randn(N, D, generator=_g(D), dtype=torch.float64) * 2 + 1
        gamma = torch.randn(D, generator=_g(D + 1), dtype=torch.float64)
        beta = torch.randn(D, generator=_g(D + 2), dtype=torch.float64)
        dy = torch.randn(N, D, generator=_g(D + 3), dtype=torch.float64)
        dx, dgamma, dbeta = ctx.call(x, gamma, dy, 1e-5)
        gx, gg, gb = _autograd(lambda x, g, b: F.layer_norm(x, (D,), g, b, 1e-5), x, gamma, beta, grad_out=dy)
        expect_close(dx, gx, f"dx for N,D={N, D}", atol=1e-8)
        expect_close(dgamma, gg, f"dgamma for N,D={N, D}", atol=1e-8)
        expect_close(dbeta, gb, f"dbeta for N,D={N, D}", atol=1e-8)


@register("03.mlp_grads", forbid=("torch.autograd.grad", "torch.Tensor.backward"),
          hint="chain the pieces: linear → tanh (dtanh = 1 - tanh²) → linear → softmax-CE, then go backwards")
def _c(ctx):
    F = torch.nn.functional
    g = _g(7)
    N, D, Hd, C = 8, 5, 6, 3
    P = {"W1": torch.randn(Hd, D, generator=g, dtype=torch.float64) * 0.5,
         "b1": torch.randn(Hd, generator=g, dtype=torch.float64) * 0.1,
         "W2": torch.randn(C, Hd, generator=g, dtype=torch.float64) * 0.5,
         "b2": torch.randn(C, generator=g, dtype=torch.float64) * 0.1}
    x = torch.randn(N, D, generator=g, dtype=torch.float64)
    y = torch.randint(0, C, (N,), generator=g)
    loss, grads = ctx.call({k: v.clone() for k, v in P.items()}, x, y)
    Pt = {k: v.clone().requires_grad_(True) for k, v in P.items()}
    lt = F.cross_entropy(torch.tanh(x @ Pt["W1"].T + Pt["b1"]) @ Pt["W2"].T + Pt["b2"], y)
    lt.backward()
    expect(abs(float(loss) - lt.item()) < 1e-9, f"loss: got {float(loss):.6g}, expected {lt.item():.6g}")
    expect(set(grads) == set(P), f"grads should have keys {sorted(P)}, got {sorted(grads)}")
    for k in P:
        expect_close(grads[k], Pt[k].grad, f"grad of {k}", atol=1e-9)


@register("03.silu_function", forbid=("torch.nn.functional.silu", "torch.nn.SiLU"),
          hint="d/dx [x·σ(x)] = σ(x)·(1 + x·(1 - σ(x))); save x (or σ(x)) in ctx.save_for_backward")
def _c(ctx):
    Fn = ctx.fn
    expect(isinstance(Fn, type) and issubclass(Fn, torch.autograd.Function),
           "SiLU should be a subclass of torch.autograd.Function")
    x = torch.randn(5, 3, generator=_g(0), dtype=torch.float64, requires_grad=True)
    with ctx.guard():
        y = Fn.apply(x)
    expect_close(y, x * torch.sigmoid(x), "forward of SiLU", atol=1e-12)
    with ctx.guard():
        ok = torch.autograd.gradcheck(Fn.apply, (x,), eps=1e-6, atol=1e-5, raise_exception=False)
    expect(ok, "torch.autograd.gradcheck says your backward is wrong")
    xb = torch.tensor([-50.0, 50.0], dtype=torch.float64, requires_grad=True)
    with ctx.guard():
        Fn.apply(xb).sum().backward()
    expect(bool(torch.isfinite(xb.grad).all()), "gradient at x=±50 is nan/inf: compute σ with torch.sigmoid, not 1/(1+exp(-x))")


@register("03.hvp", forbid=("torch.autograd.functional.hvp", "torch.autograd.functional.hessian",
                            "torch.autograd.functional.vhp", "torch.func.hessian"),
          hint="g = grad(f(x), x, create_graph=True); then grad(g @ v, x)")
def _c(ctx):
    A = torch.randn(5, 5, generator=_g(0), dtype=torch.float64)
    A = A + A.T
    f = lambda x: 0.5 * x @ A @ x + (x ** 4).sum() / 4
    x = torch.randn(5, generator=_g(1), dtype=torch.float64)
    v = torch.randn(5, generator=_g(2), dtype=torch.float64)
    got = ctx.call(f, x, v)
    want = A @ v + 3 * x ** 2 * v       # Hessian = A + diag(3x²)
    expect_close(got, want, "Hessian-vector product", atol=1e-9)


# ==============================================================================================
# 04 · modules, initialisation, optimisers
# ==============================================================================================
@register("04.my_linear", forbid=("torch.nn.Linear", "torch.nn.functional.linear"),
          hint="self.weight = nn.Parameter(torch.empty(out, in)); uniform_(-1/sqrt(in), 1/sqrt(in)) for weight and bias")
def _c(ctx):
    nn = torch.nn
    Cls = ctx.fn
    with ctx.guard():
        torch.manual_seed(0)
        m = Cls(64, 32)
    names = dict(m.named_parameters())
    expect(set(names) == {"weight", "bias"}, f"parameters should be named weight and bias, got {sorted(names)}")
    expect_shape(m.weight, (32, 64), "weight")
    expect_shape(m.bias, (32,), "bias")
    expect(set(m.state_dict()) == {"weight", "bias"}, "state_dict should contain exactly weight and bias")
    bound = 1 / math.sqrt(64)
    for nm in ("weight", "bias"):
        p = names[nm].detach()
        expect(float(p.abs().max()) <= bound + 1e-6, f"{nm} values exceed the bound 1/sqrt(fan_in) = {bound:.4f}")
        expect(float(p.std()) > 0.4 * bound / math.sqrt(3), f"{nm} looks (almost) constant; did you initialise it?")
    x = torch.randn(7, 64, generator=_g(1))
    with ctx.guard():
        y = m(x)
    expect_close(y, x @ m.weight.detach().T + m.bias.detach(), "forward")
    with ctx.guard():
        m2 = Cls(3, 2, bias=False)
    expect(set(dict(m2.named_parameters())) == {"weight"}, "with bias=False there should be no bias parameter")


@register("04.mlp_modulelist", hint="store layers in nn.ModuleList, not a Python list, or the optimiser never sees them")
def _c(ctx):
    Cls = ctx.fn
    with ctx.guard():
        torch.manual_seed(0)
        m = Cls([4, 8, 8, 3])
    n = sum(p.numel() for p in m.parameters())
    expect(n == 4 * 8 + 8 + 8 * 8 + 8 + 8 * 3 + 3,
           f"model reports {n} parameters, expected {4*8+8+8*8+8+8*3+3}: are the layers registered?")
    x = torch.randn(5, 4, generator=_g(0))
    with ctx.guard():
        y = m(x)
    expect_shape(y, (5, 3), "output")
    lins = [mod for mod in m.modules() if isinstance(mod, torch.nn.Linear)]
    expect(len(lins) == 3, f"expected 3 nn.Linear submodules, found {len(lins)}")
    h = x
    for i, lin in enumerate(lins):
        h = lin(h)
        if i < len(lins) - 1:
            h = torch.relu(h)
    expect_close(y, h, "forward should be Linear → ReLU → Linear → ReLU → Linear (no activation at the end)")


def _opt_problem(seed=0):
    g = _g(seed)
    W = torch.randn(4, 3, generator=g)
    b = torch.randn(4, generator=g)
    X = torch.randn(32, 3, generator=g)
    Y = torch.randn(32, 4, generator=g)
    return W, b, X, Y


def _run_opt(make_opt, steps=25, seed=0):
    W0, b0, X, Y = _opt_problem(seed)
    W = W0.clone().requires_grad_(True)
    b = b0.clone().requires_grad_(True)
    opt = make_opt([W, b])
    for t in range(steps):
        opt.zero_grad()
        loss = ((X @ W.T + b - Y) ** 2).mean() + (0.0 if t % 3 else 0.1 * (W ** 4).sum())
        loss.backward()
        opt.step()
    return W.detach(), b.detach()


@register("04.my_sgd", forbid=("torch.optim.SGD", "torch.optim._functional.sgd", "torch.optim.sgd.sgd"),
          hint="g = grad + wd·p; buf = momentum·buf + g (buf = g on the first step); p -= lr·buf")
def _c(ctx):
    Cls = ctx.fn
    for kw in [dict(lr=0.05), dict(lr=0.05, momentum=0.9), dict(lr=0.02, momentum=0.8, weight_decay=0.1)]:
        with ctx.guard():
            got = _run_opt(lambda ps: Cls(ps, **kw))
        want = _run_opt(lambda ps: torch.optim.SGD(ps, **kw))
        expect_close(got[0], want[0], f"weights after 25 steps of SGD({kw})", atol=1e-5)
        expect_close(got[1], want[1], f"bias after 25 steps of SGD({kw})", atol=1e-5)
    p = torch.zeros(2, requires_grad=True)
    q = torch.zeros(2, requires_grad=True)  # never gets a gradient
    with ctx.guard():
        opt = Cls([p, q], lr=0.1, momentum=0.9)
        p.sum().backward()
        opt.step()
    expect(bool((q == 0).all()), "parameters whose .grad is None must be skipped")


@register("04.my_adamw", forbid=("torch.optim.AdamW", "torch.optim.Adam", "torch.optim._functional.adamw",
                                 "torch.optim.adamw.adamw", "torch.optim.adam.adam"),
          hint="p *= 1 - lr·wd; m,v EMAs; denom = sqrt(v)/sqrt(1-β2^t) + eps; p -= lr/(1-β1^t) · m/denom")
def _c(ctx):
    Cls = ctx.fn
    for kw in [dict(lr=1e-2), dict(lr=3e-2, betas=(0.8, 0.95), weight_decay=0.1), dict(lr=1e-2, eps=1e-3, weight_decay=0.0)]:
        with ctx.guard():
            got = _run_opt(lambda ps: Cls(ps, **kw))
        want = _run_opt(lambda ps: torch.optim.AdamW(ps, **kw))
        expect_close(got[0], want[0], f"weights after 25 steps of AdamW({kw})", atol=1e-5)
        expect_close(got[1], want[1], f"bias after 25 steps of AdamW({kw})", atol=1e-5)


@register("04.warmup_cosine", hint="linear from 0 to base over `warmup` steps, then half a cosine from base down to min_lr at `total`")
def _c(ctx):
    base, mn, wu, tot = 1e-3, 1e-5, 10, 110
    def want(s):
        if s < wu:
            return base * (s + 1) / wu
        prog = min(1.0, (s - wu) / max(1, tot - wu))
        return mn + 0.5 * (base - mn) * (1 + math.cos(math.pi * prog))
    for s in [0, 1, 5, 9, 10, 11, 60, 109, 110, 500]:
        got = float(ctx.call(s, wu, tot, base, mn))
        expect(abs(got - want(s)) < 1e-9 + 1e-6 * abs(want(s)),
               f"lr at step {s}: got {got:.6g}, expected {want(s):.6g}")


@register("04.clip_grad_norm", forbid=("torch.nn.utils.clip_grad_norm_", "torch.nn.utils.clip_grad.clip_grad_norm_",
                                       "torch.nn.utils.get_total_norm", "torch.nn.utils.clip_grads_with_norm_"),
          hint="total = sqrt(Σ‖g_i‖²) over ALL parameters; if total > max_norm, scale every grad by max_norm/(total + 1e-6)")
def _c(ctx):
    def make(scale):
        g = _g(3)
        ps = [torch.randn(4, 3, generator=g, requires_grad=True), torch.randn(5, generator=g, requires_grad=True),
              torch.zeros(2, requires_grad=True)]
        for p in ps[:2]:
            p.grad = torch.randn(p.shape, generator=g) * scale
        return ps
    for scale, mx in [(10.0, 1.0), (0.01, 1.0)]:
        a, b = make(scale), make(scale)
        with ctx.guard():
            tot = ctx.fn(a, mx)
        want = torch.nn.utils.clip_grad_norm_(b, mx)
        expect(abs(float(tot) - float(want)) < 1e-4 * max(1, float(want)),
               f"returned total norm {float(tot):.6g}, expected {float(want):.6g} (the norm BEFORE clipping)")
        for i in range(2):
            expect_close(a[i].grad, b[i].grad, f"clipped grad of parameter {i} (scale {scale}, max_norm {mx})")


# ==============================================================================================
# 05 · data pipelines and training loops
# ==============================================================================================
@register("05.pad_collate", hint="lengths = tensor([len(s) for s,_ in batch]); torch.zeros(B, maxlen, dtype=long) then copy each sequence")
def _c(ctx):
    batch = [(torch.tensor([3, 4, 5]), 1), (torch.tensor([7]), 0), (torch.tensor([1, 2, 3, 4, 5]), 2)]
    out = ctx.call(batch)
    expect(isinstance(out, dict), "pad_collate should return a dict")
    expect(set(out) >= {"tokens", "lengths", "mask", "labels"}, f"missing keys: {sorted({'tokens','lengths','mask','labels'} - set(out))}")
    expect_shape(out["tokens"], (3, 5), "tokens")
    expect(out["tokens"].dtype == torch.long, "tokens should be int64 (torch.long)")
    expect(torch.equal(out["tokens"], torch.tensor([[3, 4, 5, 0, 0], [7, 0, 0, 0, 0], [1, 2, 3, 4, 5]])),
           f"tokens are wrong (pad with 0 on the right):\n{out['tokens']}")
    expect(torch.equal(out["lengths"], torch.tensor([3, 1, 5])), "lengths are wrong")
    expect(out["mask"].dtype == torch.bool, "mask should be a bool tensor")
    expect(torch.equal(out["mask"], out["tokens"] != 0) or torch.equal(out["mask"], torch.arange(5)[None] < torch.tensor([3, 1, 5])[:, None]),
           "mask should be True at real tokens and False at padding")
    expect(torch.equal(torch.as_tensor(out["labels"]), torch.tensor([1, 0, 2])), "labels are wrong")


def _tiny_task(seed=0, n=50):
    g = _g(seed)
    X = torch.randn(n, 4, generator=g)
    y = (X[:, 0] + X[:, 1] * X[:, 2] > 0).long()
    return torch.utils.data.TensorDataset(X, y)


def _tiny_model(dropout=0.0):
    torch.manual_seed(0)
    return torch.nn.Sequential(torch.nn.Linear(4, 16), torch.nn.ReLU(), torch.nn.Dropout(dropout), torch.nn.Linear(16, 2))


def _ref_epoch(model, loader, opt, loss_fn):
    model.train()
    tot, n = 0.0, 0
    for X, y in loader:
        opt.zero_grad()
        loss = loss_fn(model(X), y)
        loss.backward()
        opt.step()
        tot += loss.item() * len(y)
        n += len(y)
    return tot / n


@register("05.train_one_epoch", hint="model.train(); for each batch: zero_grad, forward, loss, backward, step; average the loss weighted by batch size")
def _c(ctx):
    ds = _tiny_task()
    loss_fn = torch.nn.CrossEntropyLoss()
    m1, m2 = _tiny_model(), _tiny_model()
    m1.eval()
    o1, o2 = torch.optim.SGD(m1.parameters(), lr=0.1, momentum=0.9), torch.optim.SGD(m2.parameters(), lr=0.1, momentum=0.9)
    l1 = torch.utils.data.DataLoader(ds, batch_size=16, shuffle=False)   # 50 = 16+16+16+2: unequal last batch
    for _ in range(2):
        with ctx.guard():
            got = ctx.fn(m1, l1, o1, loss_fn, torch.device("cpu"))
        want = _ref_epoch(m2, l1, o2, loss_fn)
        expect(abs(float(got) - want) < 1e-5,
               f"returned mean loss {float(got):.6f}, expected {want:.6f} (weight each batch by its size; the last batch has 2 samples)")
    expect(m1.training, "train_one_epoch should put the model in training mode (model.train())")
    for (n, p1), p2 in zip(m1.named_parameters(), m2.parameters()):
        expect_close(p1.detach(), p2.detach(), f"parameter {n} after 2 epochs (forgot zero_grad?)", atol=1e-5)


@register("05.evaluate", hint="model.eval() and torch.no_grad(); sum loss*batch_size and correct counts, divide by N at the end")
def _c(ctx):
    ds = _tiny_task(1, 37)
    loader = torch.utils.data.DataLoader(ds, batch_size=8)
    m = _tiny_model(dropout=0.5)
    m.train()
    before = [p.detach().clone() for p in m.parameters()]
    grad_modes = []
    m.register_forward_hook(lambda mod, inp, out: grad_modes.append(torch.is_grad_enabled()))
    with ctx.guard():
        loss, acc = ctx.fn(m, loader, torch.nn.CrossEntropyLoss(), torch.device("cpu"))
        loss2, acc2 = ctx.fn(m, loader, torch.nn.CrossEntropyLoss(), torch.device("cpu"))
    expect(len(grad_modes) > 0 and not any(grad_modes),
           "the forward passes ran with gradient tracking on: wrap the loop in torch.no_grad() (or torch.inference_mode())")
    expect(abs(float(loss) - float(loss2)) < 1e-7, "evaluating twice gave different losses: dropout is still active (model.eval()?)")
    m.eval()
    with torch.no_grad():
        X, y = ds.tensors
        out = m(X)
        wl = float(torch.nn.functional.cross_entropy(out, y))
        wa = float((out.argmax(1) == y).float().mean())
    expect(abs(float(loss) - wl) < 1e-5, f"loss {float(loss):.6f}, expected {wl:.6f} (weighted mean over all 37 samples)")
    expect(abs(float(acc) - wa) < 1e-6, f"accuracy {float(acc):.4f}, expected {wa:.4f}")
    for p, b in zip(m.parameters(), before):
        expect(torch.equal(p.detach(), b), "evaluate must not change the parameters")
        expect(p.grad is None, "evaluate should not compute gradients (wrap in torch.no_grad())")


@register("05.checkpoint_roundtrip", hint="save model.state_dict(), optimizer.state_dict(), the epoch and torch.get_rng_state(); restore all four")
def _c(ctx):
    import io
    save, load = ctx.fn
    ds = _tiny_task(2, 64)
    loss_fn = torch.nn.CrossEntropyLoss()

    def run(epochs, start_model=None, start_opt=None):
        m = start_model or _tiny_model(dropout=0.3)
        o = start_opt or torch.optim.AdamW(m.parameters(), lr=1e-2)
        for _ in range(epochs):
            loader = torch.utils.data.DataLoader(ds, batch_size=16, shuffle=True)
            _ref_epoch(m, loader, o, loss_fn)
        return m, o

    torch.manual_seed(123)
    straight, _ = run(4)
    torch.manual_seed(123)
    m, o = run(2)
    buf = io.BytesIO()
    with ctx.guard():
        save(buf, m, o, epoch=2)
    for _ in range(3):  # disturb global RNG, as if time had passed
        torch.rand(10)
    buf.seek(0)
    m2 = _tiny_model(dropout=0.3)
    o2 = torch.optim.AdamW(m2.parameters(), lr=1e-2)
    with ctx.guard():
        ep = load(buf, m2, o2)
    expect(int(ep) == 2, f"load should return the saved epoch (2), got {ep}")
    resumed, _ = run(2, m2, o2)
    for (n, a), b in zip(straight.named_parameters(), resumed.parameters()):
        expect(torch.equal(a.detach(), b.detach()),
               f"{n}: 2 epochs + save/load + 2 epochs differs from 4 epochs straight "
               f"(optimizer state or RNG state not restored?)")


@register("05.causal_self_attention", forbid=("torch.nn.functional.scaled_dot_product_attention", "torch.nn.MultiheadAttention"),
          hint="qkv = self.qkv(x) → split into q,k,v → split heads → masked softmax(qkᵀ/√d) v → merge heads → self.proj")
def _c(ctx):
    Cls = ctx.fn
    torch.manual_seed(0)
    with ctx.guard():
        m = Cls(d_model=12, n_heads=3)
    expect(hasattr(m, "qkv") and hasattr(m, "proj"), "keep the given submodule names: self.qkv and self.proj")
    x = torch.randn(2, 6, 12, generator=_g(0))
    with ctx.guard():
        y = m(x)
    B, T, D = x.shape
    q, k, v = m.qkv(x).split(D, dim=-1)
    sh = lambda t: t.view(B, T, 3, D // 3).transpose(1, 2)
    o = torch.nn.functional.scaled_dot_product_attention(sh(q), sh(k), sh(v), is_causal=True)
    want = m.proj(o.transpose(1, 2).reshape(B, T, D))
    expect_close(y, want, "output", atol=1e-5)
    x2 = x.clone(); x2[:, 4:] = torch.randn(2, 2, 12, generator=_g(5))
    with ctx.guard():
        y2 = m(x2)
    expect_close(y2[:, :4], y[:, :4], "outputs at positions 0-3 must not change when only positions 4-5 change (causality)")


# ==============================================================================================
# 06 · devices, precision, performance
# ==============================================================================================
@register("06.pick_device", hint="torch.cuda.is_available() → 'cuda'; torch.backends.mps.is_available() → 'mps'; else 'cpu'")
def _c(ctx):
    d = ctx.call()
    expect(isinstance(d, torch.device), f"return a torch.device, got {type(d).__name__}")
    want = "cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu")
    expect(d.type == want, f"on this machine the best device is {want!r}, got {d.type!r}")
    from unittest import mock
    with mock.patch("torch.cuda.is_available", return_value=False), mock.patch("torch.backends.mps.is_available", return_value=True):
        d2 = ctx.call()
    expect(d2.type == "mps", "when CUDA is missing but MPS is available, pick 'mps'")
    with mock.patch("torch.cuda.is_available", return_value=False), mock.patch("torch.backends.mps.is_available", return_value=False):
        d3 = ctx.call()
    expect(d3.type == "cpu", "with no accelerator, pick 'cpu'")


@register("06.training_memory", hint="bytes = n_params·(weight + grad + optimiser-state bytes); AdamW keeps 2 fp32 states, SGD+momentum 1, SGD 0")
def _c(ctx):
    n = 1_000_000
    cases = [(dict(optimizer="adamw", param_bytes=4), 16 * n), (dict(optimizer="sgd", param_bytes=4), 8 * n),
             (dict(optimizer="sgd_momentum", param_bytes=4), 12 * n),
             (dict(optimizer="adamw", param_bytes=2, master_weights=True), 2 * n + 2 * n + 4 * n + 8 * n)]
    for kw, want in cases:
        got = ctx.call(n, **kw)
        expect(int(got) == want, f"training_memory({n:,}, {kw}) = {int(got):,} bytes, expected {want:,}")


@register("06.grad_accumulation", hint="split into micro-batches; loss_i = loss_fn(model(x_i), y_i) * len(x_i)/len(x); backward each; ONE step at the end")
def _c(ctx):
    torch.manual_seed(0)
    X = torch.randn(30, 5, generator=_g(0)); y = torch.randint(0, 3, (30,), generator=_g(1))
    def make():
        torch.manual_seed(0)
        m = torch.nn.Sequential(torch.nn.Linear(5, 8), torch.nn.Tanh(), torch.nn.Linear(8, 3))
        return m, torch.optim.SGD(m.parameters(), lr=0.5)
    loss_fn = torch.nn.CrossEntropyLoss()
    for k in (1, 3, 4):       # 4 → micro-batches of unequal size (8, 8, 8, 6)
        m1, o1 = make(); m2, o2 = make()
        with ctx.guard():
            ctx.fn(m1, o1, loss_fn, X, y, k)
        o2.zero_grad(); loss_fn(m2(X), y).backward(); o2.step()
        for (n, a), b in zip(m1.named_parameters(), m2.parameters()):
            expect_close(a.detach(), b.detach(), f"{n} after one accumulated step with {k} micro-batches vs one full-batch step", atol=1e-6)
    m1, o1 = make()
    for p in m1.parameters():
        p.grad = torch.ones_like(p) * 100       # stale gradients from a previous step
    m2, o2 = make()
    with ctx.guard():
        ctx.fn(m1, o1, loss_fn, X, y, 2)
    o2.zero_grad(); loss_fn(m2(X), y).backward(); o2.step()
    expect_close(next(m1.parameters()).detach(), next(m2.parameters()).detach(),
                 "result when .grad already held stale values (zero the grads before accumulating)", atol=1e-6)


@register("06.loss_scaling_step", hint="(loss*scale).backward(); unscale grads; if any non-finite → zero grads, skip step, scale *= 0.5; else step")
def _c(ctx):
    def make():
        torch.manual_seed(0)
        m = torch.nn.Linear(3, 1)
        return m, torch.optim.SGD(m.parameters(), lr=0.1)
    X = torch.randn(8, 3, generator=_g(0)); y = torch.randn(8, 1, generator=_g(1))
    m1, o1 = make(); m2, o2 = make()
    with ctx.guard():
        new_scale, stepped = ctx.fn(m1, o1, lambda: ((m1(X) - y) ** 2).mean(), 1024.0)
    o2.zero_grad(); ((m2(X) - y) ** 2).mean().backward(); o2.step()
    expect(bool(stepped), "with finite gradients the step should be taken")
    expect(float(new_scale) == 1024.0, f"with finite gradients keep the scale (got {new_scale})")
    expect_close(m1.weight.detach(), m2.weight.detach(), "weights after a scaled step (did you unscale the gradients?)", atol=1e-6)
    m3, o3 = make()
    w0 = m3.weight.detach().clone()
    with ctx.guard():
        new_scale, stepped = ctx.fn(m3, o3, lambda: (m3(X) * float("inf")).mean(), 1024.0)
    expect(not stepped, "with inf gradients the step must be skipped")
    expect(float(new_scale) == 512.0, f"after an overflow halve the scale: expected 512, got {new_scale}")
    expect(torch.equal(m3.weight.detach(), w0), "parameters changed although the step should have been skipped")


# ==============================================================================================
# 07 · debugging drills and the training recipe
# ==============================================================================================
@register("07.expected_initial_loss", hint="a classifier that knows nothing predicts uniform probabilities: loss = -log(1/C)")
def _c(ctx):
    for C in (2, 10, 1000):
        got = float(ctx.call(C))
        expect(abs(got - math.log(C)) < 1e-6, f"C={C}: got {got:.4f}, expected {math.log(C):.4f}")


def _drill_data(seed=0, n=512):
    g = _g(seed)
    X = torch.randn(n, 2, generator=g) * 1.5
    r = X.norm(dim=1)
    y = ((torch.atan2(X[:, 1], X[:, 0]) + r * 1.5).sin() > 0).long()
    return X, y


def _train_drill(train_fn, seed=0):
    X, y = _drill_data(seed)
    Xv, yv = _drill_data(seed + 100, 512)
    model, hist = train_fn(X, y, seed)
    model.eval()
    with torch.no_grad():
        out = model(Xv)
        pred = out.argmax(1) if out.shape[1] > 1 else (out[:, 0] > 0.5).long()
        acc = float((pred == yv).float().mean())
    return acc, hist


def _register_drill(k, thr, hint):
    @register(f"07.drill{k}", hint=hint)
    def _c(ctx):
        with ctx.guard():
            acc, hist = _train_drill(ctx.fn)
        expect(acc >= thr, f"validation accuracy {acc:.3f} is below {thr}: the bug is still there")


for _k, _thr, _hint in [
    (1, 0.94, "look at what happens to .grad between steps"),
    (2, 0.94, "what does nn.CrossEntropyLoss already apply to its input?"),
    (3, 0.94, "print the shapes of the two tensors the loss compares"),
    (4, 0.94, "after shuffling, is X[i] still paired with y[i]?"),
    (5, 0.94, "is the model you return the one the optimiser was updating?"),
    (6, 0.94, "print optimizer.param_groups[0]['lr'] every few steps"),
    (7, 0.94, "the learning rate was tuned for a loss averaged over the batch"),
]:
    _register_drill(_k, _thr, _hint)


@register("07.lr_range_test", hint="multiply lr by a constant factor each step; record (lr, loss); stop when loss > 4 × best or is nan")
def _c(ctx):
    X, y = _drill_data(0)
    def model_fn():
        torch.manual_seed(0)
        return torch.nn.Sequential(torch.nn.Linear(2, 64), torch.nn.ReLU(), torch.nn.Linear(64, 2))
    with ctx.guard():
        lrs, losses = ctx.fn(model_fn, X, y, 1e-5, 10.0, 100)
    lrs, losses = list(map(float, lrs)), list(map(float, losses))
    expect(len(lrs) == len(losses) and len(lrs) >= 20, "return two equal-length lists with at least 20 entries")
    expect(abs(lrs[0] - 1e-5) / 1e-5 < 1e-3, f"the first lr should be lr_min=1e-5, got {lrs[0]:.3g}")
    ratios = [b / a for a, b in zip(lrs, lrs[1:])]
    expect(max(ratios) / min(ratios) < 1.0001, "lr should grow geometrically (constant ratio between steps)")
    expect(lrs[-1] <= 10.0 * 1.0001, "lr must not exceed lr_max")
    expect(min(losses) < losses[0] - 0.05, "the loss never went down: are you stepping the optimiser with the current lr?")
    expect(all(math.isfinite(v) for v in losses), "stop before recording nan/inf losses")
