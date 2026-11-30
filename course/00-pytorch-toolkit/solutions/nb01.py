"""Reference solutions for 00-01 (tensors, shapes, broadcasting, einsum).

Try the exercises first: these are here so you can compare once your version passes,
or unblock yourself after a real attempt.
"""
import torch


def pairwise_sq_dists(X, Y):
    # ||x - y||^2 = ||x||^2 + ||y||^2 - 2 x.y : O(N*M) memory instead of the O(N*M*D)
    # needed by broadcasting X[:, None, :] - Y[None, :, :].
    # Round-off can make the result slightly negative (catastrophic cancellation), so clamp.
    xx = (X * X).sum(-1, keepdim=True)          # (N, 1)
    yy = (Y * Y).sum(-1)                        # (M,)
    return (xx + yy - 2 * X @ Y.T).clamp_min(0)


def stable_softmax(x, dim=-1):
    m = x.amax(dim=dim, keepdim=True)
    m = torch.where(torch.isfinite(m), m, torch.zeros_like(m))   # a row that is all -inf stays nan, like torch
    e = (x - m).exp()
    return e / e.sum(dim=dim, keepdim=True)


def gather_last_valid(h, lengths):
    B = h.shape[0]
    return h[torch.arange(B), lengths - 1]
    # gather version: idx = (lengths - 1).view(B, 1, 1).expand(B, 1, h.shape[-1]); h.gather(1, idx).squeeze(1)


def split_heads(x, n_heads):
    B, T, D = x.shape
    return x.view(B, T, n_heads, D // n_heads).transpose(1, 2)     # (B, H, T, Dh)


def merge_heads(x):
    B, H, T, Dh = x.shape
    return x.transpose(1, 2).reshape(B, T, H * Dh)    # reshape copies because the transpose is not contiguous


def attention_einsum(q, k, v, mask=None):
    d = q.shape[-1]
    scores = torch.einsum("bhqd,bhkd->bhqk", q, k) / d ** 0.5
    if mask is not None:
        scores = scores.masked_fill(~mask, float("-inf"))
    w = scores.softmax(dim=-1)
    return torch.einsum("bhqk,bhkd->bhqd", w, v)


def patchify(x, p):
    B, C, H, W = x.shape
    x = x.reshape(B, C, H // p, p, W // p, p)
    x = x.permute(0, 2, 4, 1, 3, 5)                    # (B, H/p, W/p, C, p, p)
    return x.reshape(B, (H // p) * (W // p), C * p * p)


SOLUTIONS = {
    "01.pairwise_sq_dists": pairwise_sq_dists,
    "01.stable_softmax": stable_softmax,
    "01.gather_last_valid": gather_last_valid,
    "01.split_merge_heads": (split_heads, merge_heads),
    "01.attention_einsum": attention_einsum,
    "01.patchify": patchify,
}
