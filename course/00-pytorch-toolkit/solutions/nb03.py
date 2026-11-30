"""Reference solutions for 00-03 (backprop by hand, autograd tools)."""
import torch


def linear_backward(x, W, b, dy):
    # y = x W^T + b with x (N, Din), W (Dout, Din), dy (N, Dout)
    dx = dy @ W            # (N, Din)
    dW = dy.T @ x          # (Dout, Din)
    db = dy.sum(0)         # (Dout,)
    return dx, dW, db


def softmax_ce_backward(logits, targets):
    N = logits.shape[0]
    p = logits.softmax(-1)
    p[torch.arange(N), targets] -= 1
    return p / N


def layernorm_backward(x, gamma, dy, eps=1e-5):
    mu = x.mean(-1, keepdim=True)
    var = x.var(-1, unbiased=False, keepdim=True)
    sigma = (var + eps).sqrt()
    xhat = (x - mu) / sigma
    dgamma = (dy * xhat).sum(0)
    dbeta = dy.sum(0)
    g = dy * gamma
    dx = (g - g.mean(-1, keepdim=True) - xhat * (g * xhat).mean(-1, keepdim=True)) / sigma
    return dx, dgamma, dbeta


def mlp_grads(P, x, y):
    N = x.shape[0]
    # forward
    a1 = x @ P["W1"].T + P["b1"]
    h = torch.tanh(a1)
    z = h @ P["W2"].T + P["b2"]
    logp = z - z.logsumexp(-1, keepdim=True)
    loss = -logp[torch.arange(N), y].mean()
    # backward
    dz = softmax_ce_backward(z, y)
    dh, dW2, db2 = linear_backward(h, P["W2"], P["b2"], dz)
    da1 = dh * (1 - h ** 2)
    _, dW1, db1 = linear_backward(x, P["W1"], P["b1"], da1)
    return loss, {"W1": dW1, "b1": db1, "W2": dW2, "b2": db2}


class SiLU(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x):
        s = torch.sigmoid(x)
        ctx.save_for_backward(x, s)
        return x * s

    @staticmethod
    def backward(ctx, grad_out):
        x, s = ctx.saved_tensors
        return grad_out * s * (1 + x * (1 - s))


def hvp(f, x, v):
    x = x.detach().requires_grad_(True)
    (g,) = torch.autograd.grad(f(x), x, create_graph=True)
    (hv,) = torch.autograd.grad(g @ v, x)
    return hv


SOLUTIONS = {
    "03.linear_backward": linear_backward,
    "03.softmax_ce_backward": softmax_ce_backward,
    "03.layernorm_backward": layernorm_backward,
    "03.mlp_grads": mlp_grads,
    "03.silu_function": SiLU,
    "03.hvp": hvp,
}
