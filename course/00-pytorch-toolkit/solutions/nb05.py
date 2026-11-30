"""Reference solutions for 00-05 (data pipelines and training loops)."""
import torch
from torch import nn


def pad_collate(batch, pad_id=0):
    seqs, labels = zip(*batch)
    lengths = torch.tensor([len(s) for s in seqs])
    tokens = torch.full((len(seqs), int(lengths.max())), pad_id, dtype=torch.long)
    for i, s in enumerate(seqs):
        tokens[i, : len(s)] = s
    mask = torch.arange(tokens.shape[1])[None, :] < lengths[:, None]
    return {"tokens": tokens, "lengths": lengths, "mask": mask, "labels": torch.as_tensor(labels)}


def train_one_epoch(model, loader, optimizer, loss_fn, device):
    model.train()
    total, n = 0.0, 0
    for X, y in loader:
        X, y = X.to(device), y.to(device)
        optimizer.zero_grad(set_to_none=True)
        loss = loss_fn(model(X), y)
        loss.backward()
        optimizer.step()
        total += loss.item() * len(y)     # .item() syncs with the device; fine at this scale
        n += len(y)
    return total / n


@torch.no_grad()
def evaluate(model, loader, loss_fn, device):
    model.eval()
    total, correct, n = 0.0, 0, 0
    for X, y in loader:
        X, y = X.to(device), y.to(device)
        out = model(X)
        total += loss_fn(out, y).item() * len(y)
        correct += (out.argmax(-1) == y).sum().item()
        n += len(y)
    return total / n, correct / n


def save_checkpoint(f, model, optimizer, epoch):
    torch.save({"model": model.state_dict(), "optimizer": optimizer.state_dict(),
                "epoch": epoch, "torch_rng": torch.get_rng_state()}, f)


def load_checkpoint(f, model, optimizer):
    ck = torch.load(f)                    # weights_only=True by default in recent PyTorch: tensors and plain containers only
    model.load_state_dict(ck["model"])
    optimizer.load_state_dict(ck["optimizer"])
    torch.set_rng_state(ck["torch_rng"])
    return ck["epoch"]


class CausalSelfAttention(nn.Module):
    def __init__(self, d_model, n_heads):
        super().__init__()
        assert d_model % n_heads == 0
        self.h = n_heads
        self.qkv = nn.Linear(d_model, 3 * d_model)
        self.proj = nn.Linear(d_model, d_model)

    def forward(self, x):
        B, T, D = x.shape
        q, k, v = self.qkv(x).split(D, dim=-1)
        q, k, v = (t.view(B, T, self.h, D // self.h).transpose(1, 2) for t in (q, k, v))
        att = torch.einsum("bhqd,bhkd->bhqk", q, k) / (D // self.h) ** 0.5
        causal = torch.ones(T, T, dtype=torch.bool, device=x.device).tril()
        att = att.masked_fill(~causal, float("-inf")).softmax(-1)
        y = torch.einsum("bhqk,bhkd->bhqd", att, v)
        return self.proj(y.transpose(1, 2).reshape(B, T, D))


SOLUTIONS = {
    "05.pad_collate": pad_collate,
    "05.train_one_epoch": train_one_epoch,
    "05.evaluate": evaluate,
    "05.checkpoint_roundtrip": (save_checkpoint, load_checkpoint),
    "05.causal_self_attention": CausalSelfAttention,
}
