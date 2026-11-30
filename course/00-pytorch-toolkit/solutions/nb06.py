"""Reference solutions for 00-06 (devices, precision, performance)."""
import torch


def pick_device():
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def training_memory(n_params, optimizer="adamw", param_bytes=4, master_weights=False):
    state_slots = {"sgd": 0, "sgd_momentum": 1, "adamw": 2}[optimizer]
    weights = n_params * param_bytes
    grads = n_params * param_bytes
    master = n_params * 4 if master_weights else 0
    states = n_params * 4 * state_slots          # optimiser states kept in fp32
    return weights + grads + master + states


def grad_accumulation_step(model, optimizer, loss_fn, X, y, n_micro):
    optimizer.zero_grad(set_to_none=True)
    N = len(X)
    for xb, yb in zip(X.chunk(n_micro), y.chunk(n_micro)):
        # loss_fn returns a mean over the micro-batch; re-weight so the sum equals the full-batch mean
        (loss_fn(model(xb), yb) * (len(xb) / N)).backward()
    optimizer.step()


def loss_scaling_step(model, optimizer, closure, scale):
    optimizer.zero_grad(set_to_none=True)
    (closure() * scale).backward()
    finite = True
    for p in model.parameters():
        if p.grad is not None:
            p.grad.div_(scale)
            finite &= bool(torch.isfinite(p.grad).all())
    if not finite:
        optimizer.zero_grad(set_to_none=True)
        return scale * 0.5, False
    optimizer.step()
    return scale, True


SOLUTIONS = {
    "06.pick_device": pick_device,
    "06.training_memory": training_memory,
    "06.grad_accumulation": grad_accumulation_step,
    "06.loss_scaling_step": loss_scaling_step,
}
