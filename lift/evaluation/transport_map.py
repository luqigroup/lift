"""Samples of the posterior under a transport map."""
from __future__ import annotations

import torch
from torch import nn


def sample_posterior(network: nn.Module, y: torch.Tensor, z: torch.Tensor, chunk: int = 256) -> torch.Tensor:
    """The inverse of the map at the standard normal samples ``z``: the minimizers in ``x`` of ``F(x, y) - <z, x>``."""
    samples = []
    for part in z.split(chunk):
        x = torch.zeros_like(part, requires_grad=True)
        optimizer = torch.optim.LBFGS([x], max_iter=300, line_search_fn="strong_wolfe")

        def closure() -> torch.Tensor:
            value = network(x, y.expand(len(part), -1)).sum() - (part * x).sum()
            x.grad, = torch.autograd.grad(value, x)
            return value

        optimizer.step(closure)
        samples.append(x.detach())
    return torch.cat(samples)
