"""The loss that fits the gradient of an energy to that of the negative logarithm of a density."""
from __future__ import annotations

from typing import Callable

import torch


def gradient_matching(energy: Callable, pairs: torch.Tensor) -> torch.Tensor:
    """The mean of ``|grad E(u) - g|^2`` over the rows ``(u, g)`` of ``pairs``."""
    u, g = pairs.chunk(2, dim=1)
    u = u.clone().requires_grad_(True)
    gradient = torch.autograd.grad(energy(u).sum(), u, create_graph=True)[0]
    return (gradient - g).square().sum(1).mean()
