"""Samples of ``exp(-E)`` by the Metropolis-adjusted Langevin algorithm (Roberts and Tweedie, 1996)."""
from __future__ import annotations

import math
from typing import Callable

import torch


def value_and_gradient(energy: Callable, u: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    u = u.detach().requires_grad_(True)
    value = energy(u).squeeze(-1)
    return value.detach(), torch.autograd.grad(value.sum(), u)[0]


def langevin(energy: Callable, u: torch.Tensor, generator: torch.Generator, step: float = 0.5, adapt: int = 1000,
             n_steps: int = 1500, every: int = 500, acceptance: float = 0.6) -> torch.Tensor:
    """The states of the chains that start at ``u``, every ``every`` steps after ``adapt`` steps that set ``step``."""
    value, gradient = value_and_gradient(energy, u)
    states = []
    for t in range(1, adapt + n_steps + 1):
        noise = math.sqrt(2 * step) * torch.randn(u.shape, generator=generator, dtype=u.dtype)
        v = u - step * gradient + noise
        value_v, gradient_v = value_and_gradient(energy, v)
        backward = (u - v + step * gradient_v).square().sum(1)
        log_ratio = value - value_v + (noise.square().sum(1) - backward) / (4 * step)
        accept = torch.rand(len(u), generator=generator, dtype=u.dtype).log() < log_ratio
        u, gradient = (torch.where(accept[:, None], a, b) for a, b in ((v, u), (gradient_v, gradient)))
        value = torch.where(accept, value_v, value)
        if t <= adapt:
            step *= math.exp(0.5 * (accept.double().mean().item() - acceptance))
        elif (t - adapt) % every == 0:
            states.append(u)
    return torch.cat(states)
