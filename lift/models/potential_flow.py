"""Convex potential flows in two dimensions (Appendix C.3), rewritten from the code of Huang et al. (2021)
(https://github.com/CW-Huang/CP-Flow, MIT)."""
from __future__ import annotations

import math
from typing import Sequence

import torch
import torch.nn.functional as F
from torch import nn

from lift.models.method import Method
from lift.models.stored import Stored


def activation(x: torch.Tensor) -> torch.Tensor:
    """The mean of the positive part of ``x`` plus standard normal noise, minus its value at zero."""
    z = math.sqrt(math.pi / 2)
    return (z * x * torch.erf(x / math.sqrt(2)) + torch.exp(-x.square() / 2) + z * x) / (2 * z) - 1 / (2 * z)


def symmetric(x: torch.Tensor) -> torch.Tensor:
    return activation(x) - x / 2


class ActNorm(nn.Module):
    """A shift and a scale of each entry; the first mini-batch leaves with zero mean and unit standard deviation."""

    def __init__(self, size: int) -> None:
        super().__init__()
        self.shift, self.log_scale = nn.Parameter(torch.zeros(size)), nn.Parameter(torch.zeros(size))
        self.register_buffer("initialized", torch.tensor(False))

    def scale(self) -> torch.Tensor:
        return self.log_scale.exp() + 1e-3

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if not self.initialized:
            self.shift.data = -x.detach().mean(0)
            self.log_scale.data = -torch.log(x.detach().std(0, correction=0) + 1e-6)
            self.initialized.fill_(True)
        return (x + self.shift) * self.scale()


class Potential(nn.Module):
    """A positive multiple of an input-convex network, plus ``|x|^2 / 2``.

    In each hidden layer after the first, half of the units read only the input. The output of a layer with
    non-negative weights is divided by the number of its inputs.
    """

    def __init__(self, hidden_size: int, n_hidden: int) -> None:
        super().__init__()
        half, later = hidden_size // 2, range(n_hidden - 1)
        self.first = nn.Linear(2, hidden_size)
        self.hidden = nn.ModuleList(nn.Linear(hidden_size, half) for _ in later)
        self.last = nn.Linear(hidden_size, 1, bias=False)
        self.skips = nn.ModuleList(nn.Linear(2, half) for _ in later)
        self.last_skip = nn.Linear(2, 1, bias=False)
        self.inputs = nn.ModuleList(nn.Linear(2, half) for _ in later)
        self.norms = nn.ModuleList(ActNorm(half) for _ in later)
        self.last_norm = ActNorm(1)
        self.multiple = nn.Parameter(torch.zeros(1))
        self.nonnegative = [*(f"hidden.{i}.weight" for i in later), "last.weight"]
        for layer in (*self.hidden, self.last):  # the initial values are those of the unconstrained weights
            layer.weight.data = F.softplus(layer.weight.data)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        z = symmetric(self.first(x))
        for layer, skip, inputs, norm in zip(self.hidden, self.skips, self.inputs, self.norms):
            z = torch.cat([activation(norm(layer(z) / z.shape[1] + skip(x))), symmetric(inputs(x))], 1)
        z = self.last_norm(self.last(z) / z.shape[1] + self.last_skip(x))
        return F.softplus(self.multiple) * z + x.square().sum(1, keepdim=True) / 2


def transport(potential: Method, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """The gradient of ``potential`` at ``x``, with the weights for ``x``, and the log-determinant of its Hessian."""
    training = torch.is_grad_enabled()
    with torch.enable_grad():
        x = x.clone().requires_grad_()
        y, = torch.autograd.grad(potential(x, x.detach()).sum(), x, create_graph=True)
        (a, b), (c, d) = [torch.autograd.grad(y[:, i].sum(), x, create_graph=training, retain_graph=True)[0].unbind(1)
                          for i in range(2)]
    return y if training else y.detach(), torch.log(a * d - b * c)


class PotentialFlow(nn.Module):
    """Blocks of an ``ActNorm`` and the gradient of a potential that take samples to a standard normal density."""

    def __init__(self, potentials: Sequence[Method]) -> None:
        super().__init__()
        self.potentials = nn.ModuleList(potentials)
        self.norms = nn.ModuleList(ActNorm(2) for _ in range(len(potentials) + 1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """The logarithm of the density at ``x``."""
        total = 0.0
        for norm, potential in zip(self.norms, self.potentials):
            x, log_det = transport(potential, norm(x))
            total = total + log_det
        x = self.norms[-1](x)
        total = total + sum(norm.scale().log().sum() for norm in self.norms)
        return total - x.square().sum(1) / (2 + 1e-5) - math.log(2 * math.pi)  # 1e-5 as in their code

    @torch.no_grad()
    def trained(self, reference: torch.Tensor) -> PotentialFlow:
        """The flow with stored weights, evaluated once for ``reference`` as the preceding blocks transport it."""
        potentials, x = [], reference
        for norm, potential in zip(self.norms, self.potentials):
            x = norm(x)
            potentials.append(Stored(potential.trained_network(x), "pgd"))
            x, _ = transport(potentials[-1], x)
        flow = PotentialFlow(potentials)
        flow.norms = self.norms
        return flow
