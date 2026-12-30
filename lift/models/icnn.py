"""Input-convex neural network (Section 3.1)."""
from __future__ import annotations

import math
from typing import Callable

import torch
import torch.nn.functional as F
from torch import nn


class ICNN(nn.Module):
    """Convex in its input, in each output, when the parameters named in ``nonnegative`` are non-negative."""

    def __init__(self, input_size: int, hidden_size: int = 128, n_hidden: int = 3, output_size: int = 1,
                 activation: Callable = F.softplus, quadratic: float = 0.01, skip: bool = True,
                 output_bias: bool = False) -> None:
        super().__init__()
        self.activation, self.quadratic = activation, quadratic
        self.first = nn.Linear(input_size, hidden_size)
        self.hidden = nn.ModuleList(nn.Linear(hidden_size, hidden_size) for _ in range(n_hidden - 1))
        self.skips = nn.ModuleList(nn.Linear(input_size, hidden_size, bias=False)
                                   for _ in range(n_hidden - 1 if skip else 0))
        self.last = nn.Linear(hidden_size, output_size, bias=output_bias)
        self.last_skip = nn.Linear(input_size, output_size, bias=False) if skip else None
        self.nonnegative = [*(f"hidden.{i}.weight" for i in range(n_hidden - 1)), "last.weight"]
        self.reset_parameters()

    def reset_parameters(self) -> None:
        """Absolute values of Gaussian samples for the non-negative weights, of variance ``pi / 2m`` for ``m`` inputs."""
        for layer in (*self.hidden, self.last):
            m = layer.weight.shape[1]
            layer.weight.data = (math.sqrt(math.pi / (2 * m)) * torch.randn_like(layer.weight)).abs()
            if layer.bias is not None:
                layer.bias.data.zero_()
        for layer in (self.first, *self.skips, self.last_skip):
            if layer is not None:
                nn.init.xavier_uniform_(layer.weight)
        self.first.bias.data.zero_()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        z = self.activation(self.first(x))
        for i, layer in enumerate(self.hidden):
            z = self.activation(layer(z) + self.skips[i](x) if self.skips else layer(z))
        out = self.last(z)
        if self.last_skip is not None:
            out = out + self.last_skip(x)
        return out + self.quadratic * x.square().sum(-1, keepdim=True) if self.quadratic else out


def hoedt_klambauer_(network: ICNN) -> ICNN:
    """The initialization of Hoedt and Klambauer (2023): log-normal weights and negative biases."""
    for layer in (*network.hidden, network.last):
        m = layer.weight.shape[1]
        d = 6 * (math.pi - 1) + (m - 1) * (3 * math.sqrt(3) + 2 * math.pi - 6)
        mean, variance = math.sqrt(6 * math.pi / (m * d)), 1 / m
        spread = math.log(1 + variance / mean**2)
        layer.weight.data = torch.exp(math.log(mean) - spread / 2 + math.sqrt(spread) * torch.randn_like(layer.weight))
        if layer.bias is not None:
            layer.bias.data.fill_(-math.sqrt(3 * m / d))
    nn.init.normal_(network.first.weight, 0.0, math.sqrt(1 / network.first.weight.shape[1]))
    network.first.bias.data.zero_()
    return network
