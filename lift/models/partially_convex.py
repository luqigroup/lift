"""The partially convex network of Wang et al. (2024), https://github.com/EmoryMLIP/PCP-Map, and the summary for it."""
from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn


class PartiallyConvex(nn.Module):
    """``F(x, y)``, strongly convex in ``x`` when the parameters named in ``nonnegative`` are non-negative."""

    def __init__(self, input_size: int, data_size: int, hidden_size: int = 128, hidden_data_size: int = 64,
                 n_hidden: int = 4) -> None:
        super().__init__()
        sizes = [input_size, *[hidden_size] * n_hidden, 1]
        data_sizes = [data_size, *[hidden_data_size] * n_hidden]
        self.data = nn.ModuleList(nn.Linear(m, n) for m, n in zip(data_sizes, data_sizes[1:]))
        self.shifts = nn.ModuleList(nn.Linear(m, n, bias=False) for m, n in zip(data_sizes, sizes[1:]))
        self.layers = nn.ModuleList(nn.Linear(m, n) for m, n in zip(sizes, sizes[1:]))
        self.gates = nn.ModuleList(nn.Linear(m, n) for m, n in zip(data_sizes, sizes))
        self.skip_gates = nn.ModuleList(nn.Linear(m, input_size) for m in data_sizes[1:])
        self.skips = nn.ModuleList(nn.Linear(input_size, n, bias=False) for n in sizes[2:])
        self.scale = nn.Parameter(torch.zeros(1))
        self.quadratic = nn.Parameter(torch.tensor([0.1, 0.1]))
        self.nonnegative = [f"layers.{k}.weight" for k in range(n_hidden + 1)]

    def forward(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        z = self.layers[0](x * F.relu(self.gates[0](y))) + self.shifts[0](y)
        for data, layer, gate, skip, skip_gate, shift in zip(self.data, self.layers[1:], self.gates[1:], self.skips,
                                                             self.skip_gates, self.shifts[1:]):
            y = F.elu(data(y))
            z = layer(F.softplus(z) * F.relu(gate(y))) / z.shape[-1] + skip(x * skip_gate(y)) + shift(y)
        quadratic = F.relu(self.quadratic[0]) + F.softplus(self.quadratic[1])
        return F.softplus(self.scale) * z + quadratic * x.square().sum(-1, keepdim=True) / 2


def silu_layers(*sizes: int) -> nn.Sequential:
    """Fully connected layers with the SiLU activation in between."""
    modules = [module for m, n in zip(sizes, sizes[1:]) for module in (nn.Linear(m, n), nn.SiLU())]
    return nn.Sequential(*modules[:-1])


class SummaryOfPairs(nn.Module):
    """Maps a mini-batch of pairs ``(x, y)`` to a vector, by further layers after the averages over the mini-batch."""

    def __init__(self, input_size: int, data_size: int, size: int) -> None:
        super().__init__()
        self.trained = nn.Parameter(0.1 * torch.randn(8))
        self.parts = nn.ModuleList(nn.ModuleList([silu_layers(m, 64, 32), silu_layers(32, 16, 16)])
                                   for m in (input_size, data_size))
        self.joint = nn.Sequential(silu_layers(8 + 2 * 16, 128, 128, size), nn.SiLU())

    def forward(self, batch: tuple[torch.Tensor, torch.Tensor]) -> torch.Tensor:
        averages = [after(features(part).mean(0)) for part, (features, after) in zip(batch, self.parts)]
        return self.joint(torch.cat([self.trained, *averages]))
