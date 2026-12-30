"""Normalizing flow with recursive coupling layers (Kruse et al., 2021)."""
from __future__ import annotations

import math

import torch
from torch import nn


class Coupling(nn.Module):
    """The first half of the coordinates scales and shifts the second, and each half is transformed likewise."""

    def __init__(self, size: int, hidden_size: int, vector_size: int) -> None:
        super().__init__()
        self.sizes = (size // 2, size - size // 2)
        if size == 1:
            return
        last = nn.Linear(hidden_size, 2 * self.sizes[1])
        nn.init.normal_(last.weight, std=0.01)
        nn.init.zeros_(last.bias)
        self.scale_and_shift = nn.Sequential(nn.Linear(self.sizes[0] + vector_size, hidden_size), nn.ReLU(),
                                             nn.Linear(hidden_size, hidden_size), nn.ReLU(), last)
        self.first, self.second = (Coupling(n, hidden_size, vector_size) for n in self.sizes)

    def forward(self, z: torch.Tensor, vector: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """The transformed samples and the log-determinants of the Jacobian."""
        if self.sizes[0] == 0:
            return z, z.new_zeros(len(z))
        a, b = z.split(self.sizes, 1)
        x, log_det_x = self.first(a, vector)
        log_scale, shift = self.scale_and_shift(torch.cat([a, vector], 1)).chunk(2, 1)
        log_scale = log_scale.clamp(-5, 5)
        y, log_det_y = self.second(b, vector)
        return torch.cat([x, (y - shift) / log_scale.exp()], 1), log_det_x + log_det_y - log_scale.sum(1)


class NormalizingFlow(nn.Module):
    """Coupling layers, each followed by a fixed permutation, that all read the trained ``vector``."""

    def __init__(self, size: int, hidden_size: int, n_layers: int = 4, vector_size: int = 8) -> None:
        super().__init__()
        self.size = size
        self.vector = nn.Parameter(0.1 * torch.randn(vector_size))
        self.layers = nn.ModuleList(Coupling(size, hidden_size, vector_size) for _ in range(n_layers))
        self.register_buffer("orders", torch.stack([torch.randperm(size) for _ in range(n_layers)]))

    def sample(self, n: int) -> tuple[torch.Tensor, torch.Tensor]:
        """``n`` samples and their log-densities."""
        y = torch.randn(n, self.size, device=self.vector.device)
        log_q = -0.5 * y.square().sum(1) - 0.5 * self.size * math.log(2 * math.pi)
        vector, log_det = self.vector.expand(n, -1), 0.0
        for layer, order in zip(self.layers, self.orders):
            y, change = layer(y, vector)
            y, log_det = y[:, order], log_det + change
        return y, log_q - log_det
