"""The convex image regularizer of Ehrhardt, Mukherjee and Wong (2026), rewritten from their code
(https://github.com/hsw43/icnn_primal_dual, commit bb0d0bd, MIT license), and the features that the lift computes."""
from __future__ import annotations

from typing import Sequence

import torch
import torch.nn.functional as F
from torch import nn

from lift.models.lift import MeanOfFeatures


class Regularizer(nn.Module):
    """A convolution, averages over 16 by 16 pixels, and two fully connected layers with non-negative weights."""

    nonnegative = ["hidden.weight", "last.weight"]

    def __init__(self, image_size: int = 256, n_filters: int = 32, slope: float = 0.2,
                 smoothing: float = 0.01) -> None:
        super().__init__()
        self.slope, self.smoothing = slope, smoothing
        self.convolution = nn.Conv2d(1, n_filters, 5, padding=2)
        self.hidden = nn.Linear(n_filters * (image_size // 16) ** 2, image_size)
        self.last = nn.Linear(image_size, 1)

    def start_near_zero(self) -> None:
        """The initial non-negative weights of the pipeline, uniform on [0, 0.01]."""
        for layer in (self.hidden, self.last):
            layer.weight.data = 0.01 * torch.rand(layer.weight.shape)

    def relu(self, x: torch.Tensor) -> torch.Tensor:
        """The positive part, quadratic between zero and ``smoothing``."""
        s = self.smoothing
        return x.clamp(0, s) ** 2 / (2 * s) + x.clamp(min=s) - s

    def leaky_relu(self, x: torch.Tensor) -> torch.Tensor:
        return self.slope * x + (1 - self.slope) * self.relu(x)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        z = F.avg_pool2d(self.leaky_relu(self.convolution(x)), 16).flatten(1)
        return self.last(self.relu(self.hidden(z)))


def convolutional(channels: Sequence[int], size: int) -> MeanOfFeatures:
    """Features from convolutions of stride two, an average over the pixels, and a fully connected layer."""
    layers = []
    for m, n in zip((1, *channels), channels):
        layers += [nn.Conv2d(m, n, 3, stride=2, padding=1), nn.ReLU()]
    layers += [nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(channels[-1], size), nn.ReLU()]
    return MeanOfFeatures(nn.Sequential(*layers), chunk=64)
