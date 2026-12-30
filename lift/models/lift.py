"""The lift: the unconstrained weights of a network as the output of a hypernetwork (Section 4)."""
from __future__ import annotations

from typing import Sequence

import torch
import torch.nn.functional as F
from torch import nn

from lift.models.method import Method
from lift.models.stored import POSITIVE


class MeanOfFeatures(nn.Module):
    """The average over a mini-batch of the features of each sample."""

    def __init__(self, features: nn.Module, chunk: int = 8192) -> None:
        super().__init__()
        self.features, self.chunk = features, chunk

    def forward(self, batch: torch.Tensor) -> torch.Tensor:
        return sum(len(part) / len(batch) * self.features(part).mean(0) for part in batch.split(self.chunk))


def fully_connected(input_size: int, sizes: Sequence[int]) -> MeanOfFeatures:
    """Features from fully connected layers, each followed by the positive part."""
    layers = []
    for m, n in zip((input_size, *sizes), sizes):
        layers += [nn.Linear(m, n), nn.ReLU()]
    return MeanOfFeatures(nn.Sequential(*layers))


class Lift(Method):
    """A network whose weights are ``psi(b + A z(X))`` for the summary ``z(X)`` of the mini-batch ``X``.

    Args:
        network: names its non-negative weights in ``network.nonnegative``.
        summary: maps a mini-batch to a vector of ``size`` entries.
        size: the size ``K`` of the summary.
        normalize: ``"none"``, ``"standardize"`` (zero mean and unit standard deviation over the entries) or
            ``"norm"`` (the Euclidean norm is ``norm``).
        offset: where ``b`` starts for the non-negative weights: a number, or a tensor for each name.
        only_weights: the hypernetwork outputs the non-negative weights and the other parameters are stored.
        divide: ``A z`` is divided by ``K``, with standard normal entries of ``A`` at the start.
        positive: the function ``psi``, one of ``POSITIVE``.
    """

    def __init__(self, network: nn.Module, summary: nn.Module, size: int, normalize: str = "standardize",
                 norm: float = 0.5, offset: float | dict[str, torch.Tensor] = -2.0, only_weights: bool = False,
                 divide: bool = False, positive: str = "softplus") -> None:
        super().__init__(network)
        if normalize not in ("none", "standardize", "norm"):
            raise ValueError(f"normalize must be 'none', 'standardize' or 'norm', got {normalize!r}")
        self.summary, self.positive = summary, POSITIVE[positive][0]
        self.normalize, self.norm, self.divide = normalize, norm, divide
        params = dict(network.named_parameters())
        self.names = [name for name in params if name in self.nonnegative or not only_weights]
        self.last = nn.ModuleList(nn.Linear(size, params[name].numel()) for name in self.names)
        for name, layer in zip(self.names, self.last):
            params[name].requires_grad_(False)
            if divide:
                nn.init.normal_(layer.weight)
            if isinstance(offset, dict) and name in offset:
                layer.bias.data.copy_(offset[name].flatten())
            elif not isinstance(offset, dict) and name in self.nonnegative:
                nn.init.constant_(layer.bias, offset)

    def unconstrained(self, batch: torch.Tensor) -> dict[str, torch.Tensor]:
        """What the hypernetwork outputs for ``batch``, before ``psi``."""
        z = self.summary(batch)
        if self.normalize == "standardize":
            z = (z - z.mean()) / (z.std() + 1e-5)
        elif self.normalize == "norm":
            z = self.norm * z / (z.norm() + 1e-8)
        scale = z.numel() if self.divide else 1
        return {name: (F.linear(z, layer.weight) / scale + layer.bias).view_as(self.network.get_parameter(name))
                for name, layer in zip(self.names, self.last)}

    def weights(self, batch: torch.Tensor) -> dict[str, torch.Tensor]:
        params = dict(self.network.named_parameters())
        params.update({name: self.positive(value) if name in self.nonnegative else value
                       for name, value in self.unconstrained(batch).items()})
        return params
