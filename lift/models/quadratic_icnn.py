"""The energy that is fit to the posterior of an inverse problem (Appendix C.4)."""
from __future__ import annotations

import math

import torch
from torch import nn

from lift.models.icnn import ICNN, hoedt_klambauer_


class QuadraticICNN(ICNN):
    """``ICNN(u) + c |u|^2 / 2 + u^T Q u / 2`` with two hidden layers and a trained ``Q`` that starts at ``1 - c``."""

    def __init__(self, input_size: int, hidden_size: int, c: float = 0.01) -> None:
        super().__init__(input_size, hidden_size, n_hidden=2, quadratic=c / 2)
        self.root = nn.Parameter(math.sqrt(1 - c) * torch.eye(input_size))

    def forward(self, u: torch.Tensor) -> torch.Tensor:
        return super().forward(u) + 0.5 * (u @ self.root.tril()).square().sum(-1, keepdim=True)


def initialize_(network: QuadraticICNN) -> QuadraticICNN:
    """Weights as Hoedt and Klambauer (2023), with their biases for softplus, and the minimum of the energy at zero."""
    first, skip = (nn.init.kaiming_uniform_(layer.weight, nonlinearity="linear").detach().clone()
                   for layer in (network.first, network.skips[0]))
    hoedt_klambauer_(network)
    network.first.weight.data, network.skips[0].weight.data = first, skip
    mean_of_softplus = 0.8060591833
    network.hidden[0].bias.data *= math.sqrt(2 * math.pi) * mean_of_softplus
    network.last_skip.weight.data.zero_()
    zero = torch.zeros(1, first.shape[1], requires_grad=True)
    network.last_skip.weight.data = -torch.autograd.grad(network(zero).sum(), zero)[0]
    return network
