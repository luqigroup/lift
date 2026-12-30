"""What the ways to keep the weights of a network non-negative share."""
from __future__ import annotations

import copy
import math

import torch
from torch import nn
from torch.func import functional_call


class Method(nn.Module):
    """A network whose parameters are computed from the parameters that this module trains.

    ``network.nonnegative`` names the weights that must be non-negative.
    """

    def __init__(self, network: nn.Module) -> None:
        super().__init__()
        self.network, self.nonnegative = network, list(network.nonnegative)

    def weights(self, batch: torch.Tensor | None = None) -> dict[str, torch.Tensor]:
        """The parameters of the network, which under the lift depend on the mini-batch ``batch``."""
        raise NotImplementedError

    def after_step(self) -> None:
        """Called after each optimizer step; PGD projects here."""

    def forward(self, x: torch.Tensor, batch: torch.Tensor | None = None) -> torch.Tensor:
        """The network at ``x``, with the weights for ``batch``, or for ``x`` itself when no ``batch`` is given."""
        return functional_call(self.network, self.weights(x if batch is None else batch), (x,))

    @torch.no_grad()
    def trained_network(self, reference: torch.Tensor | None = None) -> nn.Module:
        """The network with stored weights, evaluated once for the samples ``reference`` (Section 4.2)."""
        network = copy.deepcopy(self.network)
        for name, value in self.weights(reference).items():
            network.get_parameter(name).data = value.clone()
        return network.requires_grad_(True)

    @torch.no_grad()
    def near_zero(self, batch: torch.Tensor | None = None, threshold: float = 0.05) -> float:
        """The share of the non-negative weights at which the derivative of softplus is at most ``threshold``."""
        weights = self.weights(batch)
        flat = torch.cat([weights[name].flatten() for name in self.nonnegative])
        return float((flat <= -math.log(1 - threshold)).float().mean())
