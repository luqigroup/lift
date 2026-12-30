"""The accuracy of a one-dimensional density, and how its weights near zero move (Section 6.1, Appendix C.1)."""
from __future__ import annotations

import math

import torch
from torch import nn

from lift.objectives.density import Weights, energy


def integrate(network: nn.Module, weights: Weights, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """The log-density on the grid ``x`` and ``log Z``, by numerical integration."""
    minus_energy = -energy(network, weights, x)
    log_z = torch.logsumexp(minus_energy, 0) + torch.log(x[1, 0] - x[0, 0])
    return minus_energy - log_z, log_z


def total_variation(log_p: torch.Tensor, log_q: torch.Tensor) -> float:
    """Between two densities given on the same grid."""
    return 0.5 * float((log_p.double().softmax(0) - log_q.double().softmax(0)).abs().sum())


def near_zero(weights: torch.Tensor, threshold: float) -> dict:
    """Weights near zero in ``weights``, with a row for each evaluation and a column for each weight.

    Returns their share at each evaluation and, over the pairs of consecutive evaluations after the first one, the
    median change of a weight near zero and how many weights move away from zero and to zero.
    """
    near = weights <= -math.log(1 - threshold)
    before, after = near[1:-1], near[2:]
    change = (weights[2:] - weights[1:-1]).abs()[before].median()
    return dict(share=near.float().mean(1).tolist(), change=float(change), away=int((before & ~after).sum()),
                to=int((~before & after).sum()))
