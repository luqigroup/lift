"""Networks whose non-negative weights are stored: PGD, direct softplus, and their variants (Section 3.2)."""
from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn

from lift.models.method import Method


def softplus_inverse(weight: torch.Tensor) -> torch.Tensor:
    return torch.log(torch.expm1(weight.clamp(min=1e-8)))


#: a positive function of an unconstrained weight, and its inverse
POSITIVE = {
    "softplus": (F.softplus, softplus_inverse),
    "exponential": (torch.exp, torch.log),
    "square": (torch.square, torch.sqrt),
}
#: what follows an optimizer step when the weights themselves are stored
AFTER_STEP = {
    "pgd": lambda w: w.clamp(min=0.0),
    "sivaprasad": lambda w: torch.where(w < 0, torch.exp(w.clamp(max=0.0) - 5.0), w),
}


def stored_values(network: nn.Module) -> dict[str, torch.Tensor]:
    """The parameters of ``network`` as direct softplus stores them."""
    return {name: softplus_inverse(p.data) if name in network.nonnegative else p.data.clone()
            for name, p in network.named_parameters()}


class Stored(Method):
    """A network that starts at the weights of ``network`` and stores them as ``rule`` says.

    ``pgd`` and ``sivaprasad`` store the weights, and ``softplus``, ``exponential`` and ``square`` the unconstrained
    weights that this function maps to them.
    """

    def __init__(self, network: nn.Module, rule: str) -> None:
        super().__init__(network)
        if rule not in POSITIVE and rule not in AFTER_STEP:
            raise ValueError(f"rule must be one of {[*POSITIVE, *AFTER_STEP]}, got {rule!r}")
        self.rule = rule
        if rule in POSITIVE:
            for name in self.nonnegative:
                p = network.get_parameter(name)
                p.data = POSITIVE[rule][1](p.data)

    def weights(self, batch: torch.Tensor | None = None) -> dict[str, torch.Tensor]:
        params = dict(self.network.named_parameters())
        if self.rule in POSITIVE:
            params.update({name: POSITIVE[self.rule][0](params[name]) for name in self.nonnegative})
        return params

    @torch.no_grad()
    def after_step(self) -> None:
        if self.rule in AFTER_STEP:
            for name in self.nonnegative:
                p = self.network.get_parameter(name)
                p.copy_(AFTER_STEP[self.rule](p))
