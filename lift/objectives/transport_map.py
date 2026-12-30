"""The likelihood of a transport map, the gradient of a potential that is convex in the unknown (Wang et al., 2024)."""
from __future__ import annotations

import math

import torch
from torch import nn
from torch.func import functional_call, grad, jacfwd, vmap


def negative_log_likelihood(network: nn.Module, params: dict[str, torch.Tensor], x: torch.Tensor,
                            y: torch.Tensor) -> torch.Tensor:
    """``-log p(x | y)`` of each pair, when the gradient in ``x`` of the potential is standard normal."""
    def transport(x: torch.Tensor, y: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        z = grad(lambda x: functional_call(network, params, (x, y)).squeeze())(x)
        return z, z

    hessian, z = vmap(jacfwd(transport, has_aux=True))(x, y)
    half_log_determinant = torch.linalg.cholesky(hessian).diagonal(dim1=-2, dim2=-1).log().sum(-1)
    return (z.square() + math.log(2 * math.pi)).sum(-1) / 2 - 2 * half_log_determinant
