"""The training loss of a learned convex regularizer (Lunz et al., 2018; Mukherjee et al., 2020)."""
from __future__ import annotations

from typing import Callable

import torch
import torch.nn.functional as F


def match_means(images: torch.Tensor, clean: torch.Tensor) -> torch.Tensor:
    """``images`` in [0, 1], each shifted by a constant to the mean of its clean image."""
    images = images.clamp(0, 1)
    shift = clean.mean((1, 2, 3), keepdim=True) - images.mean((1, 2, 3), keepdim=True)
    return (images + shift).clamp(0, 1)


def adversarial_loss(regularizer: Callable, clean: torch.Tensor, masked: torch.Tensor, penalty: float) -> torch.Tensor:
    """The mean value on clean images minus that on masked ones, with a penalty on gradients of norm above one."""
    difference = regularizer(clean).mean() - regularizer(masked).mean()
    t = torch.rand(len(clean), 1, 1, 1, device=clean.device)
    between = (clean + t * (masked - clean)).requires_grad_()
    gradient, = torch.autograd.grad(regularizer(between).sum(), between, create_graph=True)
    return difference + penalty * F.relu(gradient.flatten(1).norm(dim=1) - 1).square().mean()
