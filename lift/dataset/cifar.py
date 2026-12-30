"""The CIFAR-10 images as vectors, normalized per color (Appendix C.7)."""
from __future__ import annotations

import torch
from projorg import datadir
from torchvision.datasets import CIFAR10

MEAN, STD = (0.4914, 0.4822, 0.4465), (0.2470, 0.2435, 0.2616)


def images(train: bool) -> tuple[torch.Tensor, torch.Tensor]:
    """Images, downloaded on first use, and their labels."""
    data = CIFAR10(datadir("cifar10"), train=train, download=True)
    x = torch.from_numpy(data.data).permute(0, 3, 1, 2) / 255
    x = (x - torch.tensor(MEAN)[:, None, None]) / torch.tensor(STD)[:, None, None]
    return x.flatten(1), torch.tensor(data.targets)


def cifar10(seed: int, n_validation: int = 5000) -> tuple[tuple[torch.Tensor, torch.Tensor], ...]:
    """Training, validation, and test images with their labels; ``seed`` selects the validation images."""
    x, y = images(train=True)
    order = torch.randperm(len(x), generator=torch.Generator().manual_seed(seed))
    training, validation = order[:-n_validation], order[-n_validation:]
    return (x[training], y[training]), (x[validation], y[validation]), images(train=False)
