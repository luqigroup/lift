"""The two-dimensional densities of Huang et al. (2021), after their code (https://github.com/CW-Huang/CP-Flow, MIT)."""
from __future__ import annotations

import math

import numpy as np
import torch


def eight_gaussians(n: int, rng: np.random.Generator) -> np.ndarray:
    s = 1 / math.sqrt(2)
    centers = np.array([(1, 0), (-1, 0), (0, 1), (0, -1), (s, s), (s, -s), (-s, s), (-s, -s)]) * 4 / 1.414
    return centers[rng.integers(8, size=n)] + 0.5 / 1.414 * rng.standard_normal((n, 2))


def two_spirals(n: int, rng: np.random.Generator) -> np.ndarray:
    angle = np.sqrt(rng.random((n // 2, 1))) * 3 * np.pi
    x = -np.cos(angle) * angle + 0.5 * rng.random((n // 2, 1))
    y = np.sin(angle) * angle + 0.5 * rng.random((n // 2, 1))
    return np.block([[x, y], [-x, -y]]) / 3 + 0.1 * rng.standard_normal((n, 2))


def moon(n: int, rng: np.random.Generator) -> np.ndarray:
    x, y = rng.standard_normal((n, 2)).T
    return np.stack([(x + y**2) / 2 - 2, y], 1)


TARGETS = {"eight_gaussians": eight_gaussians, "two_spirals": two_spirals, "moon": moon}


def samples(target: str, *sizes: int) -> list[torch.Tensor]:
    """Sets of samples of the given sizes, the same in every run and in single precision as in the code above."""
    rng = np.random.default_rng(0)
    return [torch.from_numpy(TARGETS[target](n, rng).astype(np.float32)).double() for n in sizes]
