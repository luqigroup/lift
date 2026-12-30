"""The posterior of the source of a screened Poisson equation given the signs of its pressure at 16 sensors
(Appendix C.4)."""
from __future__ import annotations

import functools
from typing import Iterator

import numpy as np
import torch
from scipy import fft
from scipy.linalg import solve_triangular

from lift.dataset.truncated_normal import hazard, positive_normal

SCREENING, LENGTH, NOISE = 16.0, 0.15, 0.125
SENSORS = np.stack(np.meshgrid(*2 * [(np.arange(4) + 0.5) / 4], indexing="ij"), -1).reshape(-1, 2)


def apply(function, fields: np.ndarray) -> np.ndarray:
    """A function of the negative Laplacian with zero normal derivative, applied to fields on ``n x n`` cells."""
    n = fields.shape[-1]
    one = 4.0 * n * n * np.sin(np.pi * np.arange(n) / (2.0 * n)) ** 2
    spectrum = fft.dctn(fields, norm="ortho", axes=(-2, -1)) * function(one[:, None] + one)
    return fft.idctn(spectrum, norm="ortho", axes=(-2, -1))


def source_of(x: np.ndarray) -> np.ndarray:
    """The source ``h`` for ``x``, whose prior is standard normal."""
    def root(eigenvalues: np.ndarray) -> np.ndarray:
        values = 1.0 / (eigenvalues + LENGTH**-2)
        return values / np.sqrt(np.mean(values**2))
    return apply(root, x)


def pressure_of(source: np.ndarray) -> np.ndarray:
    return apply(lambda eigenvalues: 1.0 / (eigenvalues + SCREENING), source)


def sensor_rows(n: int) -> np.ndarray:
    """The pressure at each sensor, which lies between four cells, as a linear function of ``x``."""
    at_sensors = np.zeros((len(SENSORS), n, n))
    for weights, (i, j) in zip(at_sensors, (n * SENSORS).astype(int)):
        weights[i - 1:i + 1, j - 1:j + 1] = 0.25
    return source_of(pressure_of(at_sensors))


@functools.cache
def observe(n: int = 512) -> tuple[np.ndarray, np.ndarray, float]:
    """The true source, the signs at the sensors, and the standard deviation of the noise."""
    rng, rows = np.random.default_rng(20261130), sensor_rows(n)
    noise = NOISE * np.sqrt(np.square(rows).sum((1, 2))).mean()
    x = rng.standard_normal((n, n))
    signs = np.sign(np.tensordot(rows, x) + noise * rng.standard_normal(len(rows)))
    return source_of(x), signs, noise


class SourceInversion:
    """Exact samples of the posterior, as pairs of ``u = L^{-1} (x - m)`` and the gradient of ``V`` in ``u``."""

    def __init__(self, n: int = 16) -> None:
        self.n, self.dim = n, n * n
        _, signs, noise = observe()
        q, r = np.linalg.qr((signs[:, None] * sensor_rows(n).reshape(-1, self.dim) / noise).T)
        self.basis, self.design = q * np.sign(np.diag(r)), r.T * np.sign(np.diag(r))
        self.complement = np.eye(self.dim) - self.basis @ self.basis.T
        self.informed = self.sample_informed(64_000, np.random.default_rng(20261201))
        self.mean = self.basis @ self.informed.mean(0)
        self.factor = np.linalg.cholesky(self.basis @ np.cov(self.informed.T) @ self.basis.T + self.complement)

    def sample_informed(self, n: int, rng: np.random.Generator) -> np.ndarray:
        """The coordinates of ``x`` in the span of the sensors, outside of which the posterior is the prior."""
        covariance = self.design @ self.design.T + np.eye(len(self.design))
        t = positive_normal(covariance, n, rng)
        w, e = rng.standard_normal((n, len(self.design))), rng.standard_normal((n, len(self.design)))
        return w + np.linalg.solve(covariance, (t - w @ self.design.T - e).T).T @ self.design

    def pairs_at(self, informed: np.ndarray, noise: np.ndarray) -> torch.Tensor:
        x = informed @ self.basis.T + noise @ self.complement
        gradient = x - hazard(informed @ self.design.T) @ self.design @ self.basis.T
        u = solve_triangular(self.factor, (x - self.mean).T, lower=True).T
        return torch.from_numpy(np.hstack([u, gradient @ self.factor]))

    def pairs(self, n: int, rng: np.random.Generator) -> torch.Tensor:
        return self.pairs_at(self.sample_informed(n, rng), rng.standard_normal((n, self.dim)))

    def batches(self, size: int, seed: int) -> Iterator[torch.Tensor]:
        rng = np.random.default_rng(seed)
        while True:
            yield from self.pairs(20_000, rng).split(size)

    def test_pairs(self, n: int = 4096) -> torch.Tensor:
        order = torch.randperm(len(self.informed), generator=torch.Generator().manual_seed(20261218))[:n]
        noise = torch.randn(n, self.dim, generator=torch.Generator().manual_seed(20261219), dtype=torch.float64)
        return self.pairs_at(self.informed[order.numpy()], noise.numpy())

    def source_at(self, u: np.ndarray) -> np.ndarray:
        return source_of((self.mean + u @ self.factor.T).reshape(-1, self.n, self.n))
