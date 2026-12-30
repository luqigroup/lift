"""Exact samples of a normal distribution restricted to positive coordinates, by exponential tilting (Botev, 2017)."""
from __future__ import annotations

import math

import numpy as np
from scipy import optimize
from scipy.special import log_ndtr, ndtri_exp


def hazard(t: np.ndarray) -> np.ndarray:
    """The derivative of the logarithm of the standard normal distribution function."""
    return np.exp(-0.5 * np.square(t) - 0.5 * math.log(2 * math.pi) - log_ndtr(t))


def ordered_cholesky(covariance: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """The Cholesky factor of ``covariance[order][:, order]``, the coordinates least likely to be positive first."""
    m = len(covariance)
    order, factor, mean = np.arange(m), np.zeros((m, m)), np.zeros(m)
    for j in range(m):
        spread = np.sqrt(np.diag(covariance)[order[j:]] - np.square(factor[j:, :j]).sum(1))
        k = j + np.argmin(factor[j:, :j] @ mean[:j] / spread)
        order[[j, k]], factor[[j, k]] = order[[k, j]], factor[[k, j]]
        factor[j, j] = math.sqrt(covariance[order[j], order[j]] - np.square(factor[j, :j]).sum())
        factor[j + 1:, j] = (covariance[order[j + 1:], order[j]] - factor[j + 1:, :j] @ factor[j, :j]) / factor[j, j]
        mean[j] = hazard(factor[j, :j] @ mean[:j] / factor[j, j])
    return factor, order


def positive_normal(covariance: np.ndarray, n: int, rng: np.random.Generator, batch: int = 2**16) -> np.ndarray:
    """``n`` samples of ``N(0, covariance)`` whose coordinates are all positive, by rejection."""
    factor, order = ordered_cholesky(covariance)
    m = len(order)
    lower = factor / np.diag(factor)[:, None] - np.eye(m)

    def stationarity(y: np.ndarray) -> np.ndarray:
        z, tilt = np.append(y[:m - 1], 0.0), np.append(y[m - 1:], 0.0)
        ratio = hazard(tilt + lower @ z)
        return np.concatenate([(ratio @ lower - tilt)[:-1], (ratio + tilt - z)[:-1]])

    def log_ratio(z: np.ndarray) -> np.ndarray:
        return (log_ndtr(tilt + z @ lower.T) + 0.5 * tilt**2 - z * tilt).sum(-1)

    solution = optimize.root(stationarity, np.zeros(2 * m - 2), options={"xtol": 1e-14}).x
    tilt = np.append(solution[m - 1:], 0.0)
    largest = log_ratio(np.append(solution[:m - 1], 0.0))
    kept = []
    while sum(map(len, kept)) < n:
        z = np.zeros((batch, m))
        for k in range(m):
            z[:, k] = tilt[k] - ndtri_exp(np.log(rng.uniform(size=batch)) + log_ndtr(tilt[k] + z @ lower[k]))
        kept.append(z[np.log(rng.uniform(size=batch)) <= log_ratio(z) - largest] @ factor.T)
    return np.concatenate(kept)[:n, np.argsort(order)]
