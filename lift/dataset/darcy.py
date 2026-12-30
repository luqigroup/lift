"""The Darcy flow inverse problem of Beskos et al. (2017): a log-permeability given noisy values of the pressure."""
from __future__ import annotations

import h5py
import numpy as np
import torch
from projorg import datadir
from scipy import sparse
from scipy.sparse.linalg import spsolve

from lift.utils.download import fetch

COEFFICIENTS, SENSORS, GRID = 100, 33, 40


def load_darcy(device: torch.device) -> tuple[dict[str, tuple[torch.Tensor, torch.Tensor]], np.ndarray]:
    """The training and held-out pairs of coefficients and data, and the vertices ``(33, 2)`` of the sensors.

    The mean of each sensor over the training pairs is subtracted from the data, and one number scales all sensors.
    """
    with h5py.File(fetch("darcy_kl_50k.h5", datadir("darcy"))) as f:
        x, y, split = (torch.from_numpy(f[name][()]) for name in ("xi_true", "y_obs", "split"))
        sensors = np.stack([f["sensor_ix"][()], f["sensor_iy"][()]], 1)
    train = split == 0
    y = (y - y[train].mean(0)) / (y[train].std(0).mean() + 1e-5)
    pairs = {"train": train, "held_out": ~train}
    return {name: (x[rows].to(device), y[rows].to(device)) for name, rows in pairs.items()}, sensors


def log_permeability(coefficients: np.ndarray) -> np.ndarray:
    """The fields, on the vertices of a grid, of coefficients ``(..., 100)`` in the eigenfunctions of the prior."""
    frequency = np.arange(1, 11) + 0.5
    basis = np.sqrt(2) * np.cos(np.pi * np.outer(frequency, np.linspace(0, 1, GRID)))
    amplitude = (np.pi**2 * (frequency[:, None] ** 2 + frequency**2)) ** -0.55
    coefficients = amplitude * coefficients.reshape(*coefficients.shape[:-1], 10, 10)
    return np.einsum("...kl,ki,lj->...ij", coefficients, basis, basis)


def pressure(field: np.ndarray) -> np.ndarray:
    """The solution ``p`` of ``div(exp(field) grad p) = 0``, given on two sides and without flux on the others."""
    difference = sparse.diags([-1.0, 1.0], [0, 1], shape=(GRID - 1, GRID))
    differences = sparse.kron(difference, sparse.eye(GRID)), sparse.kron(sparse.eye(GRID), difference)
    k = np.exp(field)
    faces = (k[1:] + k[:-1]) / 2, (k[:, 1:] + k[:, :-1]) / 2
    system = sum(d.T @ sparse.diags(face.ravel()) @ d for d, face in zip(differences, faces)).tocsr()
    p, inside = np.zeros((GRID, GRID)), np.zeros((GRID, GRID), bool)
    p[:, 0], p[:, -1], inside[:, 1:-1] = np.linspace(0, 1, GRID), np.linspace(1, 0, GRID), True
    p[inside] = spsolve(system[inside.ravel()][:, inside.ravel()], -(system @ p.ravel())[inside.ravel()])
    return p
