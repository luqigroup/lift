"""POWER, HEPMASS and MiniBooNE with the preprocessing of Papamakarios et al. (2017) (Appendix C.2)."""
from __future__ import annotations

import gzip
import io
import itertools
import os
import tarfile

import numpy as np
import torch
from projorg import datadir

from lift.utils.download import fetch


def published(name: str) -> np.ndarray:
    """The array of a data set in the files of Papamakarios et al. (2017)."""
    with tarfile.open(fetch("uci.tar.gz", datadir("tabular"))) as archive:
        return np.load(io.BytesIO(archive.extractfile(f"data/{name}/data.npy").read()))


def split(data: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """The last tenth is the test split, and the tenth before it, which only enters the scaling, is left out."""
    n_test = int(0.1 * len(data))
    n_validation = int(0.1 * (len(data) - n_test))
    rest, test = data[:-n_test], data[-n_test:]
    mean, deviation = rest.mean(0), rest.std(0)
    return (rest[:-n_validation] - mean) / deviation, (test - mean) / deviation


def power() -> tuple[np.ndarray, np.ndarray]:
    """Shuffled measurements without two of the columns, plus uniform noise of the size of their resolution."""
    # single precision as in the paper, which rounds the mean and the deviation of the voltage
    data, rng = published("power").astype("f4"), np.random.RandomState(42)
    rng.shuffle(data)
    n = len(data)
    voltage, active, meters = 0.01 * rng.rand(n, 1), 0.001 * rng.rand(n, 1), rng.rand(n, 3)
    noise = np.hstack((active, voltage, meters, np.zeros((n, 1))))
    return split(np.delete(data, [1, 3], axis=1) + noise.astype("f4"))


def miniboone() -> tuple[np.ndarray, np.ndarray]:
    return split(published("miniboone"))


def signal(path: str) -> np.ndarray:
    """The 28 features of the rows with label one, read in parts to save memory."""
    parts = []
    with gzip.open(path, "rt") as f:
        while lines := list(itertools.islice(f, 500_000)):
            rows = np.loadtxt(lines, delimiter=",", ndmin=2)
            parts.append(rows[rows[:, 0] == 1, 1:29])
    return np.concatenate(parts)


def hepmass() -> tuple[np.ndarray, np.ndarray]:
    """The signal samples of the complete files, without the seven features with the most repeated values."""
    train, test = (signal(fetch(name, datadir("tabular"))) for name in ("all_train.csv.gz", "all_test.csv.gz"))
    mean, deviation = train.mean(0), train.std(0)
    train, test = (train - mean) / deviation, (test - mean) / deviation
    repeats = [np.unique(column, return_counts=True)[1].max() for column in train.T]
    kept = np.sort(np.argsort(repeats)[:-7])
    return train[:-round(0.1 * len(train)), kept], test[:, kept]


def prepare(name: str) -> None:
    train, test = {"power": power, "hepmass": hepmass, "miniboone": miniboone}[name]()
    np.savez(os.path.join(datadir("tabular"), f"{name}.npz"), train=train.astype("f4"), test=test.astype("f4"))
    print(f"{name}: {len(train):,} training and {len(test):,} test samples of {train.shape[1]} dimensions")


def load(name: str, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
    """The training and the test split."""
    with np.load(os.path.join(datadir("tabular"), f"{name}.npz")) as f:
        return torch.from_numpy(f["train"]).to(device), torch.from_numpy(f["test"]).to(device)
