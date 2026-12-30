"""The time of an iteration and the peak memory of the three methods on one GPU (Appendix D, Table 1).

    python scripts/cost.py --phase train
    python scripts/cost.py --phase train --targets regularizer --methods lift --summary_size 16     # or 128
    python scripts/cost.py --phase visualization
"""
from __future__ import annotations

import time
from typing import Callable

import numpy as np
import torch
from projorg import setup_environment
from torch.func import functional_call

from lift import ICNN, build_method, fully_connected
from lift.evaluation.experiment import IGNORED, SEQUENCES, load_records, train
from lift.models.method import Method
from lift.models.regularizer import Regularizer, convolutional
from lift.objectives.adversarial_regularizer import adversarial_loss

CONFIG_FILE = "cost.json"


def density_model(d: int, hidden_size: int, n_hidden: int) -> Callable:
    """The part of an iteration of a density model that involves the ICNN, without the normalizing flow."""

    def task(name: str, device: torch.device, args) -> tuple[Method, torch.optim.Optimizer, Callable]:
        method = build_method(name, ICNN(d, hidden_size, n_hidden), summary=fully_connected(d, (64, 64, 96)),
                              size=96).to(device)
        batch, samples = torch.randn(2, args.batch_size, d, device=device)

        def loss() -> torch.Tensor:
            weights = method.weights(batch)
            return (functional_call(method.network, weights, (batch,)).mean()
                    - functional_call(method.network, weights, (samples,)).mean())

        return method, torch.optim.Adam(method.parameters(), 1e-3), loss

    return task


def regularizer(name: str, device: torch.device, args) -> tuple[Method, torch.optim.Optimizer, Callable]:
    """An iteration of the training of the image regularizer, on mini-batches of eight images."""
    network = Regularizer()
    if name != "lift":
        network.start_near_zero()
    method = build_method(name, network, summary=convolutional((32, 64, 128), args.summary_size),
                          size=args.summary_size, normalize="norm").to(device)
    clean, masked = torch.rand(2, 8, 1, 256, 256, device=device)

    def loss() -> torch.Tensor:
        weights = method.weights(clean)
        return adversarial_loss(lambda x: functional_call(method.network, weights, (x,)), clean, masked, 5.0)

    return method, torch.optim.Adam(method.parameters(), 5e-4, (0.5, 0.99)), loss


#: each task returns, for a method, the method, its optimizer, and a function that computes the loss of an iteration
TASKS = {
    "density": density_model(1, 128, 3),
    "hepmass": density_model(21, 512, 5),
    "regularizer": regularizer,
}


def run(args, target: str, name: str, seed: int, device: torch.device) -> dict:
    torch.manual_seed(seed)
    torch.cuda.empty_cache()
    method, optimizer, loss = TASKS[target](name, device, args)

    def iterate(n: int) -> None:
        for _ in range(n):
            optimizer.zero_grad()
            loss().backward()
            optimizer.step()
            method.after_step()
        torch.cuda.synchronize(device)

    iterate(args.first_iterations)
    torch.cuda.reset_peak_memory_stats(device)
    times = []
    for _ in range(args.n_measurements):
        start = time.perf_counter()
        iterate(args.n_iterations)
        times.append(1000 * (time.perf_counter() - start) / args.n_iterations)
    milliseconds, mebibytes = float(np.median(times)), torch.cuda.max_memory_allocated(device) / 2**20
    return dict(milliseconds=milliseconds, mebibytes=mebibytes, summary=f"{milliseconds:.2f} ms, {mebibytes:.1f} MiB")


if __name__ == "__main__":
    args = setup_environment(CONFIG_FILE, ignore_arg_list=IGNORED, sequence_args_and_types=SEQUENCES)
    if args.phase == "train":
        train(args, run)
    elif args.phase == "visualization":
        for target, runs in load_records(args).items():
            for name, (record, *_) in runs.items():
                print(f"{target:12s}{name:10s}{record['summary']}")
