"""Maximum likelihood for ``p(x) = exp(-E(x)) / Z``, with ``Z`` from samples of a normalizing flow (Appendix C.1)."""
from __future__ import annotations

import math
from typing import Callable

import torch
from torch import nn
from torch.func import functional_call
from tqdm import trange

from lift.models.method import Method
from lift.models.normalizing_flow import NormalizingFlow

Weights = dict[str, torch.Tensor]


def energy(network: nn.Module, weights: Weights, y: torch.Tensor) -> torch.Tensor:
    """``E`` at the first coordinates of ``y``, minus the standard normal log-density of the additional ones.

    The flow has more coordinates than the data, and this extension of the model to them has the same ``Z``.
    """
    d = network.first.in_features
    additional = y[:, d:]
    return (functional_call(network, weights, (y[:, :d],))[:, 0] + 0.5 * additional.square().sum(1)
            + 0.5 * additional.shape[1] * math.log(2 * math.pi))


def log_normalizer(network: nn.Module, weights: Weights, flow: NormalizingFlow, n: int) -> torch.Tensor:
    """The estimate of ``log Z`` by importance sampling with ``n`` samples of the flow."""
    with torch.no_grad():
        y, log_q = flow.sample(n)
    return torch.logsumexp(-energy(network, weights, y) - log_q, 0) - math.log(n)


def divergence(network: nn.Module, weights: Weights, flow: NormalizingFlow, n: int) -> torch.Tensor:
    """The Kullback-Leibler divergence of the flow to the model, up to ``log Z``."""
    y, log_q = flow.sample(n)
    return (log_q + energy(network, weights, y)).mean()


def fixed(weights: Weights) -> Weights:
    return {name: value.detach() for name, value in weights.items()}


def step(optimizer: torch.optim.Optimizer, loss: torch.Tensor, step_size: float) -> None:
    """One step, with the norm of the gradient clipped at one."""
    group, = optimizer.param_groups
    group["lr"] = step_size
    optimizer.zero_grad()
    loss.backward()
    nn.utils.clip_grad_norm_(group["params"], 1.0)
    optimizer.step()


def fit_flow(method: Method, flow: NormalizingFlow, optimizer: torch.optim.Optimizer, sample: Callable, args,
             n_steps: int, warm_up: bool = False) -> None:
    """``n_steps`` steps of the flow for the current density model, with an increasing step size if asked."""
    for k in range(n_steps):
        weights = fixed(method.weights(sample(args.batch_size)))
        step(optimizer, divergence(method.network, weights, flow, args.n_samples),
             args.flow_step_size * ((k + 1) / n_steps if warm_up else 1))


def train_density(method: Method, flow: NormalizingFlow, sample: Callable, args, step_size: float, warm_up: int = 0,
                  warm_up_flow: bool = False, evaluate: Callable | None = None) -> list[float]:
    """Trains ``method`` and ``flow`` on mini-batches ``sample(n)`` and returns the loss of each iteration.

    Args:
        warm_up: iterations over which the step size of ``method`` increases from zero to ``step_size``.
        warm_up_flow: whether the step size of the flow increases as well.
        evaluate: called with the iteration every ``args.evaluate_every`` iterations and at the last one.
    """
    network, n = method.network, args.n_samples
    optimizer, flow_optimizer = torch.optim.Adam(method.parameters()), torch.optim.Adam(flow.parameters())
    fit_flow(method, flow, flow_optimizer, sample, args, args.flow_steps_before, warm_up_flow)
    losses = []
    for k in trange(args.n_iterations):
        scale = min(1.0, (k + 1) / warm_up) if warm_up else 1.0
        batch = sample(args.batch_size)
        weights = method.weights(batch)
        log_z = log_normalizer(network, fixed(weights), flow, n)
        loss = (energy(network, weights, batch) + log_normalizer(network, weights, flow, n)).mean()
        step(optimizer, loss, scale * step_size)
        method.after_step()
        losses.append(loss.item())

        weights = fixed(weights)
        for _ in range(args.max_flow_steps):
            step(flow_optimizer, divergence(network, weights, flow, n),
                 args.flow_step_size * (scale if warm_up_flow else 1))
            with torch.no_grad():
                if divergence(network, weights, flow, args.n_check) + log_z < args.max_divergence:
                    break
        if evaluate and (k % args.evaluate_every == 0 or k == args.n_iterations - 1):
            evaluate(k)
    fit_flow(method, flow, flow_optimizer, sample, args, args.flow_steps_after)
    return losses
