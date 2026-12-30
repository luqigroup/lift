"""The primal-dual reconstruction of masked, noisy images by Ehrhardt, Mukherjee and Wong (2026), rewritten from their
code (https://github.com/hsw43/icnn_primal_dual, commit bb0d0bd, MIT license) with its settings and stopping rule."""
from __future__ import annotations

from typing import Callable

import torch
import torch.nn.functional as F

from lift.models.regularizer import Regularizer


def cubic_root(a: float, b: float, c: torch.Tensor, d: torch.Tensor) -> torch.Tensor:
    """The real root of ``a x^3 + b x^2 + c x + d`` by Cardano's formula."""
    f = (3 * c / a - b**2 / a**2) / 3
    g = (2 * b**3 / a**3 - 9 * b * c / a**2 + 27 * d / a) / 27
    h = torch.sqrt(g**2 / 4 + f**3 / 27)
    u, v = -g / 2 + h, -g / 2 - h
    return u.sign() * u.abs() ** (1 / 3) + v.sign() * v.abs() ** (1 / 3) - b / (3 * a)


def project(x: torch.Tensor, y: torch.Tensor, network: Regularizer) -> tuple[torch.Tensor, torch.Tensor]:
    """The closest points to ``(x, y)`` that are not below the graph of the leaky activation."""
    a, s = network.slope, network.smoothing
    line = (x + a * y) / (1 + a**2)
    curve = cubic_root((1 - a) ** 2 / (2 * s**2), 3 * a * (1 - a) / (2 * s), 1 + a**2 - (1 - a) * y / s, -(x + a * y))
    shift = (1 - a) * s / 4
    below, left, middle = network.leaky_relu(x) > y, y <= -x / a, y < -x + s * (3 + a) / 2
    u = torch.where(left, line, torch.where(middle, curve, (x + y) / 2 + shift))
    v = torch.where(left, a * line, torch.where(middle, network.leaky_relu(curve), (x + y) / 2 - shift))
    return torch.where(below, u, x), torch.where(below, v, y)


def operator_norm(operator: Callable, adjoint: Callable, x: torch.Tensor) -> float:
    """The norm of a linear operator by the power method, started at ``x``."""
    norms = []
    for _ in range(100):
        x = adjoint(operator(x))
        x = x / x.norm()
        norms.append(operator(x).norm().item())
        if len(norms) > 1 and ((norms[-1] - norms[-2]) / norms[-2]) ** 2 < 1e-6:
            break
    return norms[-1]


@torch.no_grad()
def reconstruct(network: Regularizer, measured: torch.Tensor, mask: torch.Tensor, max_iterations: int,
                weight: float = 0.1, dual_steps: tuple[float, float] = (0.01, 0.001),
                tolerance: float = 0.1) -> torch.Tensor:
    """The minimizers of ``|mask * x - measured|^2 / 2 + weight * network(x)``, started at the measurements."""
    first, hidden = network.convolution, network.hidden
    bias, largest = first.bias.view(1, -1, 1, 1), weight * network.last.weight
    n_filters, side = len(first.bias), measured.shape[-1]

    def convolve(x):
        return F.conv2d(x, first.weight, padding=2)

    def convolve_adjoint(x):
        return F.conv_transpose2d(x, first.weight, padding=2)

    def connect(z):
        return F.linear(F.avg_pool2d(z, 16).flatten(1), hidden.weight)

    def connect_adjoint(z):
        return F.interpolate(F.linear(z, hidden.weight.T).view(1, n_filters, side // 16, -1), scale_factor=16) / 256

    generator = torch.Generator().manual_seed(0)
    starts = [torch.randn(1, n, side, side, generator=generator).to(measured.device) for n in (1, n_filters)]
    norm_1 = operator_norm(convolve, convolve_adjoint, starts[0])
    norm_2 = operator_norm(connect, connect_adjoint, starts[1])
    sigma_1, sigma_2 = dual_steps[0] / norm_1**2, dual_steps[1] / norm_2**2
    tau_x, tau_z = 1 / (sigma_1 * norm_1**2), 1 / (sigma_1 + sigma_2 * norm_2**2)

    def solve(y):
        x = mask * y
        z = network.leaky_relu(first(x))
        p, q = torch.zeros_like(z), torch.zeros_like(z)
        r = torch.where(connect(z) + hidden.bias > 0, largest, 0.0)
        for iteration in range(max_iterations):
            p, q = p + sigma_1 * convolve(x), q + sigma_1 * z
            u, v = project(p / sigma_1 + bias, q / sigma_1, network)
            p, q = p - sigma_1 * (u - bias), q - sigma_1 * v
            r = largest * (r + sigma_2 * (connect(z) + hidden.bias)) / (sigma_2 * network.smoothing + largest)
            r = torch.minimum(r.clamp(min=0), largest)
            x = (x - tau_x * convolve_adjoint(p) + tau_x * mask * y) / (1 + tau_x * mask)
            z = z - tau_z * (q + connect_adjoint(r))
            with torch.enable_grad():
                at = x.clone().requires_grad_()
                slope, = torch.autograd.grad(network(at).sum(), at)
            if iteration > 0 and (mask * (mask * x - y) + weight * slope).norm() < tolerance:
                break
        return x

    return torch.cat([solve(y[None]) for y in measured])


def psnr(images: torch.Tensor, reconstructions: torch.Tensor) -> torch.Tensor:
    """The peak signal-to-noise ratio of each image, in decibels, for images in [0, 1]."""
    return -10 * (images.double() - reconstructions.double()).square().mean((1, 2, 3)).log10()
