"""One-dimensional log-concave densities (Appendix C.1)."""
from __future__ import annotations

import math

import torch
from torch.distributions import Beta, Gamma, Gumbel, Laplace

#: the family, its two parameters, and the interval of the numerical integration
DENSITIES = {
    "gumbel": (Gumbel, (0.0, 1.0), (-5.0, 12.0)),
    "laplace": (Laplace, (0.0, 1.0), (-8.0, 8.0)),
    "gamma": (Gamma, (2.0, 1.0), (0.0, 2 + 8 * math.sqrt(2))),
    "beta": (Beta, (2.0, 5.0), (0.0, 1.0)),
}


class LogConcave:
    def __init__(self, name: str, device: torch.device) -> None:
        family, parameters, self.limits = DENSITIES[name]
        self.density = family(*(torch.tensor(p, device=device) for p in parameters))

    def sample(self, n: int) -> torch.Tensor:
        return self.density.sample((n, 1)).clamp(-30, 30)  # in single precision, a Laplace sample can be infinite

    def grid(self, n: int) -> tuple[torch.Tensor, torch.Tensor]:
        """``n`` equally spaced points of the interval and the log-density there."""
        x = torch.linspace(*self.limits, n, device=self.density.mean.device)[:, None]
        return x, self.density.log_prob(x)[:, 0]
