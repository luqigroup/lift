"""The methods by their names in the configs."""
from __future__ import annotations

from torch import nn

from lift.models.lift import Lift
from lift.models.method import Method
from lift.models.stored import Stored


def build_method(name: str, network: nn.Module, **lift_settings) -> Method:
    """``lift``, ``lift_exponential``, or a rule of ``Stored``; only the lift reads ``lift_settings``."""
    if name == "lift":
        return Lift(network, **lift_settings)
    if name == "lift_exponential":
        return Lift(network, positive="exponential", **lift_settings)
    return Stored(network, name)
