"""The methods keep the network convex, the lift depends on the mini-batch only through its samples, and training runs."""
from __future__ import annotations

import importlib.util
import json
import pathlib
from argparse import Namespace

import pytest
import torch

from lift import ICNN, build_method, fully_connected

ROOT = pathlib.Path(__file__).parents[1]
METHODS = ("pgd", "softplus", "exponential", "square", "sivaprasad", "lift", "lift_exponential")


def make(name: str, **settings):
    torch.manual_seed(0)
    return build_method(name, ICNN(2, 16), summary=fully_connected(2, (8, 8)), size=8, **settings)


def script(name: str, **changes):
    """The module ``scripts/<name>.py`` and its settings, of which ``changes`` replaces some."""
    spec = importlib.util.spec_from_file_location(name, ROOT / f"scripts/{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module, Namespace(**(json.loads((ROOT / f"configs/{name}.json").read_text()) | changes))


@pytest.mark.parametrize("name", METHODS)
def test_the_trained_network_is_convex(name):
    method, x = make(name), torch.randn(64, 2)
    optimizer = torch.optim.Adam(method.parameters(), 0.1)
    for _ in range(20):
        optimizer.zero_grad()
        (method(x) - x.square().sum(1, keepdim=True)).square().mean().backward()
        optimizer.step()
        method.after_step()
    network = method.trained_network(x)
    assert all((network.get_parameter(n) >= 0).all() for n in network.nonnegative)
    a, b = torch.randn(2, 500, 2)
    assert (network((a + b) / 2) <= (network(a) + network(b)) / 2 + 1e-4).all()
    assert torch.allclose(network(x), method(x))


@pytest.mark.parametrize("name", ("softplus", "exponential", "square"))
def test_stored_weights_start_at_those_of_the_network(name):
    torch.manual_seed(0)
    network, x = ICNN(2, 16), torch.randn(9, 2)
    expected = network(x)
    assert torch.allclose(build_method(name, network)(x), expected, atol=1e-4)


@pytest.mark.parametrize("settings", (dict(normalize="none"), dict(normalize="norm"), dict(divide=True)))
def test_the_lift_reads_the_mini_batch_as_a_set(settings):
    method, batch = make("lift", **settings), torch.randn(32, 2)
    weights, same, other = (method.weights(b)["last.weight"] for b in (batch, batch.flip(0), torch.randn(32, 2)))
    assert torch.allclose(weights, same) and not torch.allclose(weights, other)


def test_with_a_last_layer_of_zero_the_lift_is_direct_softplus():
    method = make("lift", offset=-1.0)
    for layer in method.last:
        layer.weight.data.zero_()
    assert torch.allclose(method.weights(torch.randn(5, 2))["last.weight"], torch.tensor(-1.0).exp().log1p())


@pytest.mark.parametrize("name", ("pgd", "softplus", "lift"))
def test_the_experiments_that_need_no_download_run(name):
    device = torch.device("cpu")
    module, args = script("densities", hidden_size=16, summary_sizes=(8, 8), n_iterations=3, flow_steps_before=2,
                          max_flow_steps=2, evaluate_every=1, n_reference=64)
    assert 0 <= module.run(args, "gumbel", name, 0, device)["total_variation"] <= 1
    if name != "pgd":
        torch.set_default_dtype(torch.float64)
        module, args = script("flows", hidden_size=8, summary_sizes=(8, 8), epochs=1, n_train=256, n_test=64)
        assert module.run(args, "moon", name, 0, device)["summary"]
        torch.set_default_dtype(torch.float32)
