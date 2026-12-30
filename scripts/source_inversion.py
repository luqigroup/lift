"""The posterior of a source inversion (Section 6.2, Figure 4, left, and Appendix C.4), with ``--phase`` one of
``train``, ``evaluation`` (samples of the model of the lift, for the images), and ``visualization``."""
from __future__ import annotations

import functools
import math
import os

import numpy as np
import torch
from matplotlib.colors import LogNorm, TwoSlopeNorm
from projorg import checkpointsdir, plotsdir, setup_environment
from torch import nn
from tqdm import tqdm

from lift import build_method, fully_connected
from lift.dataset.source_inversion import SENSORS, SourceInversion, observe, pressure_of, source_of
from lift.evaluation.experiment import IGNORED, SEQUENCES, load_records, train
from lift.evaluation.langevin import langevin
from lift.models.quadratic_icnn import QuadraticICNN, initialize_
from lift.models.stored import stored_values
from lift.objectives.gradient_matching import gradient_matching
from lift.utils.plotting import (COLUMN, STYLES, TEXT_WIDTH, apply_paper_style, draw_curves, frame, legend_of_methods,
                                 plt, save)

TARGET = "source_inversion"
STYLES.update(softplus_selected=STYLES["softplus"],
              lift_constant=dict(label="lift, constant summary", color="#ff7f0e", ls=(0, (3, 1.2, 1, 1.2)), lw=0.9),
              lift_other=dict(label="lift, another mini-batch", color="#ff7f0e", ls=(0, (1, 1.1)), lw=1.0))
MARKERS = {"softplus_selected": dict(marker="s", ms=2.8, mew=0),
           "lift_constant": dict(marker="^", ms=3.4, mfc="white"),
           "lift_other": dict(marker="o", ms=3, mfc="white")}
problem = functools.cache(SourceInversion)


class ConstantSummary(nn.Module):
    """The summary of ``reference`` at the start of the training, whatever the mini-batch."""

    def __init__(self, summary: nn.Module, reference: torch.Tensor) -> None:
        super().__init__()
        self.register_buffer("value", summary(reference).detach())

    def forward(self, batch: torch.Tensor) -> torch.Tensor:
        return self.value


def run(args, target: str, name: str, seed: int, device: torch.device) -> dict:
    dim = problem().dim
    held_out = problem().pairs(args.n_held_out, np.random.default_rng(32_000_002)).to(device)
    batches, other_batches = (problem().batches(args.batch_size, s) for s in (seed, seed + 500_000))
    reference = next(problem().batches(args.n_reference, seed)).to(device)
    network = QuadraticICNN(dim, args.hidden_size)
    torch.manual_seed(seed)
    initialize_(network)
    torch.manual_seed(10_000 + seed)
    method = build_method(name.split("_")[0], network, summary=fully_connected(2 * dim, args.summary_sizes),
                          size=args.summary_sizes[-1], offset=stored_values(network), only_weights=True,
                          divide=True).to(device)
    if name == "lift_constant":
        method.summary = ConstantSummary(method.summary, reference)
    step_size = args.selected_step_size if name == "softplus_selected" else args.step_size
    optimizer = torch.optim.Adam(method.parameters(), step_size)

    training, held_out_losses, selected, lowest = [], [], None, math.inf
    for step in tqdm(range(1, args.n_iterations + 1), desc=f"{name}, seed {seed}"):
        pairs = next(batches).to(device)
        read = next(other_batches).to(device) if name == "lift_other" else pairs
        loss = gradient_matching(functools.partial(method, batch=read), pairs)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        method.after_step()
        training.append(loss.item())
        if step % args.evaluate_every == 0:
            trained = method.trained_network(reference)
            held_out_losses.append(gradient_matching(trained, held_out).item())
            if step >= min(args.select_from, args.n_iterations) and held_out_losses[-1] < lowest:
                selected, lowest = trained, held_out_losses[-1]
    test = gradient_matching(selected, problem().test_pairs().to(device)).item()
    return dict(seed=seed, training_loss=np.array(training), held_out_loss=np.array(held_out_losses), test_loss=test,
                near_zero=method.near_zero(reference), network=selected.state_dict(),
                summary=f"test loss {test:.4f}")


def evaluate(args) -> None:
    """The posterior mean and standard deviation of the source under the lift, at the seed of median test loss."""
    runs = sorted(load_records(args, ("lift",))[TARGET]["lift"], key=lambda record: record["test_loss"])
    network = QuadraticICNN(problem().dim, args.hidden_size)
    network.load_state_dict(runs[(len(runs) - 1) // 2]["network"])
    generator = torch.Generator().manual_seed(11)
    samples = langevin(network, torch.randn(4096, problem().dim, generator=generator), generator)
    source = problem().source_at(samples.numpy())
    np.savez(posterior_path(args), mean=source.mean(0), deviation=source.std(0))


def posterior_path(args) -> str:
    return os.path.join(checkpointsdir(args.experiment), "posterior.npz")


def draw_training(ax, args, runs: list[dict], name: str, start: int = 100, **options) -> None:
    """The training loss as running means over 100 iterations."""
    means = [np.convolve(record["training_loss"], np.full(100, 0.01), "valid")[start - 100::10] for record in runs]
    draw_curves(ax, np.arange(start, args.n_iterations + 1, 10), means, name, **options)
    ax.set(yscale="log", xlabel="iteration", ylabel="training loss")


def draw_posterior(args) -> None:
    truth, signs, _ = observe()
    n = problem().n
    prior = np.sqrt(np.square(source_of(np.eye(n * n).reshape(-1, n, n))).sum(0))
    with np.load(posterior_path(args)) as f:
        mean, ratio = f["mean"], f["deviation"] / prior
    pressure, scale = pressure_of(truth), dict(cmap="RdBu_r", vmin=-np.abs(mean).max(), vmax=np.abs(mean).max())
    images = {"true source": (truth, scale), "posterior mean": (mean, scale),
              "data": (pressure, dict(cmap="PuOr", norm=TwoSlopeNorm(0.0, pressure.min(), pressure.max()))),
              "uncertainty": (ratio, dict(cmap="OrRd", norm=LogNorm(*np.percentile(ratio, (1, 99)))))}
    fig, axes = plt.subplots(1, 4, figsize=(TEXT_WIDTH, 1.5), layout="constrained")
    for ax, (title, (image, style)) in zip(axes, images.items()):
        shown = ax.imshow(image, origin="lower", extent=(0, 1, 0, 1), interpolation="bilinear", **style)
        ax.set_title(title)
        ax.set_axis_off()
        if title in ("posterior mean", "uncertainty"):
            fig.colorbar(shown, ax=ax, extend="both")
        if title == "data":
            ax.contour(pressure, [0.0], extent=(0, 1, 0, 1), colors="0.25", linewidths=0.5)
            for (y, x), sign in zip(SENSORS, signs):
                ax.plot(x, y, marker="$+$" if sign > 0 else "$-$", color="black", ms=5)
        elif title != "posterior mean":
            ax.plot(*SENSORS.T[::-1], "o", ms=1.5, mfc="white", mec="black", mew=0.3)
    save(fig, plotsdir(args.experiment), "posterior")


def draw_losses(args) -> None:
    runs = load_records(args, ("softplus", "pgd", "lift"))[TARGET]
    fig, (left, right) = plt.subplots(1, 2, figsize=(COLUMN, 1.4), layout="constrained")
    for name, group in runs.items():
        draw_training(left, args, group, name)
        steps = args.evaluate_every * np.arange(1, len(group[0]["held_out_loss"]) + 1)
        draw_curves(right, steps, [record["held_out_loss"] for record in group], name)
    frame(left, "test loss", {name: f"{np.median([record['test_loss'] for record in group]):.3f}"
                              for name, group in runs.items()})
    if "softplus" in runs:
        share = np.median([record["near_zero"] for record in runs["softplus"]])
        left.set_title(f"{share:.2f} near zero", color=STYLES["softplus"]["color"], fontsize=7)
    right.set(yscale="log", xlabel="iteration", ylabel="held-out loss")
    legend_of_methods(fig, runs)
    save(fig, plotsdir(args.experiment), "losses")


def draw_variants(args) -> None:
    """The second half of the training loss, and the test loss of each seed minus that of the lift."""
    runs = load_records(args, (*MARKERS, "lift"))[TARGET]
    if "lift" not in runs:
        return
    fig, (left, right) = plt.subplots(1, 2, figsize=(5.5, 1.7), layout="constrained")
    for name, group in runs.items():
        band = (0.1, 0.9) if name in ("softplus_selected", "lift") else (0.5, 0.5)
        draw_training(left, args, group, name, start=max(100, args.n_iterations // 2), quantiles=band)
    tests = {name: {record["seed"]: record["test_loss"] for record in group} for name, group in runs.items()}
    other, lift = tests.get("lift_other", tests["lift"]), tests.pop("lift")
    seeds = sorted(set(lift).intersection(*tests.values()), key=lambda seed: other[seed] - lift[seed])
    for name, test in tests.items():
        x = np.arange(1, len(seeds) + 1) + {"lift_constant": -0.28, "lift_other": 0.28}.get(name, 0.0)
        right.plot(x, [test[seed] - lift[seed] for seed in seeds], ls="none", color=STYLES[name]["color"],
                   **MARKERS[name])
    right.axhline(0.0, color=STYLES["lift"]["color"], lw=1.4)
    right.set(xlabel="seed, sorted", ylabel="test loss minus the lift's")
    handles = [plt.Line2D([], [], **STYLES[name], **MARKERS.get(name, {})) for name in runs]
    fig.legend(handles=handles, loc="outside upper center", ncols=len(handles))
    save(fig, plotsdir(args.experiment), "variants")


if __name__ == "__main__":
    torch.set_default_dtype(torch.float64)
    args = setup_environment("source_inversion.json", ignore_arg_list=IGNORED,
                             sequence_args_and_types=[*SEQUENCES, ("summary_sizes", int)])
    if args.phase == "train":
        train(args, run)
    elif args.phase == "evaluation":
        evaluate(args)
    elif args.phase == "visualization":
        apply_paper_style()
        draw_losses(args)
        draw_variants(args)
        if os.path.exists(posterior_path(args)):
            draw_posterior(args)
