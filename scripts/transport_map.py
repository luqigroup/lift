"""The transport map on the Darcy flow (Section 6.2, Appendix C.5, Figures 4 and 11), from the initialization of the
figures (``shared``) and from the two others of Appendix C.5 (``wang`` and ``pytorch``).

    python scripts/transport_map.py --phase train
    python scripts/transport_map.py --phase train --targets wang,pytorch --seeds 0,1,2,3,4
    python scripts/transport_map.py --phase visualization
    python scripts/transport_map.py --phase visualization --targets wang,pytorch --seeds 0,1,2,3,4
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F
from matplotlib.colors import LogNorm
from matplotlib.ticker import MaxNLocator
from projorg import plotsdir, setup_environment
from tqdm import trange

from lift import build_method
from lift.dataset.darcy import COEFFICIENTS, GRID, SENSORS, load_darcy, log_permeability, pressure
from lift.evaluation.experiment import IGNORED, SEQUENCES, load_records, train
from lift.evaluation.transport_map import sample_posterior
from lift.models.method import Method
from lift.models.partially_convex import PartiallyConvex, SummaryOfPairs
from lift.objectives.transport_map import negative_log_likelihood
from lift.utils.plotting import (STYLES, TEXT_WIDTH, apply_paper_style, draw_curves, frame, legend_of_methods, plt,
                                 save)

CONFIG_FILE = "transport_map.json"


def build(args, start: str, name: str, seed: int) -> Method:
    """The method at its initialization ``start``.

    Direct softplus stores the default weights of PyTorch in ``pytorch``, and otherwise the weights of the code of
    Wang et al. (2024), which sets the negative ones to zero. PGD starts from the same values, and in ``shared`` from
    softplus of them.
    """
    torch.manual_seed(seed)
    network = PartiallyConvex(COEFFICIENTS, SENSORS, args.hidden_size, args.hidden_data_size, args.n_hidden)
    generator, stored = torch.Generator().manual_seed(seed), []
    for weight in map(network.get_parameter, network.nonnegative):
        bound = weight.shape[1] ** -0.5
        values = torch.empty(weight.shape).uniform_(-bound, bound, generator=generator)
        stored.append(values if start == "pytorch" else values.relu())
        weight.data = stored[-1] if name == "pgd" and start != "shared" else F.softplus(stored[-1])
    offset = float(torch.cat([values.flatten() for values in stored]).mean()) if start == "shared" else -2.0
    method = build_method(name, network, summary=SummaryOfPairs(COEFFICIENTS, SENSORS, args.summary_size),
                          size=args.summary_size, divide=True, only_weights=True, offset=offset)
    for layer in method.last if name == "lift" else []:
        if start == "shared":
            layer.weight.data *= 0.1
        elif start == "pytorch":
            layer.reset_parameters()
    return method


@torch.no_grad()
def held_out_loss(network: PartiallyConvex, x: torch.Tensor, y: torch.Tensor) -> float:
    params = dict(network.named_parameters())
    return float(torch.cat([negative_log_likelihood(network, params, *pairs)
                            for pairs in zip(x.split(250), y.split(250))]).mean())


def run(args, start: str, name: str, seed: int, device: torch.device) -> dict:
    data, sensors = load_darcy(device)
    x, y = data["train"]
    method = build(args, start, name, seed).to(device)
    optimizer = torch.optim.Adam(method.parameters(), args.step_size, eps=args.eps)
    generator = torch.Generator(device).manual_seed(seed)

    curves = {"iteration": [], "training_loss": [], "held_out_loss": []}
    for iteration in trange(1, args.n_iterations + 1, desc=f"{start}, {name}, seed {seed}"):
        rows = torch.randint(len(x), (args.batch_size,), generator=generator, device=device)
        batch = x[rows], y[rows]
        loss = negative_log_likelihood(method.network, method.weights(batch), *batch).mean()
        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(method.parameters(), args.max_norm)
        optimizer.step()
        method.after_step()
        if iteration == 1 or iteration % args.evaluate_every == 0:
            network = method.trained_network((x, y))
            curves["iteration"].append(iteration)
            curves["training_loss"].append(loss.item())
            curves["held_out_loss"].append(held_out_loss(network, *data["held_out"]))

    truth, observed = (part[0] for part in data["held_out"])
    z = torch.randn(args.n_samples, len(truth), generator=torch.Generator(device).manual_seed(0), device=device)
    fields = log_permeability(sample_posterior(network, observed, z).double().cpu().numpy())
    return dict(curves, near_zero=method.near_zero((x, y)), sensors=sensors,
                truth=log_permeability(truth.double().cpu().numpy()), mean=fields.mean(0), deviation=fields.std(0),
                network=network.state_dict(),
                summary=f"lowest held-out loss {min(curves['held_out_loss']):.3f}")


def draw_field(ax, field: np.ndarray, title: str, sensors: np.ndarray | None = None, bar: bool = False, **settings):
    """A field on the unit square, with the sensors as dots."""
    half = 0.5 / (GRID - 1)
    image = ax.imshow(field, origin="lower", extent=(-half, 1 + half) * 2, interpolation="bilinear", **settings)
    if sensors is not None:
        ax.plot(sensors[:, 1] / (GRID - 1), sensors[:, 0] / (GRID - 1), "o", ms=1.5, mfc="white", mec="black", mew=0.3)
    ax.set(xlim=(0, 1), ylim=(0, 1), xticks=[], yticks=[])
    ax.set_title(title, fontsize=7, pad=2)
    ax.spines[:].set_visible(True)
    if bar:
        plt.colorbar(image, ax=ax, fraction=0.05, pad=0.03, format="%g", ticks=MaxNLocator(3)).minorticks_off()


def draw_loss(ax, runs: dict[str, list[dict]], curve: str) -> None:
    """The median over the seeds and a band, at the range that they have after a quarter of the training."""
    iterations = np.array(next(iter(runs.values()))[0]["iteration"])
    late = []
    for name, found in runs.items():
        rows = np.array([record[curve] for record in found])
        draw_curves(ax, iterations, rows, name)
        late.append(np.quantile(rows[:, iterations >= iterations[-1] / 4], (0.1, 0.9), axis=0))
    ax.set(xlabel="iteration", ylabel={"training_loss": "training loss", "held_out_loss": "held-out loss"}[curve],
           xlim=(0, iterations[-1]), ylim=(np.min(late) - 0.05, np.max(late) + 0.05))


def draw(args, start: str, runs: dict[str, list[dict]]) -> None:
    """The panels of Figure 4 with the posterior of the last method, and Figure 11, both at the first seed."""
    apply_paper_style()
    accuracy = {}
    for name, found in runs.items():
        lowest = [min(record["held_out_loss"]) for record in found]
        accuracy[name] = f"{np.median(lowest):.2f}"
        print(f"{start}, {name}, {len(found)} seeds: held-out loss {np.median(lowest):.3f} at the median, "
              f"{min(lowest):.3f} to {max(lowest):.3f}, share of the weights near zero at most "
              f"{max(record['near_zero'] for record in found):.4f}")
    prior = np.sqrt((log_permeability(np.eye(COEFFICIENTS)) ** 2).sum(0))
    prior[prior < 1e-12] = np.nan
    first = {name: found[0] for name, found in runs.items()}
    record = first[list(first)[-1]]
    sensors, ratio = record["sensors"], record["deviation"] / prior
    top = np.abs(record["mean"]).max()
    centered = dict(cmap="BrBG", vmin=-top, vmax=top)

    fig, axes = plt.subplots(1, 6, figsize=(TEXT_WIDTH, 1.2), width_ratios=[2, 2, 2, 2, 3, 3], layout="constrained")
    draw_field(axes[0], record["truth"], "true field", sensors, **centered)
    draw_field(axes[1], record["mean"], "posterior mean", bar=True, **centered)
    draw_field(axes[2], pressure(record["truth"]), "data", sensors, cmap="PuOr", vmin=0, vmax=1)
    draw_field(axes[3], ratio, "uncertainty", sensors, bar=True, cmap="OrRd",
               norm=LogNorm(*np.nanpercentile(ratio, (1, 99))))
    draw_loss(axes[4], runs, "training_loss")
    draw_loss(axes[5], runs, "held_out_loss")
    frame(axes[4], "held-out loss", accuracy)
    legend_of_methods(fig, runs)
    save(fig, plotsdir(args.experiment), f"darcy_{start}")

    fig, axes = plt.subplots(1, 2 * len(first) + 1, figsize=(TEXT_WIDTH, 1.0), layout="constrained")
    for i, (name, record) in enumerate(first.items()):
        last = i == len(first) - 1
        draw_field(axes[i], record["mean"], STYLES[name]["label"], bar=last, **centered)
        draw_field(axes[len(first) + i], record["deviation"] / prior, STYLES[name]["label"], sensors, bar=last,
                   cmap="OrRd", vmin=0.4, vmax=1)
    axes[0].set_ylabel("posterior mean")
    axes[len(first)].set_ylabel("uncertainty")
    draw_loss(axes[-1], {name: [record] for name, record in first.items()}, "training_loss")
    save(fig, plotsdir(args.experiment), f"posterior_{start}")


if __name__ == "__main__":
    args = setup_environment(CONFIG_FILE, ignore_arg_list=IGNORED, sequence_args_and_types=SEQUENCES)
    if args.phase == "train":
        train(args, run)
    elif args.phase == "visualization":
        for start, runs in load_records(args).items():
            draw(args, start, runs)
