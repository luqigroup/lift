"""One-dimensional densities (Section 6.1, Figures 2 and 3, Appendix C.1).

    python scripts/densities.py --phase train
    python scripts/densities.py --phase train --methods lift_exponential,exponential,square --seeds 1,2,3,4,5
    python scripts/densities.py --phase train --methods sivaprasad --seeds 0,1,2
    python scripts/densities.py --phase visualization
"""
from __future__ import annotations

import math

import numpy as np
import torch
from projorg import plotsdir, setup_environment

from lift import ICNN, build_method, fully_connected
from lift.dataset.logconcave import LogConcave
from lift.evaluation.density import integrate, near_zero, total_variation
from lift.evaluation.experiment import IGNORED, SEQUENCES, load_records, train
from lift.models.normalizing_flow import NormalizingFlow
from lift.objectives.density import energy, train_density
from lift.utils.plotting import (COLUMN, STYLES, TEXT_WIDTH, apply_paper_style, draw_curves, frame, legend_of_methods,
                                 plt, save)

CONFIG_FILE = "densities.json"
THRESHOLDS = (0.02, 0.05, 0.10)
#: the seeds of the further comparisons
COMPARED = dict.fromkeys(("lift", "lift_exponential", "exponential", "square"), range(1, 6))
COMPARED["sivaprasad"] = range(3)
#: the step sizes selected on one seed that differ from ``step_size``
STEP_SIZES = {("exponential", "gamma"): 2e-3, ("exponential", "beta"): 5e-4, ("square", "gumbel"): 2e-3,
              ("square", "laplace"): 2e-3, ("square", "gamma"): 2e-3, ("square", "beta"): 2.5e-4}


def run(args, target: str, name: str, seed: int, device: torch.device) -> dict:
    torch.manual_seed(seed)
    density = LogConcave(target, device)
    # the exponential starts from the weight at which softplus starts
    offset = math.log(math.log1p(math.exp(args.offset))) if name == "lift_exponential" else args.offset
    method = build_method(name, ICNN(1, args.hidden_size, args.n_hidden), offset=offset,
                          summary=fully_connected(1, args.summary_sizes), size=args.summary_sizes[-1]).to(device)
    flow = NormalizingFlow(args.flow_size, args.flow_hidden_size).to(device)
    held_out = density.sample(args.n_held_out)
    fixed_batch, reference = density.sample(args.batch_size), density.sample(args.n_reference)
    x, log_p = density.grid(args.n_grid)
    rows, stored = [], []

    @torch.no_grad()
    def evaluate(iteration: int) -> None:
        weights = method.weights(density.sample(args.batch_size))
        loss = energy(method.network, weights, held_out).mean() + integrate(method.network, weights, x)[1]
        log_q, _ = integrate(method.network, method.weights(reference), x)
        rows.append(dict(iteration=iteration, held_out_loss=float(loss), total_variation=total_variation(log_p, log_q),
                         log_density=log_q.cpu()))
        weights = method.weights(fixed_batch)
        stored.append(torch.cat([weights[n].flatten() for n in method.nonnegative]).cpu())

    step_size = STEP_SIZES.get((name, target), args.step_size) if args.selected_step_sizes else args.step_size
    losses = train_density(method, flow, density.sample, args, step_size, evaluate=evaluate)
    best = min(rows[1:], key=lambda row: row["held_out_loss"])
    curves = {key: [row[key] for row in rows] for key in ("held_out_loss", "total_variation")}
    return dict(best, seed=seed, training_loss=losses, iterations=[row["iteration"] for row in rows], curves=curves,
                near_zero={s: near_zero(torch.stack(stored), s) for s in THRESHOLDS},
                network=method.trained_network(reference).state_dict(),
                summary=f"total variation {best['total_variation']:.4f} at iteration {best['iteration']}")


def bars(ax, groups: dict, value) -> None:
    """The median of ``value(group, record)`` over the seeds, for each group and method, with a line over the range."""
    for i, (group, runs) in enumerate(groups.items()):
        for k, (name, found) in enumerate(runs.items()):
            values, at = [value(group, record) for record in found], i + (k - (len(runs) - 1) / 2) * 0.8 / len(runs)
            color = STYLES[name]["color"]
            ax.bar(at, np.median(values), 0.7 / len(runs), edgecolor=color, label=None if i else STYLES[name]["label"],
                   facecolor="white" if name in ("lift_exponential", "exponential", "square") else color,
                   hatch="//////" if name == "square" else None)
            ax.plot([at, at], [min(values), max(values)], color="black", lw=0.8)
    ax.set_xticks(range(len(groups)), [str(group).capitalize() for group in groups])


def draw_densities(args) -> None:
    """The density of the seed of median total variation, and the training loss."""
    records = load_records(args, ("pgd", "softplus", "lift"))
    fig, axes = plt.subplots(2, len(records), figsize=(TEXT_WIDTH, 2.6), squeeze=False, layout="constrained")
    for (top, bottom), (target, runs) in zip(axes.T, records.items()):
        x, log_p = LogConcave(target, torch.device("cpu")).grid(args.n_grid)
        x, p = x[:, 0], log_p.exp()
        top.fill_between(x, p, color="0.87", lw=0, label="target")
        medians, tail = {}, []
        for name, found in runs.items():
            found = sorted(found, key=lambda record: record["total_variation"])
            top.plot(x, found[(len(found) - 1) // 2]["log_density"].exp(), **STYLES[name])
            losses = np.array([record["training_loss"] for record in found])
            n = losses.shape[1]
            draw_curves(bottom, np.arange(1, n + 1), losses, name, smooth=n // 100 + 1)
            medians[name] = f"{np.median([record['total_variation'] for record in found]):.3f}"
            tail.append(losses[:, n // 10:].ravel())
        low, high = np.quantile(np.concatenate(tail), (0.01, 0.99))
        top.set(title=target.capitalize(), xlim=x[p > 0.005 * p.max()][[0, -1]], ylim=(0, None))
        bottom.set(xlabel="iteration", xlim=(0, n), ylim=(low, high + 0.6 * (high - low)))
        frame(bottom, "TV to target", medians)
    axes[0, 0].set_ylabel("density")
    axes[1, 0].set_ylabel("training loss")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", bbox_to_anchor=(0.5, 1.0), ncols=len(handles))
    save(fig, plotsdir(args.experiment), "densities")


def draw_weights(args) -> None:
    """The share of weights near zero and the change of such a weight, for one threshold and for the three."""
    runs = load_records(args, ("softplus", "lift"))
    first = next(iter(runs))
    for file, thresholds, width, ratio in (("weights", (0.05,), COLUMN, 1.8), ("near_zero", THRESHOLDS, 5.5, 1)):
        fig, axes = plt.subplots(1, len(thresholds) + 1, figsize=(width, 1.8), layout="constrained",
                                 width_ratios=[1] * len(thresholds) + [ratio])
        for ax, s in zip(axes, thresholds):
            for name, found in runs[first].items():
                shares = [100 * np.array(record["near_zero"][s]["share"]) for record in found]
                draw_curves(ax, found[0]["iterations"], shares, name, quantiles=(0, 1))
            ax.set(xlabel="iteration", ylim=(0, 102), title=f"threshold {s:.2f}" if len(thresholds) > 1 else None)
        if len(thresholds) > 1:
            bars(axes[-1], {s: runs[first] for s in thresholds}, lambda s, record: record["near_zero"][s]["change"])
            axes[-1].set_xlabel("threshold")
        else:
            bars(axes[-1], runs, lambda _, record: record["near_zero"][0.05]["change"])
        axes[0].set_ylabel("weights near zero (%)")
        axes[-1].set(ylabel="change of a weight near zero", yscale="log", ylim=(1e-5, None))
        legend_of_methods(fig, runs[first])
        save(fig, plotsdir(args.experiment), file)


def report_moves(args) -> None:
    """On how many seeds more weights move away from zero, and to zero, under the lift than under direct softplus."""
    for target, runs in load_records(args, ("softplus", "lift")).items():
        stored, lift = ({record["seed"]: record["near_zero"] for record in runs.get(name, [])}
                        for name in ("softplus", "lift"))
        seeds = stored.keys() & lift.keys()
        for s in THRESHOLDS:
            away, to = (sum(lift[k][s][key] > stored[k][s][key] for k in seeds) for key in ("away", "to"))
            print(f"{target}, threshold {s}: more weights move away from zero under the lift on {away} of "
                  f"{len(seeds)} seeds, and to zero on {to}")


def draw_comparisons(args) -> None:
    runs = {target: {name: [record for record in found if record["seed"] in COMPARED[name]]
                     for name, found in group.items()} for target, group in load_records(args, COMPARED).items()}
    runs = {target: {name: found for name, found in group.items() if found} for target, group in runs.items()}
    fig, ax = plt.subplots(figsize=(5.5, 1.5), layout="constrained")
    bars(ax, runs, lambda _, record: record["total_variation"])
    ax.set_ylabel("TV to target")
    fig.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), ncols=len(COMPARED))
    save(fig, plotsdir(args.experiment), "comparisons")


if __name__ == "__main__":
    args = setup_environment(CONFIG_FILE, ignore_arg_list=IGNORED,
                             sequence_args_and_types=SEQUENCES + [("summary_sizes", int)])
    if args.phase == "train":
        train(args, run)
    elif args.phase == "visualization":
        apply_paper_style()
        draw_densities(args)
        draw_weights(args)
        report_moves(args)
        draw_comparisons(args)
