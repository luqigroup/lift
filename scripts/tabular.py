"""Densities of tabular data (Section 6.1, Figure 2, Appendix C.2).

    python scripts/tabular.py --phase data             # downloads 3.5 GB
    python scripts/tabular.py --phase train
    python scripts/tabular.py --phase visualization
"""
from __future__ import annotations

import argparse

import numpy as np
import torch
from projorg import plotsdir, setup_environment

from lift import ICNN, build_method, fully_connected
from lift.dataset.tabular import load, prepare
from lift.evaluation.experiment import IGNORED, SEQUENCES, load_records, train
from lift.models.normalizing_flow import NormalizingFlow
from lift.objectives.density import energy, log_normalizer, train_density
from lift.utils.plotting import STYLES, TEXT_WIDTH, apply_paper_style, draw_curves, frame, legend_of_methods, plt, save

CONFIG_FILE = "tabular.json"
LARGE = dict(hidden_size=512, n_hidden=5, summary_sizes=(64, 64, 96), normalize="standardize", batch_size=256,
             n_samples=256)
SETTINGS = {
    "power": dict(hidden_size=256, n_hidden=3, summary_sizes=(96, 96, 128), normalize="none", batch_size=512,
                  n_samples=1024, flow_size=8),
    "hepmass": dict(LARGE, flow_size=36),
    "miniboone": dict(LARGE, flow_size=58),
}
#: the methods whose step size increases over the first iterations, selected by the held-out loss
WARM_UP = {"power": ("pgd",), "hepmass": ("lift",), "miniboone": ("pgd", "lift")}
#: the range of the linear part of a broken loss axis
BREAK = {"hepmass": (18, 60)}


def run(args, target: str, name: str, seed: int, device: torch.device) -> dict:
    args = argparse.Namespace(**vars(args), **SETTINGS[target])
    training, test = load(target, device)
    d = training.shape[1]
    torch.manual_seed(seed)
    method = build_method(name, ICNN(d, args.hidden_size, args.n_hidden), normalize=args.normalize, offset=args.offset,
                          summary=fully_connected(d, args.summary_sizes), size=args.summary_sizes[-1]).to(device)
    flow = NormalizingFlow(args.flow_size, args.flow_hidden_size).to(device)
    warm_up = name in WARM_UP[target]
    losses = train_density(method, flow, lambda n: training[torch.randint(len(training), (n,), device=device)], args,
                           args.step_size, args.warm_up * warm_up, warm_up and target == "miniboone")
    network = method.trained_network(training).requires_grad_(False)
    weights = dict(network.named_parameters())
    held_out = float(torch.cat([energy(network, weights, part) for part in test.split(8192)]).mean()
                     + log_normalizer(network, weights, flow, args.n_samples_held_out))
    return dict(training_loss=losses, held_out_loss=held_out, near_zero=method.near_zero(training[:args.batch_size]),
                network=network.state_dict(), flow=flow.state_dict(), summary=f"held-out loss {held_out:.3f}")


def draw(args) -> None:
    """The training loss, with a line for each seed, their median, and a triangle where a seed diverges."""
    apply_paper_style()
    records = load_records(args)
    fig = plt.figure(figsize=(TEXT_WIDTH, 2.0), layout="constrained")
    for column, (target, runs) in zip(fig.add_gridspec(1, len(records)), records.items()):
        heights = [2, 1] if target in BREAK else [1]
        parts = column.subgridspec(len(heights), 1, hspace=0.08, height_ratios=heights).subplots(sharex=True,
                                                                                                squeeze=False)[:, 0]
        low, high = np.inf, 0.0
        for name, found in runs.items():
            losses = np.array([record["training_loss"] for record in found])
            iterations = np.arange(1, losses.shape[1] + 1)
            shown = losses[:, len(iterations) // 40:]
            low, high = min(low, shown[shown > 0].min()), max(high, shown.max())
            for ax in parts:
                for loss in losses:
                    end = np.flatnonzero(loss > 0)[-1] + 1
                    draw_curves(ax, iterations[:end], loss[None, :end], name, smooth=41)
                    ax.lines[-1].set(lw=0.5, alpha=0.5)
                    if end < len(loss):
                        ax.plot(end, loss[end - 1], "v", ms=3.6, mfc="none", color=STYLES[name]["color"])
                draw_curves(ax, iterations, losses, name, quantiles=(0.5, 0.5), smooth=41)
        if target in BREAK:
            parts[1].set_ylim(*BREAK[target])
            low = BREAK[target][1]
            parts[0].spines["bottom"].set_visible(False)
            parts[0].tick_params(axis="x", bottom=False)
        parts[0].set_yscale("log")
        parts[0].set_ylim(low, high * (high / low) ** (0.5 * len(parts)))
        shares = [record["near_zero"] for record in runs.get("softplus", [])]
        title = {"miniboone": "MiniBooNE"}.get(target, target.upper())
        parts[0].set_title(title + (f", {np.median(shares):.2f} near zero" if shares else ""))
        parts[-1].set(xlabel="iteration", xlim=(0, len(iterations)))
        frame(parts[0], "held-out loss",
              {name: f"{np.median([r['held_out_loss'] for r in found]):.3g}" for name, found in runs.items()})
    fig.supylabel("training loss", fontsize=8)
    legend_of_methods(fig, args.methods)
    save(fig, plotsdir(args.experiment), "tabular")


if __name__ == "__main__":
    args = setup_environment(CONFIG_FILE, ignore_arg_list=IGNORED, sequence_args_and_types=SEQUENCES)
    if args.phase == "data":
        for target in args.targets:
            prepare(target)
    elif args.phase == "train":
        train(args, run)
    elif args.phase == "visualization":
        draw(args)
