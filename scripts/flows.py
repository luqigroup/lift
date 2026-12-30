"""Convex potential flows (Section 6.1, the bottom right of Figure 2, Appendix C.3, and Figure 9).

    python scripts/flows.py --phase train
    python scripts/flows.py --phase visualization
"""
from __future__ import annotations

import numpy as np
import torch
from projorg import plotsdir, setup_environment
from torch.utils.data import DataLoader
from tqdm import trange

from lift.dataset.planar import samples
from lift.evaluation.experiment import IGNORED, SEQUENCES, load_records, train
from lift.models.lift import fully_connected
from lift.models.potential_flow import Potential, PotentialFlow
from lift.objectives.builders import build_method
from lift.utils.plotting import COLUMN, STYLES, TEXT_WIDTH, apply_paper_style, frame, legend_of_methods, plt, save

CONFIG_FILE = "flows.json"


def build_flow(args, method: str) -> PotentialFlow:
    settings = dict(size=args.summary_sizes[-1], offset=0.0, only_weights=True, divide=True)
    return PotentialFlow([build_method(method, Potential(args.hidden_size, args.n_hidden), **settings,
                                       summary=fully_connected(2, args.summary_sizes) if method == "lift" else None)
                          for _ in range(args.n_blocks)])


def run(args, target: str, method: str, seed: int, device: torch.device) -> dict:
    x_train, x_test = samples(target, args.n_train, args.n_test)
    torch.manual_seed(seed)
    flow = build_flow(args, method).to(device)
    batches = DataLoader(x_train, args.batch_size, shuffle=True, generator=torch.Generator().manual_seed(seed))
    optimizer = torch.optim.Adam(flow.parameters(), args.step_size)
    schedule = torch.optim.lr_scheduler.StepLR(optimizer, args.halve_every, 0.5)
    flow(next(iter(batches)).to(device))  # initializes the shifts and scales
    losses = []
    for _ in trange(args.epochs):
        for x in batches:
            loss = -flow(x.to(device)).mean()
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            schedule.step()
            losses.append(loss.detach())
    with torch.no_grad():
        trained = flow.trained(x_train.to(device))
        held_out = -float(trained(x_test.to(device)).mean())
    near_zero = float(np.mean([potential.near_zero() for potential in trained.potentials]))
    return dict(training_loss=torch.stack(losses).cpu().numpy(), held_out_loss=held_out, near_zero=near_zero,
                flow=trained.state_dict(), summary=f"held-out loss {held_out:.3f}, near zero {near_zero:.3f}")


def middle(group: list[dict]) -> dict:
    """The run of median held-out loss."""
    return sorted(group, key=lambda run: run["held_out_loss"])[(len(group) - 1) // 2]


def smoothed(run: dict) -> np.ndarray:
    """The mean of the training loss over every 100 iterations, then a running median over four of these means."""
    losses = run["training_loss"]
    means = losses[:len(losses) // 100 * 100].reshape(-1, 100).mean(1)
    return np.array([np.median(means[max(0, i - 3):i + 1]) for i in range(len(means))])


def density(args, run: dict, points: int = 100) -> np.ndarray:
    flow = build_flow(args, "pgd")  # the trained flow stores its weights themselves
    flow.load_state_dict(run["flow"])
    side = torch.linspace(-4, 4, points)
    with torch.no_grad():
        return flow(torch.cartesian_prod(side, side)).exp().view(points, points).numpy()


def loss_panel(ax, runs: dict[str, list[dict]], over_seeds: bool) -> None:
    """The loss of each seed, and in bold their median or the one of the seed of median held-out loss."""
    lowest, highest = np.inf, -np.inf
    for method, group in runs.items():
        curves, style = np.array([smoothed(run) for run in group]), STYLES[method]
        x = 100 * np.arange(1, curves.shape[1] + 1)
        ax.plot(x, curves.T, color=style["color"], ls=style["ls"], lw=0.5, alpha=0.4)
        ax.plot(x, np.median(curves, 0) if over_seeds else smoothed(middle(group)), **style, zorder=3)
        late = curves[:, len(x) // 10:]
        lowest, highest = min(lowest, late.min()), max(highest, late.max())
    margin = 0.06 * (highest - lowest)
    ax.set(xlabel="iteration", xlim=(0, x[-1]), ylim=(lowest - margin, highest + 6 * margin))
    frame(ax, "held-out loss", {method: f"{middle(group)['held_out_loss']:.3f}" for method, group in runs.items()})
    if "softplus" in runs:
        ax.set_title(f"{middle(runs['softplus'])['near_zero']:.2f} near zero", color=STYLES["softplus"]["color"])


def draw(args) -> None:
    apply_paper_style()
    found = load_records(args)
    fig = plt.figure(figsize=(TEXT_WIDTH, 2.5), layout="constrained")
    cells = fig.add_gridspec(2, len(found), height_ratios=(1, 1.5))
    for k, (target, runs) in enumerate(found.items()):
        x, = samples(target, args.n_train)
        images = {"data": np.histogram2d(*x.numpy().T, 200, range=[[-4, 4], [-4, 4]])[0]}
        images.update({method: density(args, middle(group)) for method, group in runs.items()})
        for (name, image), cell in zip(images.items(), cells[0, k].subgridspec(1, len(images))):
            ax, style = fig.add_subplot(cell, xticks=[], yticks=[]), STYLES.get(name, dict(label=name, color="black"))
            ax.imshow(image.T, origin="lower")
            ax.set_title(style["label"], color=style["color"], fontsize=6)
            ax.spines[:].set(visible=True, color=style["color"])
        ax = fig.add_subplot(cells[1, k])
        loss_panel(ax, runs, over_seeds=False)
        if k == 0:
            ax.set_ylabel("training loss")
    save(fig, plotsdir(args.experiment), "flows")

    target, runs = next(iter(found.items()))
    fig, ax = plt.subplots(figsize=(COLUMN, 1.8), layout="constrained")
    loss_panel(ax, runs, over_seeds=True)
    ax.set_ylabel("training loss")
    legend_of_methods(fig, runs)
    save(fig, plotsdir(args.experiment), target)


if __name__ == "__main__":
    args = setup_environment(CONFIG_FILE, ignore_arg_list=IGNORED,
                             sequence_args_and_types=SEQUENCES + [("summary_sizes", int)])
    torch.set_default_dtype(torch.float64)
    if args.phase == "train":
        train(args, run)
    elif args.phase == "visualization":
        draw(args)
