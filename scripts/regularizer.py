"""Inpainting of faces with a learned convex regularizer (Section 6.3, Appendices C.6 and C.8, Figures 5 and 12).

    python scripts/regularizer.py --phase train
    python scripts/regularizer.py --phase visualization
"""
from __future__ import annotations

import numpy as np
import torch
from projorg import plotsdir, setup_environment
from torch.func import functional_call
from tqdm import tqdm

from lift import build_method
from lift.dataset.faces import load_faces
from lift.evaluation.experiment import IGNORED, SEQUENCES, load_records, train
from lift.evaluation.primal_dual import psnr, reconstruct
from lift.models.method import Method
from lift.models.regularizer import Regularizer, convolutional
from lift.models.stored import softplus_inverse
from lift.objectives.adversarial_regularizer import adversarial_loss, match_means
from lift.utils.plotting import COLUMN, STYLES, apply_paper_style, draw_curves, legend_of_methods, plt, save

CONFIG_FILE = "regularizer.json"
SHOWN = 1  # the test image in the figure


def build(args, name: str, seed: int, device: torch.device) -> tuple[Method, torch.optim.Optimizer]:
    torch.manual_seed(seed)
    network = Regularizer()
    if name != "lift":
        network.start_near_zero()
    method = build_method(name, network, summary=convolutional(args.channels, args.summary_size),
                          size=args.summary_size, normalize="norm", norm=args.norm, offset=args.offset).to(device)
    return method, torch.optim.Adam(method.parameters(), args.step_size, (args.beta1, args.beta2))


def training_step(args, method: Method, optimizer: torch.optim.Optimizer, clean: torch.Tensor,
                  masked: torch.Tensor) -> torch.Tensor:
    weights = method.weights(clean)
    loss = adversarial_loss(lambda x: functional_call(method.network, weights, (x,)), clean, masked, args.penalty)
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()
    method.after_step()
    return loss.detach()


def run(args, target: str, name: str, seed: int, device: torch.device) -> dict:
    clean, measured, mask = (t.to(device) for t in load_faces("training_data", seed))
    test_clean, test_measured, _ = (t.to(device) for t in load_faces("test_data", 0))
    masked, validation, fixed = match_means(measured, clean), slice(960, 964), clean[960:968]
    method, optimizer = build(args, name, seed, device)
    order = torch.Generator().manual_seed(seed + 101)
    batches = torch.cat([torch.randperm(len(clean), generator=order) for _ in range(args.epochs)])

    losses, curves, best = [], [], {"validation_psnr": 0.0}
    for iteration, batch in enumerate(tqdm(batches.split(args.batch_size)), 1):
        losses.append(training_step(args, method, optimizer, clean[batch], masked[batch]))
        if iteration == 1 or iteration % 100 == 0:
            network = method.trained_network(fixed)
            images = reconstruct(network, measured[validation], mask, args.validation_iterations)
            weights = torch.cat([network.get_parameter(n).flatten() for n in network.nonnegative])
            row = dict(iteration=iteration, validation_psnr=float(psnr(clean[validation], images).mean()),
                       near_zero=method.near_zero(fixed), median=softplus_inverse(weights.median()).item())
            if seed in args.curve_seeds:
                images = reconstruct(network, test_measured, mask, args.test_iterations)
                row["test_psnr"] = float(psnr(test_clean, images).mean())
            curves.append(row)
            if row["validation_psnr"] > best["validation_psnr"]:
                best = row | {"network": method.trained_network(clean)}

    images = reconstruct(best["network"], test_measured, mask, args.test_iterations)
    values = psnr(test_clean, images)
    return dict(training_loss=torch.stack(losses).cpu(), iteration=best["iteration"], test_psnr=float(values.mean()),
                curves={key: np.array([row[key] for row in curves]) for key in curves[0]},
                clean=test_clean[SHOWN].cpu(), measured=test_measured[SHOWN].cpu(), image=images[SHOWN].cpu(),
                network=best["network"].state_dict(),
                summary=f"test PSNR {float(values.mean()):.2f} dB with the weights of iteration {best['iteration']}")


def draw_tile(ax, image: torch.Tensor, clean: torch.Tensor, title: str, color: str = "0.35") -> None:
    ax.axis("on")
    ax.imshow(image[0].clamp(0, 1), cmap="gray", vmin=0, vmax=1)
    ax.set_title(title, color=color, fontsize=6, pad=2)
    ax.set(xticks=[], yticks=[])
    ax.spines[:].set(visible=True, color=color)
    if image is not clean:
        ax.text(0.04, 0.05, f"{float(psnr(clean[None], image[None])):.1f} dB", transform=ax.transAxes, color="white",
                fontsize=6, bbox=dict(facecolor="black", alpha=0.5, pad=1, lw=0))


def draw_regularizer(args, runs: dict[str, list[dict]]) -> None:
    """The images and the training loss of the first seed, with the median test PSNR over the seeds."""
    fig = plt.figure(figsize=(COLUMN, 1.2))
    left, right = fig.add_gridspec(1, 2, width_ratios=(1.4, 1), wspace=0.6)
    tiles, ax = left.subgridspec(2, 3, wspace=0.05, hspace=0.25).subplots(), fig.add_subplot(right)
    for tile in tiles.flat:
        tile.axis("off")
    first = next(iter(runs.values()))[0]
    draw_tile(tiles[0, 0], first["measured"], first["clean"], "measurement")
    draw_tile(tiles[0, 1], first["clean"], first["clean"], "clean")
    medians = {method: np.median([record["test_psnr"] for record in group]) for method, group in runs.items()}
    lines = [plt.Line2D([], [], **STYLES[method] | {"label": f"{value:.1f}"}) for method, value in medians.items()]
    tiles[0, 2].legend(handles=lines, title="median test\nPSNR (dB)", loc="upper left", fontsize=6, title_fontsize=6,
                       handlelength=1.5, handletextpad=0.4, borderpad=0, borderaxespad=0, labelspacing=0.2)
    for tile, (method, group) in zip(tiles[1], runs.items()):
        draw_tile(tile, group[0]["image"], group[0]["clean"], STYLES[method]["label"], STYLES[method]["color"])
        iterations = np.r_[1, np.arange(25, len(group[0]["training_loss"]) + 1, 25)]
        ax.plot(iterations, group[0]["training_loss"][iterations - 1], **STYLES[method])
        if method == "softplus":
            share = group[0]["curves"]["near_zero"][-1]
            ax.set_title(f"{share:.2f} near zero", color=STYLES[method]["color"], fontsize=7)
    ax.set(xlabel="iteration", ylabel="training loss")
    save(fig, plotsdir(args.experiment), "regularizer")


def draw_accuracy(args, runs: dict[str, list[dict]]) -> None:
    """The test PSNR along training for the seeds of ``args.curve_seeds``."""
    fig, ax = plt.subplots(figsize=(COLUMN, 1.2))
    for method, group in runs.items():
        curves = [record["curves"] for record in group if "test_psnr" in record["curves"]]
        if curves:
            draw_curves(ax, curves[0]["iteration"], [c["test_psnr"] for c in curves], method, quantiles=(0, 1))
    ax.set(xlabel="iteration", ylabel="test PSNR (dB)")
    legend_of_methods(fig, runs)
    save(fig, plotsdir(args.experiment), "accuracy")


def report(args, runs: dict[str, list[dict]]) -> None:
    """The numbers of Appendix C.6."""
    for method, group in runs.items():
        best, values = [r["iteration"] for r in group], [r["test_psnr"] for r in group]
        print(f"{method}, {len(group)} seeds: test PSNR {np.median(values):.2f} ({min(values):.2f} to "
              f"{max(values):.2f}) at iteration {np.median(best):.0f} ({min(best)} to {max(best)})")
        if method != "pgd":
            curves = [r["curves"] for r in group]
            steps = [np.diff(c["median"]) / np.diff(c["iteration"]) / args.step_size for c in curves]
            print("  step sizes per iteration of the median unconstrained weight:", np.median(steps, axis=0).round(1))


if __name__ == "__main__":
    args = setup_environment(CONFIG_FILE, ignore_arg_list=IGNORED,
                             sequence_args_and_types=SEQUENCES + [("channels", int), ("curve_seeds", int)])
    if args.phase == "train":
        train(args, run)
    elif args.phase == "visualization":
        apply_paper_style()
        runs = load_records(args)["faces"]
        report(args, runs)
        draw_regularizer(args, runs)
        if set(args.seeds) & set(args.curve_seeds):
            draw_accuracy(args, runs)
