"""Image classification with the network of Sivaprasad et al. (2021) (Section 6.4, Appendix C.7, Figures 6 and 12).

    python scripts/classification.py --phase train
    python scripts/classification.py --phase visualization
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F
from projorg import plotsdir, setup_environment

from lift import ICNN, build_method, fully_connected, hoedt_klambauer_
from lift.dataset.cifar import cifar10
from lift.evaluation.experiment import IGNORED, SEQUENCES, load_records, train
from lift.models.stored import stored_values
from lift.utils.plotting import COLUMN, apply_paper_style, draw_curves, frame, legend_of_methods, plt, save

CONFIG_FILE = "classification.json"


@torch.no_grad()
def accuracy(network: ICNN, x: torch.Tensor, y: torch.Tensor) -> float:
    return 100 * float((network(x).argmax(1) == y).double().mean())


def run(args, target: str, name: str, seed: int, device: torch.device) -> dict:
    (x, y), validation, test = (tuple(t.to(device) for t in part) for part in cifar10(seed))
    torch.manual_seed(seed)
    network = hoedt_klambauer_(ICNN(x.shape[1], args.hidden_size, args.n_hidden, output_size=10, activation=F.elu,
                                    quadratic=0, skip=False, output_bias=True))
    method = build_method(name, network, summary=fully_connected(x.shape[1], args.summary_sizes),
                          size=args.summary_sizes[-1], normalize="none", offset=stored_values(network))
    method.to(device)
    optimizer = torch.optim.Adam(method.parameters(), getattr(args, f"step_size_{name}"))
    order = torch.Generator().manual_seed(31337 + seed)

    curves = {"training_loss": [], "validation_accuracy": [], "test_accuracy": []}
    for epoch in range(args.epochs):
        total = 0.0
        for batch in torch.randperm(len(x), generator=order).split(args.batch_size):
            loss = F.cross_entropy(method(x[batch]), y[batch])
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            method.after_step()
            total += loss.item() * len(batch)
        trained = method.trained_network(x[:args.n_reference])
        curves["training_loss"].append(total / len(x))
        curves["validation_accuracy"].append(accuracy(trained, *validation))
        curves["test_accuracy"].append(accuracy(trained, *test))
        best = int(np.argmax(curves["validation_accuracy"]))
        if best == epoch:
            state = trained.state_dict()
        if epoch - best >= args.patience:
            break
    selected = curves["test_accuracy"][best]
    return dict(curves, selected_epoch=best + 1, selected_test_accuracy=selected, network=state,
                summary=f"test accuracy {selected:.2f}% at epoch {best + 1}")


def draw(args) -> None:
    """The epochs that all runs reach, the median over the seeds, and their range."""
    apply_paper_style()
    runs = load_records(args)["cifar10"]
    last = min(len(record["training_loss"]) for found in runs.values() for record in found)
    fig, axes = plt.subplots(1, 2, figsize=(COLUMN, 1.5), layout="constrained")
    for ax, curve, label in zip(axes, ("training_loss", "test_accuracy"), ("training loss", "test accuracy (%)")):
        for name, found in runs.items():
            draw_curves(ax, np.arange(1, last + 1), [record[curve][:last] for record in found], name, quantiles=(0, 1))
        ax.set(xlabel="epoch", ylabel=label, xlim=(1, last), xticks=[1, (1 + last) // 2, last])
    selected = {name: [record["selected_test_accuracy"] for record in found] for name, found in runs.items()}
    frame(axes[0], "test accuracy (%)", {name: f"{np.median(values):.1f}" for name, values in selected.items()})
    axes[0].set_ylim(top=1.4 * axes[0].get_ylim()[1])
    legend_of_methods(fig, runs)
    save(fig, plotsdir(args.experiment), "classification")


if __name__ == "__main__":
    args = setup_environment(CONFIG_FILE, ignore_arg_list=IGNORED,
                             sequence_args_and_types=SEQUENCES + [("summary_sizes", int)])
    if args.phase == "train":
        train(args, run)
    elif args.phase == "visualization":
        draw(args)
