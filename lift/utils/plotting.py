"""The style of the figures: a color and a line for each method, medians over the seeds with bands."""
from __future__ import annotations

import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.ndimage import median_filter

COLUMN, TEXT_WIDTH = 3.25, 6.75  # inches
STYLES = {
    "pgd": dict(label="PGD", color="#2ca02c", ls=(0, (3, 1.2, 1, 1.2)), lw=1.1),
    "softplus": dict(label="direct softplus", color="#d62728", ls=(0, (4, 1.6)), lw=1.1),
    "sivaprasad": dict(label="Sivaprasad et al.", color="#17becf", ls=(0, (1, 1.1)), lw=1.1),
    "exponential": dict(label="exponential", color="#d62728", ls=(0, (1, 1.1)), lw=1.1),
    "square": dict(label="square", color="#d62728", ls="-", lw=1.1),
    "lift_exponential": dict(label="lift, exponential", color="#ff7f0e", ls=(0, (4, 1.6)), lw=1.4),
    "lift": dict(label="lift", color="#ff7f0e", ls="-", lw=1.4),
}


def apply_paper_style() -> None:
    plt.rcParams.update({"font.family": "serif", "font.serif": ["cmr10", "DejaVu Serif"], "mathtext.fontset": "cm",
                         "axes.formatter.use_mathtext": True, "font.size": 7, "axes.labelsize": 8, "axes.titlesize": 8,
                         "axes.spines.top": False, "axes.spines.right": False, "xtick.major.size": 2.5,
                         "ytick.major.size": 2.5, "legend.frameon": False, "pdf.fonttype": 42, "ps.fonttype": 42,
                         "axes.unicode_minus": False})


def draw_curves(ax, x: np.ndarray, runs: np.ndarray, method: str, quantiles: tuple[float, float] = (0.1, 0.9),
                smooth: int = 1) -> None:
    """The median over the seeds, the rows of ``runs``, with a band between two quantiles.

    ``smooth`` is the length of the running median that is first applied to each seed.
    """
    runs = median_filter(np.asarray(runs, float), size=(1, smooth), mode="nearest")
    style = STYLES[method]
    ax.plot(x, np.median(runs, axis=0), **style, zorder=3)
    ax.fill_between(x, *np.quantile(runs, quantiles, axis=0), color=style["color"], alpha=0.15, lw=0, zorder=1)


def frame(ax, title: str, values: dict[str, str]) -> None:
    """The accuracy of each method, in a frame at the upper right of a panel."""
    handles = [plt.Line2D([], [], color=STYLES[m]["color"], ls=STYLES[m]["ls"], lw=1.2) for m in values]
    legend = ax.legend(handles, values.values(), title=title, loc="upper right", frameon=True, fancybox=False,
                       labelcolor=[STYLES[m]["color"] for m in values], handlelength=2.0, borderpad=0.3,
                       labelspacing=0.2, borderaxespad=0.1)
    legend.get_frame().set(edgecolor="0.65", linewidth=0.5)


def legend_of_methods(fig, methods) -> None:
    handles = [plt.Line2D([], [], **STYLES[m]) for m in methods]
    fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.5, 1.0), ncols=len(handles))


def save(fig, folder: str, name: str) -> None:
    path = os.path.join(folder, f"{name}.pdf")
    fig.savefig(path, bbox_inches="tight", dpi=300)
    plt.close(fig)
    print(f"Saved to {os.path.relpath(path)}")
