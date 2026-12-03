"""Generate report figures from frozen SFA evaluation logs.

The numeric constants below are copied from the verified JSONL/evaluation JSON
artifacts listed in the final report's reproducibility appendix.  Percentages are
computed only for display; no smoothing or value filtering is applied.  The
retrospective checkpoint reporting rule is documented explicitly in the report.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

OUT = Path(__file__).resolve().parent / "figures"
OUT.mkdir(parents=True, exist_ok=True)

BLUE = "#2F6B9A"
ORANGE = "#E07A3F"
GREEN = "#4C956C"
PURPLE = "#7A5AA6"
GRID = "#D8DEE6"

plt.rcParams.update(
    {
        "font.family": "serif",
        "font.serif": ["STIX Two Text", "Times New Roman", "DejaVu Serif"],
        "mathtext.fontset": "stix",
        "font.size": 9,
        "axes.titlesize": 10,
        "axes.labelsize": 9,
        "legend.fontsize": 8,
        "xtick.labelsize": 8,
        "ytick.labelsize": 8,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "figure.dpi": 180,
        "savefig.dpi": 300,
    }
)


def save(fig: plt.Figure, stem: str) -> None:
    fig.savefig(OUT / f"{stem}.pdf", bbox_inches="tight")
    fig.savefig(OUT / f"{stem}.png", bbox_inches="tight")
    plt.close(fig)


def main_results() -> None:
    metrics = ["Top-1", "Top-5", "MR"]
    static = np.array([8.619281, 29.166667, 9.238641])
    # Full E4 follows the four-epoch Static anchor.  Static E8 and Full E4
    # therefore both represent eight cumulative stage passes.  This aligns
    # stage count, but not FLOPs or the complete optimisation recipe.
    full = np.array([9.967320, 30.514706, 10.003603])

    horizons = ["0.5 s", "1 s", "2 s", "4 s"]
    static_h = np.array(
        [
            [8.169935, 29.575163, 8.675040],
            [9.803922, 30.065361, 10.713710],
            [8.823530, 28.431374, 9.808156],
            [7.679739, 28.594771, 7.757656],
        ]
    )
    full_h = np.array(
        [
            [9.313726, 29.901960, 9.217064],
            [10.620915, 31.535947, 10.559072],
            [9.477124, 30.882353, 9.508464],
            [10.457516, 29.738563, 10.729809],
        ]
    )
    delta_h = full_h - static_h

    fig, (ax0, ax1) = plt.subplots(
        1, 2, figsize=(7.25, 3.05), gridspec_kw={"width_ratios": [1.05, 1.2]}
    )
    x = np.arange(len(metrics))
    width = 0.34
    bars0 = ax0.bar(x - width / 2, static, width, label="Static E8", color=BLUE)
    bars1 = ax0.bar(x + width / 2, full, width, label="Full E4", color=ORANGE)
    ax0.set_xticks(x, metrics)
    ax0.set_ylabel("Validation score (%)")
    ax0.set_title("(a) Cumulative-eight-stage comparison")
    ax0.grid(axis="y", color=GRID, linewidth=0.7)
    ax0.legend(frameon=False, loc="upper left")
    ax0.set_ylim(0, 35)
    for bars in (bars0, bars1):
        for bar in bars:
            ax0.text(
                bar.get_x() + bar.get_width() / 2,
                bar.get_height() + 0.55,
                f"{bar.get_height():.2f}",
                ha="center",
                va="bottom",
                fontsize=7,
            )

    limit = max(abs(delta_h.min()), abs(delta_h.max()))
    image = ax1.imshow(delta_h, cmap="RdYlGn", vmin=-limit, vmax=limit)
    ax1.set_xticks(np.arange(len(metrics)), metrics)
    ax1.set_yticks(np.arange(len(horizons)), horizons)
    ax1.set_title("(b) Full minus Static (percentage points)")
    for row in range(delta_h.shape[0]):
        for col in range(delta_h.shape[1]):
            ax1.text(
                col,
                row,
                f"{delta_h[row, col]:+.2f}",
                ha="center",
                va="center",
                color=("white" if abs(delta_h[row, col]) >= 0.55 * limit else "#222222"),
                fontweight="bold",
                fontsize=8,
            )
    for spine in ax1.spines.values():
        spine.set_visible(True)
        spine.set_color("white")
    cbar = fig.colorbar(image, ax=ax1, fraction=0.046, pad=0.04)
    cbar.ax.tick_params(labelsize=7)
    fig.suptitle(
        "SFA validation results with cumulative training-stage alignment",
        y=1.02,
    )
    fig.tight_layout()
    save(fig, "main_results")


def training_dynamics() -> None:
    epochs = np.arange(1, 9)
    train_top1 = 100 * np.array(
        [
            0.2094218415,
            0.2389721627,
            0.2524625268,
            0.2616702355,
            0.2699143469,
            0.2820128480,
            0.2895074946,
            0.2932548180,
        ]
    )
    val_top1 = 100 * np.array(
        [
            0.1025326797,
            0.1025326797,
            0.0845588235,
            0.0996732026,
            0.1000816993,
            0.0984477124,
            0.0988562092,
            0.1025326797,
        ]
    )
    route_gate = np.array(
        [
            0.03515625,
            0.0251463348,
            0.0183109458,
            0.0158691406,
            0.0136108398,
            0.0132628796,
            0.0128498451,
            0.0128241894,
        ]
    )
    semantic_effect = np.array(
        [
            0.1646680466,
            0.3686320583,
            0.2593985216,
            0.4988863908,
            0.7736091458,
            1.1828844664,
            1.3606775719,
            1.4027604730,
        ]
    )

    fig, (ax0, ax1) = plt.subplots(1, 2, figsize=(7.25, 2.9))
    ax0.plot(epochs, train_top1, "o-", color=BLUE, label="Train Top-1")
    ax0.plot(epochs, val_top1, "o-", color=ORANGE, label="Validation Top-1")
    ax0.set_xticks(epochs)
    ax0.set_xlabel("Full epoch")
    ax0.set_ylabel("Top-1 (%)")
    ax0.set_title("(a) Optimization and generalization gap")
    ax0.grid(color=GRID, linewidth=0.7)
    ax0.legend(frameon=False)

    line0 = ax1.plot(epochs, route_gate, "o-", color=GREEN, label="Route gate")[0]
    ax1.set_xticks(epochs)
    ax1.set_xlabel("Full epoch")
    ax1.set_ylabel("Mean route gate", color=GREEN)
    ax1.tick_params(axis="y", colors=GREEN)
    ax1.grid(color=GRID, linewidth=0.7)
    twin = ax1.twinx()
    line1 = twin.plot(
        epochs,
        semantic_effect,
        "s-",
        color=PURPLE,
        label="Semantic effect norm",
    )[0]
    twin.set_ylabel("Mean semantic effect norm", color=PURPLE)
    twin.tick_params(axis="y", colors=PURPLE)
    twin.spines["top"].set_visible(False)
    ax1.legend([line0, line1], [line0.get_label(), line1.get_label()], frameon=False)
    ax1.set_title("(b) Learned dynamic pathway")
    fig.tight_layout()
    save(fig, "training_dynamics")


def alpha_audit() -> None:
    labels = ["0.5 s", "1 s", "2 s", "4 s", "Overall"]
    delta = np.array(
        [
            [-0.163399, 0.980392, -0.044474],
            [-0.326797, -0.163400, -0.197874],
            [1.470588, 0.653595, 1.756692],
            [0.326797, 0.980392, 0.251071],
            [0.326797, 0.612745, 0.441354],
        ]
    )
    metrics = ["Top-1", "Top-5", "MR"]
    colors = [BLUE, ORANGE, GREEN]
    x = np.arange(len(labels))
    width = 0.23

    fig, ax = plt.subplots(figsize=(7.25, 2.9))
    for index, (metric, color) in enumerate(zip(metrics, colors, strict=True)):
        offset = (index - 1) * width
        bars = ax.bar(x + offset, delta[:, index], width, label=metric, color=color)
        for bar, value in zip(bars, delta[:, index], strict=True):
            va = "bottom" if value >= 0 else "top"
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                value + (0.05 if value >= 0 else -0.05),
                f"{value:+.2f}",
                ha="center",
                va=va,
                fontsize=6.6,
            )
    ax.axhline(0, color="#333333", linewidth=0.8)
    ax.set_xticks(x, labels)
    ax.set_ylabel(r"$\alpha=1$ minus $\alpha=0$ (pp)")
    ax.set_title("Paired inference-time routing audit on the same Full E1 checkpoint")
    ax.grid(axis="y", color=GRID, linewidth=0.7)
    ax.legend(frameon=False, ncol=3, loc="upper left")
    ax.set_ylim(-0.7, 2.15)
    fig.tight_layout()
    save(fig, "alpha_audit")


if __name__ == "__main__":
    main_results()
    training_dynamics()
    alpha_audit()
