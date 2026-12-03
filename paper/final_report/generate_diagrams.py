"""Generate publication figures for the final SFA report.

The diagrams encode only the frozen project contract documented in the final
report.  They deliberately contain no inferred performance values.  Matplotlib
is used so that the PDF outputs remain vector-native while matching the typography
and colour system of the quantitative figures in ``generate_figures.py``.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Rectangle

OUT = Path(__file__).resolve().parent / "figures"
OUT.mkdir(parents=True, exist_ok=True)

INK = "#24313D"
MUTED = "#637282"
BLUE = "#2F6B9A"
BLUE_LIGHT = "#E9F1F7"
GREEN = "#4C956C"
GREEN_LIGHT = "#E9F5EE"
ORANGE = "#D97732"
ORANGE_LIGHT = "#FFF1E6"
PURPLE = "#7755A2"
PURPLE_LIGHT = "#F1ECF7"
RED = "#B85555"
RED_LIGHT = "#F8EAEA"
GREY = "#7D8B97"
GREY_LIGHT = "#F2F5F7"
WHITE = "#FFFFFF"

plt.rcParams.update(
    {
        "font.family": "serif",
        "font.serif": ["STIX Two Text", "Times New Roman", "DejaVu Serif"],
        "mathtext.fontset": "stix",
        "font.size": 8.4,
        "axes.titlesize": 10,
        "axes.labelsize": 9,
        "figure.dpi": 180,
        "savefig.dpi": 320,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    }
)


def save(fig: plt.Figure, stem: str) -> None:
    """Save a vector PDF and a high-resolution review PNG."""
    fig.savefig(OUT / f"{stem}.pdf", bbox_inches="tight", facecolor=WHITE)
    fig.savefig(OUT / f"{stem}.png", bbox_inches="tight", facecolor=WHITE)
    plt.close(fig)


def rounded_box(
    ax: plt.Axes,
    x: float,
    y: float,
    w: float,
    h: float,
    title: str,
    body: str,
    *,
    edge: str,
    face: str,
    title_size: float = 8.2,
    body_size: float = 7.2,
    title_color: str | None = None,
    body_color: str = INK,
    linestyle: str = "-",
    linewidth: float = 1.15,
    zorder: int = 3,
) -> FancyBboxPatch:
    """Draw a report-style rounded rectangle with a title and compact body."""
    patch = FancyBboxPatch(
        (x, y),
        w,
        h,
        boxstyle="round,pad=0.025,rounding_size=0.08",
        linewidth=linewidth,
        edgecolor=edge,
        facecolor=face,
        linestyle=linestyle,
        zorder=zorder,
    )
    ax.add_patch(patch)
    ax.text(
        x + 0.12,
        y + h - 0.17,
        title,
        ha="left",
        va="top",
        fontsize=title_size,
        fontweight="bold",
        color=title_color or edge,
        zorder=zorder + 1,
    )
    ax.text(
        x + 0.12,
        y + h - 0.47,
        body,
        ha="left",
        va="top",
        fontsize=body_size,
        color=body_color,
        linespacing=1.15,
        zorder=zorder + 1,
    )
    return patch


def arrow(
    ax: plt.Axes,
    start: tuple[float, float],
    end: tuple[float, float],
    *,
    color: str = GREY,
    style: str = "-|>",
    connectionstyle: str = "arc3,rad=0",
    linestyle: str = "-",
    linewidth: float = 1.25,
    mutation_scale: float = 10,
    zorder: int = 2,
) -> FancyArrowPatch:
    """Draw an uncluttered directed connector."""
    patch = FancyArrowPatch(
        start,
        end,
        arrowstyle=style,
        connectionstyle=connectionstyle,
        color=color,
        linestyle=linestyle,
        linewidth=linewidth,
        mutation_scale=mutation_scale,
        shrinkA=0,
        shrinkB=0,
        zorder=zorder,
    )
    ax.add_patch(patch)
    return patch


def architecture() -> None:
    """Final SFA causal dataflow and training-only supervision."""
    fig, ax = plt.subplots(figsize=(12.0, 7.2))
    ax.set_xlim(0, 21.7)
    ax.set_ylim(0, 11.5)
    ax.axis("off")

    # Landscape layout: visual path above, motion path through the centre,
    # and privileged supervision in a separate lower band.
    ax.add_patch(
        FancyBboxPatch(
            (0.12, 2.62),
            21.46,
            8.66,
            boxstyle="round,pad=0.02,rounding_size=0.10",
            facecolor="#FBFCFD",
            edgecolor="#DCE3E8",
            linewidth=1.25,
            zorder=0,
        )
    )
    ax.add_patch(
        FancyBboxPatch(
            (0.12, 0.15),
            21.46,
            2.18,
            boxstyle="round,pad=0.02,rounding_size=0.10",
            facecolor="#FFFAF6",
            edgecolor="#E9C6A8",
            linewidth=1.25,
            linestyle="--",
            zorder=0,
        )
    )
    ax.text(0.42, 10.86, "CAUSAL INFERENCE PATH", color=BLUE, fontsize=10.4, fontweight="bold")
    ax.text(
        0.42,
        1.96,
        "TRAINING-ONLY PRIVILEGED SUPERVISION",
        color=ORANGE,
        fontsize=10.0,
        fontweight="bold",
    )

    # Visual path.
    rounded_box(
        ax,
        0.55,
        8.28,
        2.80,
        1.42,
        "Past exocentric RGB",
        r"$[s-h-4,\,s-h)$ only",
        edge=BLUE,
        face=BLUE_LIGHT,
        title_size=9.2,
        body_size=8.2,
        linewidth=1.6,
    )
    rounded_box(
        ax,
        4.02,
        8.28,
        2.88,
        1.42,
        "Frozen scene encoder",
        "DINOv2 ViT-S/14\nglobal + patch tokens",
        edge=BLUE,
        face=BLUE_LIGHT,
        title_size=9.2,
        body_size=8.1,
        linewidth=1.6,
    )
    rounded_box(
        ax,
        8.70,
        8.20,
        2.82,
        1.50,
        "Geometric router",
        "past-only tube selection\n" + r"gate $\alpha\,\sigma(g_r(d))$",
        edge=PURPLE,
        face=PURPLE_LIGHT,
        title_size=9.2,
        body_size=8.1,
        linewidth=1.6,
    )
    rounded_box(
        ax,
        12.18,
        8.28,
        2.88,
        1.42,
        "Shared tube encoder",
        "shared X3D-S\nbody + interaction tubes",
        edge=BLUE,
        face=BLUE_LIGHT,
        title_size=9.2,
        body_size=8.1,
        linewidth=1.6,
    )

    # Motion path.
    rounded_box(
        ax,
        0.55,
        5.32,
        2.80,
        1.42,
        "Past RTMW pose",
        "WholeBody133\n15 fps; validity masked",
        edge=GREEN,
        face=GREEN_LIGHT,
        title_size=9.2,
        body_size=8.1,
        linewidth=1.6,
    )
    rounded_box(
        ax,
        0.55,
        3.25,
        2.80,
        1.28,
        "Horizon query",
        r"$h\in\{0.5,1,2,4\}$ s",
        edge=PURPLE,
        face=PURPLE_LIGHT,
        title_size=9.2,
        body_size=8.2,
        linewidth=1.6,
    )
    rounded_box(
        ax,
        4.02,
        4.62,
        2.88,
        1.68,
        "Causal skeleton encoder",
        "8 / 30 / 60 frames\n6-layer Transformer\nhorizon-conditioned",
        edge=GREEN,
        face=GREEN_LIGHT,
        title_size=9.2,
        body_size=8.0,
        linewidth=1.6,
    )
    rounded_box(
        ax,
        7.55,
        4.76,
        2.62,
        1.42,
        "Future decoder",
        "15 time queries\n2 decoder layers",
        edge=GREEN,
        face=GREEN_LIGHT,
        title_size=9.2,
        body_size=8.1,
        linewidth=1.6,
    )
    rounded_box(
        ax,
        10.82,
        4.68,
        2.88,
        1.58,
        "Structured forecast",
        "133$\\times$2 offsets\n10 part + 1 root hazards",
        edge=GREEN,
        face=GREEN_LIGHT,
        title_size=9.2,
        body_size=8.1,
        linewidth=1.6,
    )

    # Both branches meet at the conservative semantic residual.
    rounded_box(
        ax,
        14.92,
        5.18,
        3.28,
        1.78,
        "Conservative fusion",
        "$f_{base}$ + gated $r(d)$\n"
        + r"semantic gate $\alpha\,\sigma(g_s(d))$"
        + "\nzero-init residual",
        edge=PURPLE,
        face=PURPLE_LIGHT,
        title_size=9.2,
        body_size=8.0,
        linewidth=1.7,
    )
    rounded_box(
        ax,
        18.85,
        5.28,
        2.28,
        1.58,
        "Class ranking",
        "cosine vs 67 fixed\n768-D text prototypes",
        edge=RED,
        face=RED_LIGHT,
        title_size=9.0,
        body_size=8.0,
        linewidth=1.7,
    )

    # Short main-flow connectors.
    flow = {"linewidth": 1.8, "mutation_scale": 12}
    arrow(ax, (3.35, 8.99), (4.02, 8.99), color=BLUE, **flow)
    arrow(ax, (11.52, 8.95), (12.18, 8.95), color=BLUE, **flow)
    arrow(ax, (3.35, 6.03), (4.02, 5.65), color=GREEN, **flow)
    arrow(ax, (3.35, 3.89), (4.02, 5.10), color=PURPLE, **flow)
    arrow(ax, (6.90, 5.46), (7.55, 5.46), color=GREEN, **flow)
    arrow(ax, (10.17, 5.47), (10.82, 5.47), color=GREEN, **flow)
    arrow(ax, (12.26, 6.26), (10.58, 8.20), color=PURPLE, **flow)
    arrow(ax, (13.70, 5.54), (14.92, 5.85), color=PURPLE, **flow)
    arrow(ax, (15.06, 8.72), (16.46, 6.96), color=BLUE, **flow)
    arrow(ax, (18.20, 6.07), (18.85, 6.07), color=RED, **flow)

    # Past RGB crops travel below the visual row; the global descriptor skips above it.
    ax.plot([1.95, 1.95, 8.38], [8.28, 7.70, 7.70], color=BLUE, linewidth=1.8, zorder=2)
    arrow(ax, (8.38, 7.70), (9.15, 8.20), color=BLUE, **flow)
    ax.text(6.45, 7.58, "past RGB crops", color=BLUE, fontsize=8.0, ha="center", va="top")
    ax.plot([6.16, 6.16, 16.80, 16.80], [9.70, 10.46, 10.46, 7.25],
            color=BLUE, linewidth=1.8, zorder=2)
    arrow(ax, (16.80, 7.25), (16.80, 6.96), color=BLUE, **flow)
    ax.text(12.92, 10.58, "global scene skip", color=BLUE, fontsize=8.0, ha="center", va="bottom")

    # Action loss cannot update the offset/hazard heads.
    ax.plot([14.05, 14.05], [5.12, 5.88], color=ORANGE, linewidth=3.0, zorder=5)
    ax.text(14.30, 4.88, "action-gradient stop", color=ORANGE, fontsize=8.0,
            ha="center", va="top", fontweight="bold")

    # Training-only target path.
    rounded_box(
        ax,
        4.02,
        0.42,
        4.88,
        1.18,
        "Future RTMW pseudo-teacher",
        "15 fixed samples in $[s-0.5,\\,s+1.0]$\nmasked and censored",
        edge=ORANGE,
        face=ORANGE_LIGHT,
        title_size=9.0,
        body_size=8.0,
        linewidth=1.6,
    )
    rounded_box(
        ax,
        9.72,
        0.42,
        5.18,
        1.18,
        "Direct pseudo-target objectives",
        "part-balanced trajectory Smooth L1\ncensored hazard BCE",
        edge=ORANGE,
        face=ORANGE_LIGHT,
        title_size=9.0,
        body_size=8.0,
        linewidth=1.6,
    )
    arrow(ax, (8.90, 1.01), (9.72, 1.01), color=ORANGE, linestyle="--", **flow)
    arrow(ax, (12.31, 1.60), (12.31, 4.68), color=ORANGE, linestyle="--", **flow)
    ax.text(12.56, 3.23, "supervises forecast only", color=ORANGE, fontsize=8.0,
            rotation=90, ha="left", va="center")
    ax.text(21.10, 1.70, "never an inference input", color=ORANGE, fontsize=8.0,
            ha="right", va="center", fontweight="bold")

    ax.text(
        21.15,
        10.92,
        "solid: inference computation\ndashed: supervision only",
        ha="right",
        va="top",
        fontsize=8.0,
        color=MUTED,
    )
    save(fig, "sfa_final_architecture")


def causal_protocol() -> None:
    """Causal observation windows and the training-only teacher interval."""
    fig, ax = plt.subplots(figsize=(9.15, 3.95))
    ax.set_xlim(-8.65, 1.35)
    ax.set_ylim(0.0, 6.0)

    # Target-action region and start boundary.
    ax.add_patch(Rectangle((0, 0.62), 1.35, 5.00, color=RED_LIGHT, zorder=0))
    ax.axvline(0, color=RED, linewidth=1.45, zorder=1)
    ax.text(
        0.64,
        1.15,
        "target action\nbegins at $s$",
        color=RED,
        fontsize=7.2,
        ha="center",
        va="center",
    )

    horizons = [0.5, 1.0, 2.0, 4.0]
    ys = [4.40, 3.35, 2.30, 1.25]
    bar_h = 0.42
    for h, y in zip(horizons, ys, strict=True):
        start = -h - 4.0
        end = -h
        ax.add_patch(
            FancyBboxPatch(
                (start, y - bar_h / 2),
                4.0,
                bar_h,
                boxstyle="round,pad=0.01,rounding_size=0.05",
                facecolor=BLUE_LIGHT,
                edgecolor=BLUE,
                linewidth=1.15,
                zorder=3,
            )
        )
        ax.text(
            start + 2.0,
            y,
            "4 s causal observation",
            ha="center",
            va="center",
            fontsize=7.1,
            color=INK,
        )
        ax.scatter([end], [y], s=28, facecolor=WHITE, edgecolor=BLUE, linewidth=1.25, zorder=4)
        ax.text(
            -8.55,
            y,
            f"$h={h:g}$ s",
            ha="left",
            va="center",
            fontsize=8,
            fontweight="bold",
            color=BLUE,
        )
        ax.annotate(
            "",
            xy=(0, y + 0.29),
            xytext=(end, y + 0.29),
            arrowprops={
                "arrowstyle": "<->",
                "color": PURPLE,
                "linewidth": 0.9,
                "shrinkA": 0,
                "shrinkB": 0,
            },
            zorder=2,
        )
        ax.text(
            (end + 0) / 2,
            y + 0.38,
            "$h$",
            ha="center",
            va="bottom",
            fontsize=7.0,
            color=PURPLE,
            fontweight="bold",
        )
        ax.text(
            end, y - 0.34, r"$s-h$ (excluded)", ha="center", va="top", fontsize=6.4, color=MUTED
        )

    # The 15 teacher queries are labels, not inputs.
    teacher_times = np.linspace(-0.5, 1.0, 15)
    teacher_y = 5.45
    ax.plot([-0.5, 1.0], [teacher_y, teacher_y], color=ORANGE, linewidth=2.0, zorder=3)
    ax.scatter(teacher_times, np.full_like(teacher_times, teacher_y), s=16, color=ORANGE, zorder=4)
    ax.text(
        -8.55,
        teacher_y,
        "future-pose target",
        ha="left",
        va="center",
        fontsize=8,
        fontweight="bold",
        color=ORANGE,
    )
    ax.text(
        0.25,
        teacher_y + 0.27,
        r"15 queries: $[s-0.5,\,s+1.0]$",
        ha="center",
        va="bottom",
        fontsize=7.2,
        color=ORANGE,
    )
    ax.text(
        0.98, teacher_y - 0.27, "supervision only", ha="right", va="top", fontsize=6.7, color=ORANGE
    )

    ax.text(
        -8.55,
        0.34,
        "Four horizon views stay grouped under one source annotation; train and validation takes are disjoint.",
        ha="left",
        va="center",
        fontsize=7.2,
        color=INK,
        bbox={
            "boxstyle": "round,pad=0.28",
            "facecolor": GREY_LIGHT,
            "edgecolor": "#D6DDE3",
            "linewidth": 0.8,
        },
    )

    ax.set_xlabel(r"time relative to target start $s$ (seconds)")
    ax.set_xticks(np.arange(-8, 2, 1))
    ax.set_yticks([])
    ax.spines[["left", "right", "top"]].set_visible(False)
    ax.spines["bottom"].set_color(MUTED)
    ax.tick_params(axis="x", colors=MUTED, labelsize=7.5)
    ax.grid(axis="x", color="#E6EBEF", linewidth=0.6, zorder=0)
    save(fig, "sfa_causal_protocol")


def design_evolution() -> None:
    """Evidence-driven path from the interim hypothesis to the frozen evaluation."""
    fig, ax = plt.subplots(figsize=(10.1, 4.45))
    ax.set_xlim(0, 15.35)
    ax.set_ylim(0, 7.0)
    ax.axis("off")

    stages = [
        (
            0.30,
            4.55,
            "1  Interim hypothesis",
            "coarse pose; optional hand\nmotion-guided visual search",
            BLUE,
            BLUE_LIGHT,
        ),
        (
            4.10,
            4.55,
            "2  Data + protocol freeze",
            "WholeBody133; causal QC\ntake-disjoint grouped horizons",
            GREEN,
            GREEN_LIGHT,
        ),
        (
            7.90,
            4.55,
            "3  Static anchor",
            "last-pose route\ntransferred semantic base",
            GREEN,
            GREEN_LIGHT,
        ),
        (
            11.70,
            4.55,
            "4  Indirect Full trial",
            "CE-only routing was\ntarget-under-constrained",
            ORANGE,
            ORANGE_LIGHT,
        ),
        (
            11.70,
            2.05,
            "5  Direct pseudo-targets",
            "15 offset queries\n11 censored motion hazards",
            ORANGE,
            ORANGE_LIGHT,
        ),
        (
            7.90,
            2.05,
            "6  Stability package",
            "detach offset/hazard outputs; low gates\nzero residual; differential rates",
            PURPLE,
            PURPLE_LIGHT,
        ),
        (
            4.10,
            2.05,
            "7  Formal training",
            "E4 Static anchor + 8 Full epochs\nfixed training protocol",
            PURPLE,
            PURPLE_LIGHT,
        ),
        (
            0.30,
            2.05,
            "8  Auditable evidence",
            "Static E8 vs Full E4\neight cumulative epochs each\nFull E1 same-checkpoint alpha toggle",
            RED,
            RED_LIGHT,
        ),
    ]

    for x, y, title, body, edge, face in stages:
        rounded_box(
            ax,
            x,
            y,
            3.20,
            1.35,
            title,
            body,
            edge=edge,
            face=face,
            title_size=7.7,
            body_size=6.8,
        )

    # Serpentine reading path.
    for left_x in [0.30, 4.10, 7.90]:
        arrow(ax, (left_x + 3.20, 5.225), (left_x + 3.80, 5.225), color=GREY)
    arrow(ax, (13.30, 4.55), (13.30, 3.40), color=GREY, connectionstyle="arc3,rad=-0.18")
    for right_x in [11.70, 7.90, 4.10]:
        arrow(ax, (right_x, 2.725), (right_x - 0.60, 2.725), color=GREY)

    ax.text(
        0.31,
        6.45,
        "HYPOTHESIS",
        color=BLUE,
        fontsize=7.4,
        fontweight="bold",
    )
    ax.text(
        4.10,
        6.45,
        "CONTRACT + ANCHOR",
        color=GREEN,
        fontsize=7.4,
        fontweight="bold",
    )
    ax.text(
        11.70,
        6.45,
        "DIAGNOSTIC TRIAL",
        color=ORANGE,
        fontsize=7.4,
        fontweight="bold",
    )
    ax.text(
        7.90,
        1.54,
        "FORMAL SYSTEM",
        color=PURPLE,
        fontsize=7.4,
        fontweight="bold",
    )
    ax.text(
        0.30,
        1.54,
        "EVIDENCE",
        color=RED,
        fontsize=7.4,
        fontweight="bold",
    )

    # Evidence rule prevents developmental trials from being misrepresented.
    ax.add_patch(
        FancyBboxPatch(
            (0.30, 0.28),
            14.60,
            0.74,
            boxstyle="round,pad=0.02,rounding_size=0.07",
            facecolor=GREY_LIGHT,
            edgecolor="#D6DDE3",
            linewidth=0.9,
            zorder=1,
        )
    )
    ax.text(
        7.60,
        0.65,
        "Development trials motivate design decisions; quantitative claims come only from frozen formal comparisons.",
        ha="center",
        va="center",
        color=INK,
        fontsize=7.2,
        fontweight="bold",
        zorder=2,
    )
    save(fig, "sfa_design_evolution")


if __name__ == "__main__":
    architecture()
    causal_protocol()
    design_evolution()
