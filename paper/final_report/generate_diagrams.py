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
    fig, ax = plt.subplots(figsize=(10.4, 4.85))
    ax.set_xlim(0, 17.0)
    ax.set_ylim(0, 8.0)
    ax.axis("off")

    # Background bands separate inference-time computation from privileged targets.
    ax.add_patch(
        FancyBboxPatch(
            (0.10, 1.74),
            16.75,
            6.08,
            boxstyle="round,pad=0.02,rounding_size=0.10",
            facecolor="#FBFCFD",
            edgecolor="#DCE3E8",
            linewidth=0.9,
            zorder=0,
        )
    )
    ax.add_patch(
        FancyBboxPatch(
            (0.10, 0.12),
            16.75,
            1.34,
            boxstyle="round,pad=0.02,rounding_size=0.10",
            facecolor="#FFFAF6",
            edgecolor="#E9C6A8",
            linewidth=0.9,
            linestyle="--",
            zorder=0,
        )
    )
    ax.text(0.30, 7.60, "CAUSAL INFERENCE PATH", color=BLUE, fontsize=8.2, fontweight="bold")
    ax.text(
        0.30,
        1.20,
        "TRAINING-ONLY PRIVILEGED SUPERVISION",
        color=ORANGE,
        fontsize=8.2,
        fontweight="bold",
    )

    # Inputs.
    rounded_box(
        ax,
        0.36,
        6.06,
        2.40,
        1.03,
        "Past exocentric RGB",
        r"$[s-h-4,\,s-h)$ only",
        edge=BLUE,
        face=BLUE_LIGHT,
    )
    rounded_box(
        ax,
        0.36,
        4.02,
        2.40,
        1.13,
        "Past RTMW pose",
        "WholeBody133 at 15 fps\nvalidity masked",
        edge=GREEN,
        face=GREEN_LIGHT,
    )
    rounded_box(
        ax,
        0.36,
        2.52,
        2.40,
        0.88,
        "Horizon query",
        r"$h\in\{0.5,1,2,4\}$ s",
        edge=PURPLE,
        face=PURPLE_LIGHT,
    )

    # Visual and motion branches.
    rounded_box(
        ax,
        3.30,
        6.06,
        2.55,
        1.00,
        "Frozen scene encoder",
        "DINOv2 ViT-S/14\nglobal + patch tokens",
        edge=BLUE,
        face=BLUE_LIGHT,
    )
    rounded_box(
        ax,
        3.30,
        4.02,
        2.55,
        1.25,
        "Causal skeleton encoder",
        "8 / 30 / 60 frames\n6-layer Transformer\nconditioned on $h$",
        edge=GREEN,
        face=GREEN_LIGHT,
    )
    rounded_box(
        ax,
        6.40,
        4.02,
        2.30,
        1.25,
        "Future decoder",
        "15 time queries\n2 decoder layers",
        edge=GREEN,
        face=GREEN_LIGHT,
    )
    rounded_box(
        ax,
        9.25,
        4.02,
        2.60,
        1.25,
        "Structured forecast",
        "133$\\times$2 offsets\n10 part + 1 root hazards",
        edge=GREEN,
        face=GREEN_LIGHT,
    )
    rounded_box(
        ax,
        6.40,
        6.06,
        2.30,
        1.00,
        "Geometric router",
        "past-only tube selection\n" + r"$\alpha\,\sigma(g_r(d))$",
        edge=PURPLE,
        face=PURPLE_LIGHT,
    )
    rounded_box(
        ax,
        9.25,
        6.06,
        2.60,
        1.00,
        "Shared tube encoder",
        "shared X3D-S\nbody + interaction tubes",
        edge=BLUE,
        face=BLUE_LIGHT,
    )
    rounded_box(
        ax,
        12.50,
        4.72,
        2.55,
        1.55,
        "Conservative fusion",
        "$f_{base}$ + gated $r(d)$\n"
        + r"semantic gate $\alpha\,\sigma(g_s(d))$"
        + "\nzero-init residual",
        edge=PURPLE,
        face=PURPLE_LIGHT,
        body_size=7.0,
    )
    rounded_box(
        ax,
        15.50,
        4.72,
        1.18,
        1.55,
        "Class ranking",
        "cosine vs 67\nfixed 768-D text\nprototypes",
        edge=RED,
        face=RED_LIGHT,
        title_size=7.0,
        body_size=6.6,
    )

    # Core inference arrows.
    arrow(ax, (2.76, 6.57), (3.30, 6.57), color=BLUE)
    arrow(ax, (2.76, 4.58), (3.30, 4.58), color=GREEN)
    arrow(ax, (2.76, 2.95), (3.85, 4.02), color=PURPLE, connectionstyle="arc3,rad=-0.18")
    arrow(ax, (5.85, 4.64), (6.40, 4.64), color=GREEN)
    arrow(ax, (8.70, 4.64), (9.25, 4.64), color=GREEN)
    arrow(ax, (8.70, 6.57), (9.25, 6.57), color=PURPLE)
    arrow(ax, (10.30, 5.27), (7.55, 6.06), color=PURPLE, connectionstyle="arc3,rad=0.15")
    arrow(ax, (5.85, 6.64), (12.50, 5.95), color=BLUE, connectionstyle="arc3,rad=0.18")
    arrow(ax, (11.85, 6.57), (12.50, 5.86), color=BLUE, connectionstyle="arc3,rad=-0.12")
    arrow(ax, (11.85, 4.64), (12.50, 5.12), color=PURPLE)
    arrow(ax, (15.05, 5.49), (15.50, 5.49), color=RED)

    # Past video also supplies the content cropped by the router.
    arrow(
        ax,
        (1.55, 7.09),
        (7.55, 7.08),
        color=BLUE,
        connectionstyle="arc3,rad=-0.16",
        linestyle="-",
        linewidth=1.1,
    )
    ax.text(6.20, 7.43, "tube crops use past RGB only", color=BLUE, fontsize=6.8, ha="center")

    # Action loss sees the forward forecast but cannot redefine its forecast heads.
    ax.plot([12.12, 12.12], [4.22, 4.98], color=ORANGE, linewidth=2.0, zorder=4)
    ax.text(
        12.08,
        3.82,
        "action-gradient stop\nat offset/hazard outputs",
        color=ORANGE,
        fontsize=6.8,
        ha="center",
        va="top",
    )

    # Training-only target path.
    rounded_box(
        ax,
        3.30,
        0.25,
        4.10,
        0.90,
        "Future RTMW pseudo-teacher",
        "15 fixed samples in $[s-0.5,\\,s+1.0]$\nmasked and censored",
        edge=ORANGE,
        face=ORANGE_LIGHT,
        title_size=7.6,
        body_size=6.5,
    )
    rounded_box(
        ax,
        8.00,
        0.25,
        4.45,
        0.90,
        "Direct pseudo-target objectives",
        "part-balanced trajectory Smooth L1\n+ censored hazard BCE",
        edge=ORANGE,
        face=ORANGE_LIGHT,
        title_size=7.6,
        body_size=6.5,
    )
    ax.text(
        14.58,
        0.70,
        "never an\ninference input",
        ha="center",
        va="center",
        fontsize=7.1,
        fontweight="bold",
        color=ORANGE,
    )
    arrow(ax, (7.40, 0.70), (8.00, 0.70), color=ORANGE, linestyle="--")
    arrow(
        ax,
        (10.20, 1.05),
        (10.55, 4.02),
        color=ORANGE,
        linestyle="--",
        connectionstyle="arc3,rad=-0.16",
    )

    ax.text(
        16.52,
        7.53,
        "solid: inference computation\ndashed: supervision only",
        ha="right",
        va="top",
        fontsize=6.6,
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
            "Static E8 vs Full E4\neight cumulative stages each\nFull E1 same-checkpoint alpha toggle",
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
