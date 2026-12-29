"""One look for every figure in this repository.

Colour carries identity in a fixed order (never cycled), grids stay recessive and
text always wears ink rather than the colour of its series.
"""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING

import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap

if TYPE_CHECKING:
    from matplotlib.axes import Axes
    from matplotlib.figure import Figure

SURFACE, INK, MUTED, GRID, AXIS = "#ffffff", "#191919", "#666666", "#e7e7e7", "#c2c2c2"

# Categorical slots, in order. Use at most three in scatter plots and small multiples.
SERIES = ("#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647")
BLUE, ORANGE, AQUA, YELLOW, MAGENTA, GREEN, VIOLET, RED = SERIES

SEQUENTIAL = LinearSegmentedColormap.from_list(
    "sequential", ["#ffffff", "#cce3fd", "#84b9f3", "#338ced", "#1b64be", "#0e3d7e"]
)
DIVERGING = LinearSegmentedColormap.from_list(
    "diverging", ["#0e3d7e", "#338ced", "#efefef", "#ec4647", "#8c1f20"]
)


def use() -> None:
    """Install the style globally. Call once before creating figures."""
    mpl.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Inter", "Helvetica Neue", "Arial", "DejaVu Sans"],
            "font.size": 10.5,
            "figure.facecolor": SURFACE,
            "figure.dpi": 110,
            "savefig.facecolor": SURFACE,
            "axes.facecolor": SURFACE,
            "axes.edgecolor": AXIS,
            "axes.linewidth": 1.0,
            "axes.labelcolor": MUTED,
            "axes.titlecolor": INK,
            "axes.titlesize": 12.5,
            "axes.titleweight": "semibold",
            "axes.titlelocation": "left",
            "axes.titlepad": 12,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.spines.left": False,
            "axes.grid": True,
            "axes.grid.axis": "y",
            "axes.axisbelow": True,
            "axes.prop_cycle": mpl.cycler(color=SERIES),
            "grid.color": GRID,
            "grid.linewidth": 1.0,
            "xtick.color": AXIS,
            "ytick.color": AXIS,
            "xtick.labelcolor": MUTED,
            "ytick.labelcolor": MUTED,
            "ytick.major.size": 0,
            "xtick.major.size": 4,
            "lines.linewidth": 2.0,
            "lines.solid_capstyle": "round",
            "lines.solid_joinstyle": "round",
            "lines.markersize": 7,
            "patch.linewidth": 0,
            "legend.frameon": False,
            "legend.labelcolor": MUTED,
            "legend.fontsize": 10,
        }
    )


def reference_line(ax: Axes, value: float, label: str, *, axis: str = "y") -> None:
    """Draw a dashed limit or target that names itself."""
    style = {"color": MUTED, "linewidth": 1.5, "linestyle": (0, (6, 4)), "zorder": 1.5}
    if axis == "y":
        ax.axhline(value, **style)
        ax.annotate(
            label,
            (1.0, value),
            xycoords=("axes fraction", "data"),
            xytext=(0, 5),
            textcoords="offset points",
            ha="right",
            va="bottom",
            color=MUTED,
            fontsize=9.5,
        )
    else:
        ax.axvline(value, **style)
        ax.annotate(
            label,
            (value, 1.0),
            xycoords=("data", "axes fraction"),
            xytext=(6, -4),
            textcoords="offset points",
            ha="left",
            va="top",
            color=MUTED,
            fontsize=9.5,
        )


def end_label(ax: Axes, x: float, y: float, text: str, *, dy: float = 0) -> None:
    """Name a line at its last point, in ink."""
    ax.annotate(
        text,
        (x, y),
        xytext=(8, dy),
        textcoords="offset points",
        va="center",
        color=INK,
        fontsize=10,
    )


def save(fig: Figure, path: str | Path, *, dpi: int = 200) -> Path:
    """Write a PNG with consistent padding and close the figure."""
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=dpi, bbox_inches="tight", pad_inches=0.25)
    plt.close(fig)
    return out
