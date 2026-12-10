"""Shared helpers for experiment scripts: output paths, JSON, and plot style."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
RESULTS = ROOT / "results"
FIGURES = ROOT / "figures"

# Categorical colors in a fixed order (validated for color-vision deficiency on
# white). Each series also gets its own marker and dash so the figures survive
# grayscale printing.
COLORS = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2"]
MARKERS = ["o", "s", "^", "D", "v", "P", "X"]
DASHES = ["-", "--", "-.", ":", (0, (5, 1)), (0, (3, 1, 1, 1)), (0, (1, 1))]
INK, MUTED = "#191919", "#666666"


def style():
    """Apply the shared matplotlib style."""
    plt.rcParams.update({
        "figure.dpi": 150, "savefig.bbox": "tight", "font.size": 9,
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.edgecolor": MUTED, "axes.labelcolor": INK, "text.color": INK,
        "xtick.color": MUTED, "ytick.color": MUTED,
        "axes.grid": True, "grid.color": "#e6e6e6", "grid.linewidth": 0.6,
        "lines.linewidth": 1.6, "lines.markersize": 4.5, "legend.frameon": False,
        "axes.titlesize": 9.5, "axes.titleweight": "bold",
    })


def series(i: int) -> dict:
    """Line style keyword arguments for the i-th series."""
    return dict(color=COLORS[i % len(COLORS)], marker=MARKERS[i % len(MARKERS)], linestyle=DASHES[i % len(DASHES)])


def mean_se(x) -> tuple[float, float]:
    """Mean and standard error of a 1-D sample."""
    x = np.asarray(x, dtype=float)
    return float(x.mean()), float(x.std(ddof=1) / np.sqrt(len(x))) if len(x) > 1 else 0.0


def combined(row: dict, price: float) -> tuple[float, float]:
    """regret + price * payment for one result row, with its standard error."""
    var = row["regret_se"] ** 2 + price**2 * row["payment_se"] ** 2 + 2 * price * row["regret_payment_cov"]
    return row["regret"] + price * row["payment"], float(np.sqrt(max(var, 0.0)))


def prop_se(k: float, n: int) -> float:
    """Standard error of a proportion k (a fraction) estimated from n trials."""
    return float(np.sqrt(max(k * (1 - k), 0.0) / n))


def save_json(name: str, payload: dict) -> Path:
    """Write payload to results/<name>.json, converting numpy types."""
    RESULTS.mkdir(exist_ok=True)

    def conv(o):
        """Turn numpy scalars and arrays into plain Python values."""
        if isinstance(o, np.ndarray):
            return o.tolist()
        if isinstance(o, (np.floating, np.integer, np.bool_)):
            return o.item()
        raise TypeError(type(o))

    path = RESULTS / f"{name}.json"
    path.write_text(json.dumps(payload, indent=1, default=conv))
    return path


def save_fig(fig, name: str) -> Path:
    """Save a figure as PDF (for the paper) and PNG (for quick viewing)."""
    FIGURES.mkdir(exist_ok=True)
    fig.savefig(FIGURES / f"{name}.pdf")
    fig.savefig(FIGURES / f"{name}.png", dpi=170)
    plt.close(fig)
    return FIGURES / f"{name}.png"
