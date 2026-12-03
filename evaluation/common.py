"""Shared helpers for the two unified evaluation scripts (paths, plot style, tables)."""
import os
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = Path(os.environ.get("TRACK1_DATA", os.environ.get("DATA_DIR", ROOT / "data")))
RESULTS = ROOT / "results"
RESULTS.mkdir(exist_ok=True)

# one colour per method, the same in every figure (generative models keep
# their colour on both datasets). Order checked for colour-blind separation.
COLORS = {
    "mean": "#257de0", "mean fill": "#257de0",
    "knn": "#f47230", "opencv": "#f47230",
    "interp": "#00b894",
    "vae": "#ee7fac",
    "gan": "#008a17",
    "diffusion": "#6a4ce2",
}
LABELS = {
    "mean": "Mean", "mean fill": "Mean fill", "knn": "KNN", "interp": "Interpolation",
    "opencv": "OpenCV inpaint", "vae": "VAE", "gan": "GAN", "diffusion": "Diffusion",
}
INK, MUTED, GRID = "#191919", "#666666", "#e6e6e6"


def style():
    plt.rcParams.update({
        "figure.facecolor": "white", "axes.facecolor": "white", "savefig.facecolor": "white",
        "font.size": 10, "axes.titlesize": 11, "axes.titleweight": "bold", "axes.titlelocation": "left",
        "axes.edgecolor": MUTED, "axes.labelcolor": INK, "text.color": INK,
        "xtick.color": MUTED, "ytick.color": MUTED, "axes.linewidth": 0.8,
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8, "axes.axisbelow": True,
        "lines.linewidth": 2, "legend.frameon": False,
    })


def md_table(df, fmt="{:.3f}"):
    """DataFrame -> GitHub markdown table (numbers formatted, NaN -> n/a)."""
    def cell(v):
        if isinstance(v, str):
            return v
        return "n/a" if pd.isna(v) else fmt.format(v)
    head = "| " + " | ".join([df.index.name or ""] + [str(c) for c in df.columns]) + " |"
    sep = "|" + "---|" * (len(df.columns) + 1)
    rows = ["| " + " | ".join([str(i)] + [cell(v) for v in r]) + " |" for i, r in zip(df.index, df.values)]
    return "\n".join([head, sep] + rows)
