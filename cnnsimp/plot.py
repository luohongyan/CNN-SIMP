"""Render one or more saved design grids without rerunning optimization."""

import argparse
import json
from pathlib import Path

import numpy as np


def read_run(directory):
    """Read numeric data only. Stored axes are (surface coordinate, height or polar angle)."""
    report = json.loads((directory / "metrics.json").read_text(encoding="utf-8"))
    with np.load(directory / "result.npz", allow_pickle=False) as arrays:
        rho, binary = arrays["density"], arrays["binary"]
        mask = arrays["allowed"].astype(bool) if "allowed" in arrays else np.ones_like(rho, bool)
    if rho.ndim != 2 or rho.shape != binary.shape or mask.shape != rho.shape:
        raise ValueError(f"Inconsistent design grids in {directory}")
    if not np.isfinite(rho).all() or not np.isin(binary, [0, 1]).all():
        raise ValueError(f"Invalid density or binary values in {directory}")
    if "settings" in report:
        settings = report["settings"]
        title = f"{settings['scale'].capitalize()} cylinder · {settings['axis']} gradient"
    elif "target" in report:
        labels = {"x2_minus_y2": "x² − y²", "2z2_minus_x2_minus_y2": "2z² − x² − y²"}
        title = "Perforated cylinder · " + labels.get(report["target"], report["target"])
    else:
        title = "Bilateral coil · quarter cup"
    return title, [np.ma.array(a.T, mask=~mask.T) for a in (rho, binary)]


def render(directories, destination):
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.colors import LinearSegmentedColormap
    from matplotlib.figure import Figure

    runs = [read_run(d) for d in directories]
    colors = LinearSegmentedColormap.from_list("copper", ["#f7f9fc", "#ebbb79", "#a34415"])
    colors.set_bad("#a5b2bf")
    width = max(5.8, 3.8 * len(runs) + 1.4)
    fig = Figure(figsize=(width, 5.8), layout="constrained")
    FigureCanvasAgg(fig)
    axes = fig.subplots(2, len(runs), squeeze=False)
    for column, (title, grids) in enumerate(runs):
        for row, grid in enumerate(grids):
            ax = axes[row, column]
            im = ax.imshow(grid, cmap=colors, origin="lower", interpolation="nearest", vmin=0, vmax=1)
            ax.set_xticks([])
            ax.set_yticks([])
            for spine in ax.spines.values():
                spine.set_color("#becbd6")
            if row == 0:
                ax.set_title(title, color="#17344c", pad=10, fontsize=12)
            if column == 0:
                ax.set_ylabel(("Density", "Binary layout")[row], color="#17344c", labelpad=10)
    bar = fig.colorbar(im, ax=axes.ravel().tolist(), location="bottom", shrink=0.64,
                       aspect=40, pad=0.03, ticks=[0, 0.5, 1])
    bar.outline.set_visible(False)
    bar.ax.set_xticklabels(["Insulator (0)", "0.5", "Copper (1)"])
    destination.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(destination, dpi=180, bbox_inches="tight", pad_inches=0.15)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs", nargs="+", type=Path, help="Directories containing result.npz and metrics.json")
    parser.add_argument("--out", type=Path, help="PNG filename, default layout.png in the first result directory")
    args = parser.parse_args()
    out = args.out or args.runs[0] / "layout.png"
    if out.suffix.lower() != ".png":
        parser.error("--out must be a .png filename")
    render(args.runs, out)
    print(out)


if __name__ == "__main__":
    main()
