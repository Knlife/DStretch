"""Four measured attention layouts at each extension size."""

import csv
from pathlib import Path

from matplotlib.figure import Figure
from matplotlib.lines import Line2D


CODE = Path(__file__).resolve().parent
INK = "#17283F"
MODELS = {"spark-4b": ("DSpark", "4B"), "spark-8b": ("DSpark", "8B"),
          "b7-4b": ("DFlash", "4B"), "b7-8b": ("DFlash", "8B")}


def layouts():
    with (CODE / "mask-sweep.csv").open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    styles = {
        "plain": ("Bidirectional Block", dict(color="#AD592B", lw=1.2, ls=(0, (3.4, 1.65)))),
        "chain": ("Bidirectional Extension", dict(color="#237D74", lw=1, ls=(0, (2.5, 1.8)),
                                                   marker="o", ms=2.7, mew=0.8, mfc="white")),
        "causal": ("Causal Extension (DStretch)", dict(color="#234F9F", lw=1.45)),
        "fullcausal": ("Causal Block", dict(color="#57687D", lw=1.1, ls=":", marker="D", ms=2.9,
                                             mew=0.85, mfc="white")),
    }
    sizes = range(8)
    values = {(row["model"], row["layout"], int(row["extra"])): float(row["tau_round"])
              for row in rows}
    expected = {(model, mask, size) for model in MODELS for mask in styles for size in sizes}
    if values.keys() != expected or len(rows) != len(expected):
        raise ValueError("Expected one measurement per model, mask and extension size (128 rows)")

    figure = Figure(figsize=(477 / 72, 137 / 72))
    for index, (model, (family, target)) in enumerate(MODELS.items()):
        left = (32, 141, 262, 371)[index]
        limits = (3.23, 4.27) if family == "DSpark" else (2.19, 3.82)
        ticks = (3.3, 3.5, 3.7, 3.9, 4.1) if family == "DSpark" else (2.3, 2.6, 2.9, 3.2, 3.5)
        axes = figure.add_axes((left / 477, 25 / 137, 98 / 477, 83 / 137))
        axes.spines[:].set_visible(False)
        axes.set_axisbelow(True)
        axes.grid(axis="y", color="#DCE3EA", linewidth=0.55)
        axes.set(xticks=sizes, yticks=ticks, xlim=(-0.32, 7.32), ylim=limits)
        axes.tick_params(length=0, labelsize=8.5, labelleft=index % 2 == 0, pad=2.5)
        axes.set_title(f"{family} {target}", fontsize=9.2, weight="bold", pad=2)
        if index == 0:
            axes.set_ylabel("Acceptance length", fontsize=9.2, labelpad=4)
        for mask in ("fullcausal", "plain", "causal", "chain"):
            curve = [values[model, mask, size] for size in sizes]
            if not all(limits[0] < value < limits[1] for value in curve):
                raise ValueError(f"Check y limits for {model} {mask}")
            style = styles[mask][1]
            axes.plot(sizes, curve, **style)
            if mask == "plain":
                axes.plot(0, curve[0], "o", color=INK, ms=3.3, mec="white", mew=0.5, zorder=6)
            if mask in ("causal", "chain"):
                above = mask == "causal"
                axes.annotate(f"{curve[-1]:.3f}", (7, curve[-1]), xytext=(2, 3 if above else -3),
                              textcoords="offset points", ha="right", va="bottom" if above else "top",
                              color=style["color"], fontsize=8.2, weight="bold",
                              bbox=dict(facecolor="white", edgecolor="none", pad=0.25))
    figure.legend([Line2D([], [], **style) for label, style in styles.values()],
                  [label for label, style in styles.values()], ncol=4, loc="center",
                  bbox_to_anchor=(0.508, 0.951), columnspacing=1.55, handlelength=1.95,
                  fontsize=8.5, frameon=False, handletextpad=0.45)
    figure.text(0.525, 0.022, "Extension size", fontsize=9.2, ha="center")
    return figure
