"""Compare published and locally trained drafters at their measured widths."""
import csv
import math
from pathlib import Path

import matplotlib
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from matplotlib.path import Path as MarkerPath

SOURCE = Path(__file__).with_name("training-curves.csv")
INFERENCE = Path(__file__).with_name("inference.csv")
INK = "#172943"
DOWN = MarkerPath([(-1, 0), (1, 0), (0, -1.3), (-1, 0)])
UP = MarkerPath([(-1, 0), (1, 0), (0, 1.3), (-1, 0)])
SERIES = {4: ("#536D84", DOWN), 5: ("#1E4DAE", "o"), 7: ("#C6541C", UP)}
DASH = (0, (3.3, 2.2))


def load_points():
    points = {}
    with SOURCE.open(newline="") as stream:
        for row in csv.DictReader(stream):
            width = int(row["trained_width"])
            length = width + int(row["extra"])
            key = row["family"], width, length
            assert row["step"] == "26160" and length == int(row["physical_width"])
            assert key not in points
            points[key] = float(row["tau_round"]), float(row["gain_vs_b7_pct"])
    assert len(points) == 36
    for (family, width, length), (value, percent) in points.items():
        native = points[family, 7, 7][0]
        assert math.isclose(100 * (value / native - 1), percent, abs_tol=1e-9)
    return points


def draw_panel(axis, family, points):
    axis.set(xlim=(3.7, 12.3), ylim=(2.97, 4.20), xticks=range(4, 13),
             yticks=[3.0, 3.2, 3.4, 3.6, 3.8, 4.0, 4.2])
    axis.spines[["right", "top"]].set_visible(False)
    axis.tick_params(length=2.2, width=0.55, pad=2, color="#94A5BB")
    axis.set_axisbelow(True)
    axis.grid(axis="y", color="#DFE5EE", lw=0.48)
    axis.axvspan(6.72, 7.28, color="#E8F0FF", lw=0, zorder=0)
    axis.get_xticklabels()[3].set(fontweight="bold", color=SERIES[5][0])
    axis.set_title(family, fontsize=9, weight="bold", pad=2, color=INK)
    axis.tick_params(labelsize=8)
    family = family.lower()
    axis.axhline(points[family, 7, 7][0], color=SERIES[7][0], ls=DASH, lw=0.95)
    for width, (color, marker) in SERIES.items():
        lengths = range(width, width + 6)
        values = [points[family, width, length][0] for length in lengths]
        scale = 0.79
        axis.plot(lengths, values, color=color, lw=1.35 if width == 5 else 1.08,
                  marker=marker, ms=scale * (3.3 if width == 5 else 6.4), mfc="white",
                  mew=0.9, zorder=3, solid_capstyle="round")
    for width in (7, 4, 5):
        color, marker = SERIES[width]
        value, percent = points[family, width, 7]
        axis.plot(7, value, marker=marker, ms=scale * (8 if width != 5 else 4.1),
                  mfc=color, mec="white", mew=0.5, zorder=4)
        if width == 7:
            continue
        label = f"{width}+{7-width}  {percent:+.2f}%".replace("-", "−")
        if width == 5:
            location = (0.05, 0.855 if family == "dspark" else 0.635)
        else:
            location = (0.50, 0.356 if family == "dspark" else 0.095)
        axis.annotate(label, (7, value), xytext=location, textcoords="axes fraction",
                      ha="left", va="center", fontsize=8.1,
                      color=color, weight="bold" if width == 5 else "normal",
                      bbox=dict(fc="white", ec="none", pad=0.55), zorder=2.9,
                      arrowprops=dict(arrowstyle="-|>" if width == 5 else "-", lw=0.68,
                                      color=color, mutation_scale=5.8,
                                      relpos=(0.35, 0) if width == 5 else (0.12, 1),
                                      shrinkA=1, shrinkB=scale * (1.65 if width == 5 else 4.2)))


@matplotlib.rc_context({
    "font.family": "Liberation Serif", "font.size": 8.5, "pdf.fonttype": 42,
    "text.color": INK, "xtick.color": INK, "ytick.color": INK,
    "axes.labelcolor": INK, "axes.edgecolor": "#ACBBD0", "axes.linewidth": 0.6,
})
def width_figures():
    inference = Figure(figsize=(230 / 72, 128 / 72))
    axis = inference.add_axes((0.122, 0.195, 0.853, 0.65))
    axis.spines[["right", "top"]].set_visible(False)
    axis.set(xlim=(-0.2, 7.2), ylim=(-0.33, 8.35), xticks=range(8), yticks=range(0, 9, 2))
    axis.tick_params(length=2.2, width=0.55, pad=2, color="#94A5BB", labelsize=8)
    axis.set_axisbelow(True)
    axis.grid(axis="y", color="#DFE5EE", lw=0.48)
    axis.set_ylabel("Acceptance length gain (%)", fontsize=8.5)
    with INFERENCE.open(newline="") as stream:
        source = list(csv.DictReader(stream))
    colors = {"spark": "#234F9F", "b7": "#6598D4"}
    for model in ("spark-4b", "spark-8b", "b7-4b", "b7-8b"):
        rows = [row for row in source if row["model"] == model]
        assert [int(row["extra"]) for row in rows] == list(range(8))
        family, size = model.split("-")
        axis.plot(range(8), [float(row["gain"]) for row in rows], color=colors[family],
                  lw=1.4, ls="-" if size == "4b" else "--", marker="o" if size == "8b" else None,
                  ms=3.3, mfc="white", markevery=[5, 7])
    keys = [Line2D([], [], color=color, lw=1.4) for color in colors.values()]
    keys += [Line2D([], [], color=INK, lw=1.25, ls=style) for style in ("-", "--")]
    axis.legend(keys, ["DSpark", "DFlash", "4B", "8B"], frameon=False, loc="lower center",
                bbox_to_anchor=(0.47, 1.045), ncol=4, fontsize=8.2, borderaxespad=0,
                handlelength=1.55, handletextpad=0.5, columnspacing=1.1)
    inference.text(0.55, 0.019, "Extension size", ha="center", fontsize=9)
    points = load_points()
    training = Figure(figsize=(230 / 72, 145 / 72))
    for left, family in ((0.132, "DSpark"), (0.578, "DFlash")):
        panel = training.add_axes((left, 0.17, 0.402, 0.625))
        draw_panel(panel, family, points)
        if family == "DSpark":
            panel.set_ylabel("Acceptance length", fontsize=8.5, labelpad=2)
        else:
            panel.tick_params(labelleft=False)
    handles = [Line2D([], [], color=color, marker=marker, mfc="white", ms=3.5 if width == 5 else 6.4,
                      lw=1.4, label=f"b{width}") for width, (color, marker) in SERIES.items()]
    handles.append(Line2D([], [], color=SERIES[7][0], ls=DASH, lw=1, label="b7 native (7+0)"))
    training.legend(handles=handles, loc="center", bbox_to_anchor=(0.52, 0.947),
                    ncol=4, frameon=False, fontsize=8.4, handlelength=1.6,
                    handletextpad=0.45, columnspacing=1.1)
    training.text(0.552, 0.018, "Draft length", ha="center", fontsize=9)
    return {"inference-widths": inference, "draft-widths": training}
