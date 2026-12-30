import csv
import math
from pathlib import Path

import matplotlib as mpl
from matplotlib.figure import Figure
from matplotlib.lines import Line2D


SOURCE = Path(__file__).resolve().parent
WIDTH = 477
PANEL_WIDTH = 102
ROW_HEIGHT = 16
RULE_HEIGHT = 14.5
TAU_CENTER = 6.5
INK = "#17283F"
GRID = "#D7E0EC"
MODELS = {
    "spark-4b": "DSpark 4B",
    "spark-8b": "DSpark 8B",
    "b7-4b": "DFlash 4B",
    "b7-8b": "DFlash 8B",
}
POSITIONS = range(8, 15)
SERIES = {
    "e7_d2": ("Copy slot 7", dict(color="#234F9F", linewidth=1.3, zorder=3)),
    "init_copy6": ("Copy slot 6", dict(color="#278477", linewidth=1.2)),
    "init_mask": ("Mask embedding", dict(color="#AD592B", linewidth=1.2)),
}


def read_data():
    with (SOURCE / "positions.csv").open(newline="") as stream:
        positions = list(csv.DictReader(stream))
    with (SOURCE / "initialization.csv").open(newline="") as stream:
        lengths = list(csv.DictReader(stream))

    pairs = {(model, arm) for model in MODELS for arm in SERIES}
    tau = {(row["model"], row["arm"]): float(row["tau_round"]) for row in lengths}
    if len(lengths) != len(pairs) or tau.keys() != pairs:
        raise ValueError("Expected one acceptance length per model and initialization")

    accuracy = {}
    common_starts = {}
    for row in positions:
        model = row["model"]
        key = model, row["arm"], int(row["position"])
        starts, correct = int(row["starts"]), int(row["correct"])
        if starts <= 0 or starts != common_starts.setdefault(model, starts):
            raise ValueError(f"Inconsistent shared starts for {model}")
        rate = 100 * correct / starts
        if not 0 <= correct <= starts or not math.isclose(rate, float(row["accuracy_pct"])):
            raise ValueError(f"Invalid token accuracy at {key}")
        accuracy[key] = rate
    expected = {(model, arm, position) for model, arm in pairs for position in POSITIONS}
    if len(positions) != len(expected) or accuracy.keys() != expected:
        raise ValueError("Expected each model and initialization once at each position from 8 to 14")
    return accuracy, tau


def position_panels(series, rates, labels, ylabel, metric, limits, ticks, *, baseline=False):
    scale = ROW_HEIGHT / ticks.step
    lower_margin = (ticks[0] - limits[0]) * scale
    bottom = RULE_HEIGHT + ROW_HEIGHT - lower_margin
    panel_height = (limits[1] - limits[0]) * scale
    height = bottom + panel_height + (30 if len(series) > 1 else 13)
    tick_pad = 4.25 - lower_margin
    figure = Figure(figsize=(WIDTH / 72, height / 72), facecolor="white")
    for index, (model, title) in enumerate(MODELS.items()):
        left = 36 + index * (PANEL_WIDTH + 10)
        panel = figure.add_axes((left / WIDTH, bottom / height, PANEL_WIDTH / WIDTH, panel_height / height))
        panel.set(xlim=(7.8, 14.2), ylim=limits, xticks=POSITIONS, yticks=ticks)
        panel.set_title(title, fontsize=9, weight="bold", pad=2)
        panel.tick_params(length=0, pad=3, labelsize=8.5, labelleft=index == 0)
        panel.tick_params(axis="x", pad=tick_pad)
        panel.spines[:].set_visible(False)
        panel.set_axisbelow(True)
        panel.grid(axis="y", color=GRID, linewidth=0.55)
        if baseline:
            panel.axhline(0, color="#68788B", lw=0.9, ls=(0, (3.3, 2)))
        if index == 0:
            panel.set_ylabel(ylabel, fontsize=9, labelpad=5)

        figure.add_artist(Line2D([left / WIDTH, (left + PANEL_WIDTH) / WIDTH],
                                 [RULE_HEIGHT / height] * 2, color=GRID, linewidth=0.55))
        for column, (arm, (label, style)) in enumerate(series.items()):
            values = [rates[model, arm, position] for position in POSITIONS]
            assert limits[0] <= min(values) <= max(values) <= limits[1]
            panel.plot(POSITIONS, values, label=label if index == 0 else None, marker="o",
                       markersize=2.9, markerfacecolor="white", markeredgewidth=0.9,
                       clip_on=False, **style)
            center = left + (column + 0.5) * PANEL_WIDTH / len(series)
            figure.text(center / WIDTH, TAU_CENTER / height, labels[model, arm],
                        ha="center", va="center", fontsize=9, color=style["color"], weight="bold")

    if len(series) > 1:
        figure.legend(loc="center", ncol=len(series),
                      bbox_to_anchor=(0.5, (height - 7) / height), frameon=False, fontsize=9,
                      columnspacing=2, handlelength=2, handletextpad=0.55)
    figure.text(33 / WIDTH, (bottom - tick_pad) / height, "Position",
                ha="right", va="top", fontsize=8.5)
    figure.text(33 / WIDTH, TAU_CENTER / height, metric, ha="right", va="center", fontsize=9)
    return figure


def draw():
    accuracy, tau = read_data()
    labels = {key: f"{value:.3f}" for key, value in tau.items()}
    return position_panels(SERIES, accuracy, labels, "Token accuracy (%)", r"$\tau$",
                           (0, 88), range(0, 81, 20))


if __name__ == "__main__":
    output = SOURCE.parent / "figure"
    output.mkdir(exist_ok=True)
    with mpl.rc_context({"font.family": "Liberation Serif", "pdf.fonttype": 42, "mathtext.fontset": "stix",
                         "text.color": INK, "axes.labelcolor": INK,
                         "xtick.color": INK, "ytick.color": INK}):
        draw().savefig(output / "extension-positions.pdf",
                       metadata={"CreationDate": None, "ModDate": None})
