"""Position-wise, fixed-prefix controls and the DSpark readout comparison."""

import csv
import math
from pathlib import Path

import matplotlib as mpl
from matplotlib.figure import Figure

from extension_positions import GRID, INK, POSITIONS, position_panels
from mask_panel import MODELS


CODE = Path(__file__).resolve().parent
CONTEXT = {
    "M4": ("RMS-matched slot 6", dict(color="#278477", lw=1.3)),
    "M6": ("Other context", dict(color="#234F9F", lw=1.3)),
}
PHASE = {"M5": ("Shared RoPE phase", dict(color="#AD592B", lw=1.4))}
ACCESS = {"M7c": ("No native attention", dict(color="#234F9F", lw=1.4))}
DELTA_LABEL = r"$\Delta\tau_{\mathrm{ext}}$"


def read_data():
    with (CODE / "fixed-positions.csv").open(newline="") as stream:
        records = list(csv.DictReader(stream))
    rows = {(row["model"], row["arm"], int(row["position"])): row for row in records}
    expected = {(model, arm, position) for model in MODELS for position in POSITIONS
                for arm in ("M0", "M1", "M2", "M3", "M4", "M5", "M6", "M7c", "C", "D")
                if model.startswith("spark") or arm not in ("C", "D")}
    assert rows.keys() == expected and len(records) == len(rows)
    for (model, arm, position), row in rows.items():
        baseline = rows[model, "M1", position]
        total, correct, reference = (int(row[field]) for field in ("starts", "correct", "baseline"))
        assert row["cohort"] == "complete" and 0 <= int(row["accepted"]) <= correct <= total
        assert 0 <= int(row["baseline_accepted"]) <= reference <= total and total > 0
        assert total == int(rows[model, arm, 8]["starts"])
        if arm == "M6":
            assert row["subset"] == "matched" and total <= int(baseline["starts"])
        else:
            assert row["subset"] == "all" and total == int(baseline["starts"])
            assert reference == int(baseline["correct"])
            assert row["baseline_accepted"] == baseline["accepted"]
        assert math.isclose(100 * correct / total, float(row["accuracy_pct"]))
        assert math.isclose(100 * (correct - reference) / total, float(row["delta_pp"]))
    return rows


def extension_delta(rows, model, arm):
    series = [rows[model, arm, position] for position in POSITIONS]
    total = int(series[0]["starts"])
    for field in ("accepted", "baseline_accepted"):
        counts = [int(row[field]) for row in series]
        assert counts == sorted(counts, reverse=True)
    difference = sum(int(row["accepted"]) - int(row["baseline_accepted"]) for row in series)
    return f"{difference / total:.3f}".replace("-", "−")


def intervention(rows, series, limits=(-80, 5), ticks=range(-80, 1, 20)):
    rates = {key: float(row["delta_pp"]) for key, row in rows.items() if key[1] in series}
    labels = {(model, arm): extension_delta(rows, model, arm) for model in MODELS for arm in series}
    return position_panels(series, rates, labels, r"$\Delta$Accuracy (pp)", DELTA_LABEL,
                           limits, ticks, baseline=True)


def readout(rows):
    width, left, panel_width = 230, 31, 194
    bottom, gap, panel_height = 26, 30, 120
    height = bottom + 2 * panel_height + gap + 46
    center = (left + panel_width / 2) / width
    figure = Figure(figsize=(width / 72, height / 72))
    styles = {"M1": ("Distinct, on", "#234F9F", True), "C": ("Distinct, off", "#234F9F", False),
              "M5": ("Shared, on", "#AD592B", True), "D": ("Shared, off", "#AD592B", False)}
    for index, model in enumerate(("spark-4b", "spark-8b")):
        base = bottom + (1 - index) * (panel_height + gap)
        panel = figure.add_axes((left / width, base / height, panel_width / width, panel_height / height))
        panel.set(xlim=(POSITIONS[0] - 0.2, POSITIONS[-1] + 0.2), xticks=POSITIONS,
                  ylim=(0, 90), yticks=range(0, 81, 20))
        panel.set_title(" ".join(MODELS[model]), fontsize=9, weight="bold", pad=2)
        panel.set_ylabel("Token accuracy (%)", fontsize=9, labelpad=4)
        panel.tick_params(length=0, pad=2.5, labelsize=8.5)
        panel.spines[:].set_visible(False)
        panel.set_axisbelow(True)
        panel.grid(axis="y", color=GRID, lw=0.5)
        for key, (label, color, corrected) in styles.items():
            panel.plot(POSITIONS, [float(rows[model, key, position]["accuracy_pct"]) for position in POSITIONS],
                       color=color, lw=1.3, ls="-" if corrected else "--", label=label, marker="o",
                       markersize=4.5 if corrected else 3.2, markerfacecolor="white" if corrected else color,
                       markeredgecolor=color if corrected else "white", markeredgewidth=0.95 if corrected else 0.35,
                       zorder=2 if corrected else 3, clip_on=False)
    figure.legend(*panel.get_legend_handles_labels(), loc="upper center", bbox_to_anchor=(center, 0.995),
                  ncol=2, handlelength=2.6, labelspacing=0.4, columnspacing=2, fontsize=9)
    figure.text(center, 5 / height, "Token position", ha="center", va="center", fontsize=9)
    return figure


if __name__ == "__main__":
    data = read_data()
    with mpl.rc_context({"font.family": "Liberation Serif", "pdf.fonttype": 42, "mathtext.fontset": "stix",
                         "axes.labelcolor": INK,
                         "text.color": INK, "xtick.color": INK, "ytick.color": INK,
                         "legend.frameon": False, "legend.borderaxespad": 0,
                         "legend.borderpad": 0, "legend.handletextpad": 0.5}):
        figures = {"delay-controls": intervention(data, CONTEXT, (-42.5, 3), range(-40, 1, 10)),
                   "phase-sharing": intervention(data, PHASE), "native-access": intervention(data, ACCESS),
                   "markov-readout": readout(data)}
        for stem, figure in figures.items():
            figure.savefig(CODE.parent / f"figure/{stem}.pdf", metadata={"CreationDate": None, "ModDate": None})
