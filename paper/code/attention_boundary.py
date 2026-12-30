"""Render the attention boundary sweep."""

import csv
from pathlib import Path

import matplotlib as mpl
from matplotlib.figure import Figure
from matplotlib.ticker import MaxNLocator


CODE = Path(__file__).resolve().parent
INK = "#17283F"
BLUE = "#234F9F"
RUST = "#AD592B"


def records(name):
    with (CODE / name).open(newline="") as stream:
        return list(csv.DictReader(stream))


def style(axes):
    axes.spines[:].set_visible(False)
    axes.set_axisbelow(True)
    axes.grid(axis="y", color="#DCE3EA", lw=0.55)
    axes.tick_params(length=0, labelsize=8.5, pad=2.5)


def boundary():
    models = {"dspark-8b": "DSpark", "b7-8b": "DFlash"}
    spans = range(1, 15)
    rounds = {}
    for row in records("attention-boundary.csv"):
        model, span = row["model"], int(row["boundary"])
        count = int(row["rounds"])
        if int(row["width"]) != 14 or int(row["native"]) != 7 or count <= 0:
            raise ValueError(f"Invalid sweep measurement for {model} at {span}")
        if (model, span) in rounds:
            raise ValueError(f"Duplicate measurement for {model} at {span}")
        rounds[model, span] = count
    if rounds.keys() != {(model, span) for model in models for span in spans}:
        raise ValueError("Expected DSpark and DFlash at every span from 1 to 14")

    figure = Figure(figsize=(3.3, 1.7))
    axes = figure.add_axes((0.16, 0.21, 0.82, 0.74))
    style(axes)
    low, high = min(rounds.values()), max(rounds.values())
    scale = max(high - low, 1)
    axes.yaxis.set_major_locator(MaxNLocator(5, integer=True, steps=[1, 2, 5, 10]))
    axes.set(xlim=(0.55, 14.45), xticks=[1, 3, 5, 6, 7, 9, 11, 14],
             ylim=(low - 0.21 * scale, high + 0.065 * scale),
             xlabel="Initial bidirectional span $b$", ylabel="Total verification rounds ↓")
    axes.axvline(7, color="#9BAABD", lw=0.75, ls=(0, (3, 2)), zorder=1)
    axes.text(7, 0.99, "Native ($H=7$)", transform=axes.get_xaxis_transform(),
              ha="center", va="top", fontsize=8.5, color=INK, backgroundcolor="white")
    for model, color, marker, line in (("dspark-8b", BLUE, "o", "-"),
                                       ("b7-8b", RUST, "s", (0, (3.7, 1.5)))):
        curve = [rounds[model, span] for span in spans]
        symbols = (dict(ms=2.6, mew=0, zorder=3) if marker == "o"
                   else dict(ms=3.1, mew=0.75, mfc="none"))
        axes.plot(spans, curve, color=color, lw=1.15, ls=line, marker=marker,
                  label=models[model], **symbols)
        best = min(curve)
        minima = [span for span in spans if rounds[model, span] == best]
        axes.plot(minima, [best] * len(minima), ls="none", marker=marker, ms=5.4,
                  color=color, mec="white", mew=0.7, zorder=4)
        above = model == "b7-8b"
        axes.annotate(f"{best:,}", (minima[0], best), xytext=(0, 6 if above else -5),
                      textcoords="offset points", ha="center", va="bottom" if above else "top",
                      color=color, fontsize=8.5, weight="bold", bbox={"fc": "white", "ec": "none", "pad": 0.5})
    axes.legend(loc="upper right", handlelength=2.3, labelspacing=0.4, borderaxespad=0.4)
    return figure


if __name__ == "__main__":
    output = CODE.parent / "figure"
    output.mkdir(exist_ok=True)
    with mpl.rc_context({"font.family": "Liberation Serif", "mathtext.fontset": "stix",
                         "pdf.fonttype": 42, "text.color": INK, "axes.labelcolor": INK,
                         "axes.labelsize": 9, "axes.labelpad": 3, "xtick.color": INK,
                         "ytick.color": INK, "legend.fontsize": 8.5, "legend.frameon": False,
                         "legend.handletextpad": 0.45, "legend.borderpad": 0}):
        boundary().savefig(output / "attention-boundary.pdf", metadata={"CreationDate": None, "ModDate": None})
