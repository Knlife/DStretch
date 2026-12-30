"""Full and delayed computation with position-wise extension accuracy."""

import csv
import math
from pathlib import Path

import matplotlib as mpl
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from matplotlib.patches import Polygon, Rectangle


INK = "#17283F"
BLUE = "#234F9F"
NATIVE_FILL = "#D7E0EC"
NATIVE_EDGE = "#7F95B2"
ADDED_FILL = "#427BC6"
NATIVE = 7
ADDED = 7
LAYERS = 5
DELAY = 2
WIDTH, HEIGHT = 477, 151
MODELS = {"spark-4b": "DSpark 4B", "spark-8b": "DSpark 8B",
          "b7-4b": "DFlash 4B", "b7-8b": "DFlash 8B"}


def accuracy(figure, depths):
    with Path(__file__).with_name("delay-accuracy.csv").open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    styles = {
        0: dict(color=INK, lw=1.35),
        1: dict(color="#278477", lw=0.95, ls=(0, (2.4, 1.5))),
        2: dict(color="#427BC6", lw=1.15, marker="o", mfc="white", ms=2.4, mew=0.75),
        3: dict(color="#855A91", lw=1.05, ls=(0, (1, 1.15))),
        4: dict(color="#AD592B", lw=1.2, ls=(0, (3, 1.6))),
    }
    positions = range(NATIVE + 1, NATIVE + ADDED + 1)
    if len(rows) != len(MODELS) * LAYERS * ADDED:
        raise ValueError("Expected the full 7+7 delay group (140 rows)")
    for index, (model, name) in enumerate(MODELS.items()):
        left = 248 + 118 * (index % 2)
        bottom = 83 if index < 2 else 24
        panel = figure.add_axes((left / WIDTH, bottom / HEIGHT, 104 / WIDTH, 37 / HEIGHT))
        panel.set(xlim=(7.85, 14.15), ylim=(-4, 90), xticks=positions, yticks=(0, 40, 80))
        panel.tick_params(length=0, labelsize=8, pad=2, labelleft=index % 2 == 0, labelbottom=index >= 2)
        panel.set_axisbelow(True)
        panel.grid(axis="y", color="#D7E0EC", lw=0.55)
        panel.spines[:].set_visible(False)
        panel.set_title(name, fontsize=9, weight="bold", pad=3)
        records = [row for row in rows if row["model"] == model]
        if len({row["starts"] for row in records}) != 1:
            raise ValueError(f"Expected common starts for {model}")
        rates = {}
        for row in records:
            key = int(row["delay"]), int(row["position"])
            rate = float(row["accuracy_pct"])
            starts, correct = int(row["starts"]), int(row["correct"])
            if not (0 <= correct <= starts and starts > 0 and math.isclose(rate, 100 * correct / starts)):
                raise ValueError(f"Invalid token accuracy for {model} at {key}")
            rates[key] = rate
        if rates.keys() != {(depth, position) for depth in styles for position in positions}:
            raise ValueError(f"Incomplete delay grid for {model}")
        for depth in depths:
            panel.plot(positions, [rates[depth, position] for position in positions], **styles[depth])
    center = 344 if len(depths) == 5 else 358
    figure.legend([Line2D([], [], **styles[depth]) for depth in depths],
                  [f"Delay {depth}" if depth else "Full Stretch" for depth in depths],
                  loc="center", bbox_to_anchor=(center / WIDTH, 144 / HEIGHT), ncol=len(depths),
                  fontsize=8.5, frameon=False, columnspacing=0.85, handlelength=1.45, handletextpad=0.4)
    figure.text(218 / WIDTH, 72 / HEIGHT, "Token accuracy (%)", rotation=90, ha="center", va="center", fontsize=9)
    figure.text(359 / WIDTH, 3.5 / HEIGHT, "Position in the extended block", ha="center", fontsize=9)


def draw_delay(depths=(0, 2, 4)):
    """Return the aligned full and delayed schedules at final print size."""
    width, height = 204, HEIGHT
    figure = Figure(figsize=(WIDTH / 72, HEIGHT / 72), facecolor="white")
    axes = figure.add_axes((0, 0, width / WIDTH, 1), xlim=(0, width), ylim=(0, height))
    axes.set_axis_off()
    pitch, side = 6.15, 5.15
    layer_centers = (110, 92, 63, 45, 27)

    def label(horizontal, vertical, text, size=8.5, color=INK, weight="normal", **options):
        axes.text(horizontal, vertical, text, family="Liberation Serif", fontsize=size,
                  ha="center", va="center", color=color, weight=weight, **options)

    def slot(horizontal, vertical, added=False, donor=False):
        fill = ADDED_FILL if added else NATIVE_FILL
        edge = BLUE if added or donor else NATIVE_EDGE
        axes.add_patch(Rectangle((horizontal - side / 2, vertical - side / 2), side, side,
                                 facecolor=fill, edgecolor=edge, linewidth=1.15 if donor else 0.5))

    def position(center, index):
        return center + (index - (NATIVE + ADDED - 1) / 2) * pitch + (1 if index >= NATIVE else -1)

    slot(34, 144)
    label(66, 144, "7 native slots")
    slot(111, 144, added=True)
    label(143, 144, "7 added slots")
    for layer, vertical in enumerate(layer_centers, 1):
        label(width / 2, vertical, f"L{layer}")

    for center, delay, title in ((46, 0, "Full Stretch"), (158, DELAY, "Delayed Stretch")):
        rows = 0
        for layer, vertical in enumerate(layer_centers, 1):
            active = NATIVE + (ADDED if layer > delay else 0)
            for index in range(active):
                slot(position(center, index), vertical, added=index >= NATIVE,
                     donor=layer == delay and index == NATIVE - 1)
            rows += active
        label(center, 126, title, size=9, weight="bold")
        label(center, 9, f"{rows} query rows", size=9)

        if delay:
            source = position(center, NATIVE - 1)
            targets = [position(center, index) for index in range(NATIVE, NATIVE + ADDED)]
            branch = (layer_centers[delay - 1] + layer_centers[delay]) / 2
            tip = layer_centers[delay] + side / 2 + 1.25
            label(source - 21, branch, "Copy state", size=8, color=BLUE)
            label(sum(targets) / ADDED, branch + 25, "Distinct\npositions", size=8,
                  color=BLUE, linespacing=1.05)
            axes.plot([source, source, targets[-1]],
                      [layer_centers[delay - 1] - side / 2, branch, branch],
                      color=BLUE, linewidth=0.9)
            for target in targets:
                axes.plot([target, target], [branch, tip + 2.5], color=BLUE, linewidth=0.9)
                axes.add_patch(Polygon([(target, tip), (target - 1.7, tip + 3),
                                        (target + 1.7, tip + 3)], color=BLUE, linewidth=0))
    accuracy(figure, depths)
    return figure


if __name__ == "__main__":
    code = Path(__file__).resolve().parent
    output = code.parent / "figure"
    with mpl.rc_context({"font.family": "Liberation Serif", "pdf.fonttype": 42, "text.color": INK,
                         "xtick.color": INK, "ytick.color": INK}):
        figure = draw_delay()
        figure.savefig(output / "delayed-stretch.pdf", metadata={"CreationDate": None, "ModDate": None})
