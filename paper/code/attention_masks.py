"""Render draft-block visibility for the four 7+7 layouts in Figure 4."""

from pathlib import Path

import matplotlib as mpl
import numpy as np
from matplotlib import patches
from matplotlib.figure import Figure


PANELS = (
    ("plain7", "(a) Bidirectional Block", 196),
    ("chain7", "(b) Bidirectional Extension", 147),
    ("causal7", "(c) DStretch", 126),
    ("fullcausal14", "(d) Causal Block", 105),
)
NATIVE = 7
WIDTH = 14
COLORS = ("#163A70", "#9EC4E8", "#2B76CC", "#D9824C", "#EBEDF1")
INK = "#1E293B"
FONT = "Liberation Serif"


def attention_masks():
    query, key = np.indices((WIDTH, WIDTH))
    allowed = {
        "plain7": np.ones_like(query, dtype=bool),
        "chain7": key // NATIVE <= query // NATIVE,
        "causal7": (key < NATIVE) | (key <= query),
        "fullcausal14": key <= query,
    }
    for name, _, count in PANELS:
        if allowed[name].sum() != count:
            raise ValueError(name)
    return allowed


def draw_masks():
    width, height = 477, 135
    figure = Figure(figsize=(width / 72, height / 72), facecolor="white")
    background = figure.add_axes((0, 0, 1, 1), xlim=(0, width), ylim=(0, height), facecolor="none")
    background.axis("off")
    native, transfer, extension, interference, blocked = COLORS
    quadrants = ((native, interference), (transfer, extension))
    positions = np.arange(WIDTH) + np.where(np.arange(WIDTH) < NATIVE, 0.05, 0.45)
    masks = attention_masks()
    for index, (name, title, _) in enumerate(PANELS):
        left, highlight = 19.5 + index * 117, name == "causal7"
        if highlight:
            background.add_patch(patches.FancyBboxPatch(
                (left - 6, 3), 99, 112, boxstyle="round,pad=0,rounding_size=4.5",
                facecolor="#EFF4FB", edgecolor=extension, linewidth=1.1))
        axes = figure.add_axes((left / width, 23 / height, 87 / width, 87 / height),
                               xlim=(-0.15, WIDTH + 0.55), ylim=(-0.15, WIDTH + 0.55),
                               xticks=[], yticks=[], facecolor="white")
        for spine in axes.spines.values():
            spine.set(color=native if highlight else "#94A3B8", linewidth=1 if highlight else 0.65)
        for row, column in np.ndindex(WIDTH, WIDTH):
            color = quadrants[row // NATIVE][column // NATIVE] if masks[name][row, column] else blocked
            axes.add_patch(patches.Rectangle((positions[column], positions[WIDTH - 1 - row]),
                                             0.9, 0.9, facecolor=color, edgecolor="none"))
        for divider in (axes.axvline, axes.axhline):
            divider(NATIVE + 0.2, color=native if highlight else INK, linewidth=0.95)
        background.text(left + 43.5, 9, title, ha="center", family=FONT, fontsize=9.5 if highlight else 9,
                        weight="bold" if highlight else "normal", color=native if highlight else INK)
    labels = ("Within native", "Extension reads native", "Within extension", "Native reads extension", "Blocked")
    handles = [patches.Patch(facecolor=color, edgecolor="#C0C5CE" if color == blocked else "none",
                             linewidth=0.5, label=text) for color, text in zip(COLORS, labels)]
    figure.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, 1.005), ncol=5, frameon=False,
                  handlelength=0.95, handleheight=0.8, handletextpad=0.45, columnspacing=1.35,
                  prop={"family": FONT, "size": 8.8}, labelcolor=INK)
    return figure


if __name__ == "__main__":
    with mpl.rc_context({"pdf.fonttype": 42}):
        draw_masks().savefig(Path(__file__).resolve().parents[1] / "figure/attention-masks.pdf",
                             metadata={"CreationDate": None, "ModDate": None})
