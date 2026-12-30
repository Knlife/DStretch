import csv
import statistics
from pathlib import Path

import matplotlib as mpl
import numpy as np
from matplotlib.figure import Figure

from native_acceptance import draw_domains


ROOT = Path(__file__).resolve().parents[1]
COUNTS = ROOT / "code" / "prefix-tradeoff.csv"
POSITIONS = ROOT / "code" / "prefix-positions.csv"
DOMAINS = ROOT / "code" / "prefix-domains.csv"
LENGTHS = ROOT / "code" / "acceptance-length.csv"
MODELS = ("spark-4b", "spark-8b", "b7-4b", "b7-8b")
PLOTTED = ("spark-4b", "b7-4b")
HORIZON = 7
REMAINING = 15
WIDTHS = range(HORIZON, 2 * HORIZON + 1)
ARMS = ("native", *(f"plain{extra}" for extra in range(1, HORIZON + 1)))
INK = "#17283F"
COLORS = (INK, "#9AB9E8", "#7CA5E0", "#5F8FD5", "#427BC6", "#2865B4", "#12478C", "#072853")
NATIVE_DASH = (0, (3, 1.8))
LABELS = {"stem": "STEM", "rag": "RAG", "qa": "QA"}


def acceptance_lengths(model, rows, domains):
    baseline = {row["domain"]: int(row["rounds"]) for row in domains if row["model"] == model}
    selected = [row for row in rows if row["model"] == model]
    sources = {(row["hits_sha256"], row["reference_sha256"]) for row in domains if row["model"] == model}
    if (len(selected) != len(ARMS) * len(baseline) or len(sources) != 1
            or {(row["hits_sha256"], row["reference_sha256"]) for row in selected} != sources):
        raise ValueError(f"Missing or inconsistent replay inputs for {model}")
    lengths = []
    for extra, arm in enumerate(ARMS):
        group = {row["domain"]: row for row in selected if row["arm"] == arm}
        if group.keys() != baseline.keys() or sum(int(row["requests"]) for row in group.values()) != 1138:
            raise ValueError(f"Incomplete replay for {model} {arm}")
        means = []
        for domain, row in group.items():
            rounds, accepted = int(row["rounds"]), int(row["accepted"])
            if (int(row["extra"]) != extra or rounds <= 0 or not 0 <= accepted <= (HORIZON + extra) * rounds
                    or (extra == 0 and rounds != baseline[domain])):
                raise ValueError(f"Invalid totals for {model} {arm} {domain}")
            means.append(1 + accepted / rounds)
        lengths.append(statistics.mean(means))
    return lengths


def model_data(model, rows, positions, domains):
    arms = {int(row["width"]): row for row in rows if row["model"] == model}
    short = arms[8]
    if sorted(arms) != list(WIDTHS)[1:]:
        raise ValueError(f"Missing extension for {model}")
    for key in ("saturated", "eligible", "hits_sha256", "native_rounds", "native_full"):
        if any(short[key] != arm[key] for arm in arms.values()):
            raise ValueError(f"Unmatched starts for {key}")
    eligible = int(short["eligible"])
    saturated = int(short["saturated"])
    counts = {width: [] for width in WIDTHS}
    for row in positions:
        if row["model"] != model:
            continue
        series = counts[int(row["width"])]
        if (row["hits_sha256"] != short["hits_sha256"] or int(row["eligible"]) != eligible
                or int(row["position"]) != len(series) + 1):
            raise ValueError("Inconsistent source, population or position")
        series.append(int(row["reached"]))
    for width, series in counts.items():
        if len(series) != width or series != sorted(series, reverse=True):
            raise ValueError(f"Invalid prefix counts at width {width}")
    if counts[7][-1] != saturated:
        raise ValueError("Inconsistent count of full native matches")
    for width, arm in arms.items():
        series = counts[width]
        change = sum(series[:HORIZON]) - sum(counts[7])
        gain = sum(series[HORIZON:])
        totals = tuple(int(arm[key]) for key in ("native_change", "added", "net"))
        if (change, gain, change + gain) != totals:
            raise ValueError(f"Position counts do not reproduce the decomposition at width {width}")
    groups = {row["domain"]: row for row in domains if row["model"] == model}
    if len(groups) != 11 or any(row["hits_sha256"] != short["hits_sha256"] for row in groups.values()):
        raise ValueError(f"Inconsistent domain inputs for {model}")
    for key, total in (("rounds", "native_rounds"), ("full", "native_full"), ("eligible", "eligible"),
                       ("native_seven", "saturated"), ("both_eight", "through_8")):
        if sum(int(row[key]) for row in groups.values()) != int(short[total]):
            raise ValueError(f"Domain totals disagree for {model} {key}")
    rates, joint = {}, {}
    for name, row in groups.items():
        starts = int(row["eligible"])
        seven, both = int(row["native_seven"]), int(row["both_eight"])
        if not (0 <= both <= seven <= starts <= int(row["rounds"]) and 0 < seven <= int(row["full"])):
            raise ValueError(f"Invalid matched starts for {model} {name}")
        rates[name] = 100 * seven / starts
        joint[name] = 100 * both / starts
    curves = {width - HORIZON: [100 * count / eligible for count in series]
              for width, series in counts.items()}
    return rates, curves, joint


def style_axes(axes):
    axes.set_axisbelow(True)
    axes.tick_params(direction="out", length=2.4, width=0.65, pad=2, labelsize=8.5, colors=INK)
    for spine in axes.spines.values():
        spine.set_color(INK)
        spine.set_linewidth(0.65)
    for side in ("top", "right"):
        axes.spines[side].set_visible(False)


def draw_detail(axes, curves):
    detail = axes.inset_axes([0.605, 0.345, 0.39, 0.535], zorder=12)
    positions = range(1, HORIZON + 1)
    detail.set_xlim(0.85, HORIZON + 0.15)
    detail.set_ylim(-6.95, 0.45)
    detail.set_xticks(positions)
    detail.set_yticks([-6, -4, -2, 0])
    detail.tick_params(length=1.8, width=0.5, pad=1.6, labelsize=7.5, colors=INK)
    detail.set_xlabel("Position", fontsize=8, color=INK, labelpad=1.0)
    detail.set_title("Extended − native (pp)", fontsize=8, color=INK, pad=2.5)
    for side in ("top", "right"):
        detail.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        detail.spines[side].set_color("#8393A5")
        detail.spines[side].set_linewidth(0.55)
    detail.set_axisbelow(True)
    detail.grid(axis="y", color="#E3E9F1", linewidth=0.4)
    detail.axhline(0, color=INK, linewidth=0.8, linestyle=NATIVE_DASH)
    for extra in range(1, HORIZON + 1):
        changes = np.subtract(curves[extra][:HORIZON], curves[0])
        detail.plot(positions, changes, color=COLORS[extra], linewidth=0.75)


def draw_key(axes):
    for extra, color in enumerate(COLORS):
        center = 0.09 if extra == 0 else 0.25 + (extra - 1) * 0.115
        half_width = 0.075 if extra == 0 else 0.052
        axes.plot([center - half_width, center + half_width], [1.106, 1.106],
                  color=color, linewidth=1.2 if extra == 0 else 3.6,
                  linestyle=NATIVE_DASH if extra == 0 else "-", solid_capstyle="butt",
                  transform=axes.transAxes, clip_on=False)
        axes.text(center, 1.018, "Native 7" if extra == 0 else f"+{extra}",
                  color=INK, fontsize=8, ha="center", va="bottom", transform=axes.transAxes)


def draw_curve(axes, curves):
    style_axes(axes)
    axes.set_xlim(0.5, 14.5)
    axes.set_ylim(0, 80)
    axes.set_xticks(range(1, 15))
    axes.set_yticks(range(0, 81, 20))
    axes.set_xlabel("Token position", fontsize=9, labelpad=2, color=INK)
    axes.set_ylabel("Prefix acceptance (%)", fontsize=9, labelpad=3, color=INK)
    for level in (20, 40, 60, 80):
        axes.axhline(level, xmax=1 if level == 80 else 0.5,
                     color="#DCE3EA", linewidth=0.5, zorder=0)
    axes.axvline(7.5, color="#CBD4E0", linewidth=0.65, zorder=1)
    for extra, color in enumerate(COLORS):
        axes.plot(range(1, len(curves[extra]) + 1), curves[extra], color=color,
                  linewidth=1.15, linestyle=NATIVE_DASH if extra == 0 else "-",
                  solid_capstyle="round", zorder=10 if extra == 0 else 2)
    draw_key(axes)
    draw_detail(axes, curves)


def draw_lengths(axes, lengths):
    style_axes(axes)
    extensions = np.arange(len(ARMS))
    axes.grid(axis="y", color="#DCE3EA", linewidth=0.5)
    for model, label, color in (("spark-4b", "DSpark", "#234F9F"),
                                ("b7-4b", "DFlash", "#6598D4")):
        values = lengths[model]
        axes.axhline(values[0], color=color, linewidth=0.85, linestyle=NATIVE_DASH, alpha=0.7)
        axes.plot(extensions, values, color=color, linewidth=1.65, label=label, solid_capstyle="round")
    axes.set_xlim(-0.15, HORIZON + 0.15)
    axes.set_xticks(extensions, ["0", *(f"+{extra}" for extra in extensions[1:])])
    axes.set_ylim(3.10, 4.00)
    axes.set_yticks([3.2, 3.4, 3.6, 3.8, 4.0])
    axes.set_xlabel("Extension size", fontsize=9, color=INK, labelpad=2)
    axes.set_ylabel("Acceptance length", fontsize=9, color=INK, labelpad=3)
    axes.legend(loc="lower center", bbox_to_anchor=(0.5, 1.035), ncol=2, frameon=False,
                fontsize=8.5, labelcolor=INK, handlelength=1.8, handletextpad=0.5,
                columnspacing=1.6, borderaxespad=0)


def draw_figures(data, lengths):
    dspark, curves, spark_joint = data["spark-4b"]
    dflash, _, flash_joint = data["b7-4b"]
    shifts = np.asarray([series[:HORIZON] for series in curves.values()]) - curves[0]
    if (max(*dspark.values(), *dflash.values()) > 45 or np.min(list(lengths.values())) < 3.15
            or np.max(list(lengths.values())) > 3.95 or max(map(max, curves.values())) >= 80
            or shifts.min() <= -6.95 or shifts.max() >= 0.45):
        raise ValueError("Adjust the plot limits to the data before rendering")
    order = sorted(dspark, key=dspark.get, reverse=True)
    names = [LABELS.get(name, name.capitalize()) for name in order]
    metadata = {"CreationDate": None, "ModDate": None}
    with mpl.rc_context({"font.family": "Liberation Serif", "pdf.fonttype": 42}):
        width, height = 234, 204
        native = Figure(figsize=(width / 72, height / 72))
        values = (dspark, dflash, spark_joint, flash_joint)
        series = [[rates[name] for name in order] for rates in values]
        draw_domains(native, names, *series, ("DSpark", "DFlash"))
        native.savefig(ROOT / "figure" / "native-acceptance.pdf", metadata=metadata)

        width, height = 228, 346
        tradeoff = Figure(figsize=(width / 72, height / 72))
        top = tradeoff.add_axes((35 / width, 228 / height, 187 / width, 98 / height))
        bottom = tradeoff.add_axes((35 / width, 38 / height, 187 / width, 128 / height))
        draw_lengths(top, lengths)
        draw_curve(bottom, curves)
        for center, title in ((196, "(a) Acceptance length by extension size"),
                              (6, "(b) Prefix acceptance by position")):
            tradeoff.text(128.5 / width, center / height, title, fontsize=10, weight="bold",
                          color=INK, ha="center", va="center")
        tradeoff.savefig(ROOT / "figure" / "prefix-tradeoff.pdf", metadata=metadata)


if __name__ == "__main__":
    def read(path):
        with path.open(newline="") as stream:
            return list(csv.DictReader(stream))

    counts, positions, domains, replays = map(read, (COUNTS, POSITIONS, DOMAINS, LENGTHS))
    data = {model: model_data(model, counts, positions, domains) for model in MODELS}
    lengths = {model: acceptance_lengths(model, replays, domains) for model in PLOTTED}
    draw_figures(data, lengths)
