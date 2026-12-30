import csv
from pathlib import Path
import matplotlib

matplotlib.use("Agg")
matplotlib.rcParams["pdf.fonttype"] = 42
matplotlib.rcParams["text.usetex"] = False
matplotlib.rcParams["font.family"] = "serif"
matplotlib.rcParams["font.serif"] = ["Liberation Serif", "DejaVu Serif", "Times New Roman"]

import matplotlib.patches as patches
import matplotlib.path as mpath
import matplotlib.pyplot as plt

from overview_detail import draw_intervention_marker, draw_legend, draw_results, draw_row_header


def retained_prefixes(filename, positions, denominator):
    with Path(__file__).with_name(filename).open(newline="") as source:
        rows = list(csv.DictReader(source))
    if [(row["model"], int(row["position"])) for row in rows] != [("spark-4b", pos) for pos in positions]:
        raise ValueError(f"Unexpected model or positions in {filename}")
    curves = {}
    for method in ("naive", "dstretch"):
        counts = [(int(row[method + "_kept"]), int(row[denominator])) for row in rows]
        if not all(0 <= kept <= total and total > 0 for kept, total in counts):
            raise ValueError(f"Invalid retention counts in {filename}")
        curves[method] = [100 * kept / total for kept, total in counts]
    return curves


def results():
    folder = Path(__file__).resolve().parent
    retention = {
        "native": retained_prefixes("overview-retention.csv", range(1, 8), "native_matches"),
        "extended": retained_prefixes("overview-extension.csv", range(8, 14), "common_matches"),
    }
    arms = {"native": "native", "plain7": "naive", "causal7": "dstretch"}
    with (folder / "mask-sweep.csv").open(newline="") as source:
        lengths = {arms[row["arm"]]: float(row["tau_round"]) for row in csv.DictReader(source)
                   if row["model"] == "spark-4b" and row["arm"] in arms and row["layout"] in ("plain", "causal")}
    return retention, lengths


def draw_hatched_wedge(axis, apex_pt, left_pt, right_pt, color_stroke, spacing):
    polygon_path = mpath.Path([apex_pt, left_pt, right_pt, apex_pt])
    clip_patch = patches.PathPatch(polygon_path, facecolor="none", edgecolor="none")
    axis.add_patch(clip_patch)
    min_x = min(apex_pt[0], left_pt[0], right_pt[0])
    max_x = max(apex_pt[0], left_pt[0], right_pt[0])
    min_y = min(apex_pt[1], left_pt[1], right_pt[1])
    max_y = max(apex_pt[1], left_pt[1], right_pt[1])
    height_span = max_y - min_y
    offset = min_x - height_span
    while offset <= max_x + spacing:
        line_artist = axis.plot(
            [offset, offset + height_span],
            [min_y, max_y],
            color=color_stroke,
            linewidth=0.55,
            alpha=0.55,
            solid_capstyle="butt",
            zorder=2.4,
        )[0]
        line_artist.set_clip_path(clip_patch)
        offset += spacing


def draw_slot_box(axis, box_x, box_y, box_w, box_h, slot_kind, is_queried, palette):
    radius = min(1.7, box_w * 0.22)
    if slot_kind == "valid":
        face_col = palette["blue_fill"]
        edge_col = palette["navy"] if is_queried else palette["blue_edge"]
        edge_lw = 1.2 if is_queried else 0.65
    elif slot_kind == "leak":
        face_col = palette["orange_fill"]
        edge_col = palette["orange_edge"]
        edge_lw = 0.7
    else:
        face_col = palette["mask_fill"]
        edge_col = palette["mask_edge"]
        edge_lw = 0.7

    rounded_box = patches.FancyBboxPatch(
        (box_x, box_y),
        box_w,
        box_h,
        boxstyle=patches.BoxStyle("Round", pad=0.0, rounding_size=radius),
        facecolor=face_col,
        edgecolor=edge_col,
        linewidth=edge_lw,
        zorder=4.0,
    )
    axis.add_patch(rounded_box)

    if is_queried:
        inner_pad = 1.05
        inner_halo = patches.FancyBboxPatch(
            (box_x + inner_pad, box_y + inner_pad),
            box_w - 2.0 * inner_pad,
            box_h - 2.0 * inner_pad,
            boxstyle=patches.BoxStyle("Round", pad=0.0, rounding_size=max(0.45, radius - 0.7)),
            facecolor="none",
            edgecolor=palette["white"],
            linewidth=0.7,
            alpha=0.92,
            zorder=4.4,
        )
        axis.add_patch(inner_halo)

    if slot_kind == "masked":
        inset_x = box_w * 0.24
        inset_y = box_h * 0.24
        axis.plot(
            [box_x + inset_x, box_x + box_w - inset_x],
            [box_y + inset_y, box_y + box_h - inset_y],
            color=palette["mask_slash"],
            linewidth=0.95 if box_w > 8.0 else 0.85,
            solid_capstyle="round",
            zorder=4.5,
        )


def draw_opaque_wall(axis, wall_x, bottom_y, top_y, palette):
    axis.plot(
        [wall_x, wall_x],
        [bottom_y, top_y],
        color=palette["navy"],
        linewidth=1.35,
        solid_capstyle="round",
        zorder=5.2,
    )
    tick_dx = 2.5
    tick_dy = 2.2
    tick_step = 3.2
    cursor_y = bottom_y + 1.2
    while cursor_y <= top_y - 0.6:
        axis.plot(
            [wall_x, wall_x + tick_dx],
            [cursor_y, cursor_y - tick_dy],
            color=palette["wall_tick"],
            linewidth=0.65,
            solid_capstyle="round",
            zorder=5.0,
        )
        cursor_y += tick_step


def draw_panel(axis, panel_left, row_y, query_idx, is_dstretch, palette, layout):
    slot_w = layout["slot_w"]
    slot_h = layout["slot_h"]
    inner_gap = layout["inner_gap"]
    block_gap = layout["block_gap"]
    cone_h = layout["cone_h"]

    slot_lefts = []
    cursor_x = panel_left
    for slot_idx in range(8):
        slot_lefts.append(cursor_x)
        cursor_x += slot_w + (block_gap if slot_idx == 3 else inner_gap)

    slot_centers = [left_x + slot_w * 0.5 for left_x in slot_lefts]
    slot_rights = [left_x + slot_w for left_x in slot_lefts]
    boundary_x = 0.5 * (slot_rights[3] + slot_lefts[4])

    slot_top_y = row_y + slot_h
    apex_x = slot_centers[query_idx]
    apex_y = slot_top_y + cone_h

    axis.plot(
        [boundary_x, boundary_x],
        [row_y, slot_top_y],
        color=palette["boundary"],
        linewidth=1.0,
        linestyle=(0, (2.5, 1.75)),
        dash_capstyle="butt",
        zorder=3.0,
    )

    valid_last_idx = 3 if query_idx == 1 else 5
    if is_dstretch:
        valid_right_x = slot_rights[valid_last_idx]
    else:
        valid_right_x = 0.5 * (slot_rights[valid_last_idx] + slot_lefts[valid_last_idx + 1])

    valid_poly = patches.Polygon(
        [(apex_x, apex_y), (slot_lefts[0], slot_top_y), (valid_right_x, slot_top_y)],
        closed=True,
        facecolor=palette["cone_blue"],
        edgecolor="none",
        zorder=2.0,
    )
    axis.add_patch(valid_poly)

    axis.plot(
        [apex_x, slot_lefts[0]],
        [apex_y, slot_top_y],
        color=palette["blue_edge"],
        linewidth=1.05,
        solid_capstyle="round",
        zorder=3.2,
    )

    if is_dstretch:
        axis.plot(
            [apex_x, valid_right_x],
            [apex_y, slot_top_y],
            color=palette["blue_edge"],
            linewidth=1.05,
            solid_capstyle="round",
            zorder=3.2,
        )
        barrier_x = 0.5 * (slot_rights[valid_last_idx] + slot_lefts[valid_last_idx + 1])
        wall_bottom_y = slot_top_y + 1.0
        wall_top_y = slot_top_y + (cone_h * 0.78 if query_idx == 1 else cone_h * 0.85)
        draw_opaque_wall(axis, barrier_x, wall_bottom_y, wall_top_y, palette)
        draw_intervention_marker(axis, apex_x, slot_top_y, barrier_x, slot_rights[7], True)
    else:
        leak_poly = patches.Polygon(
            [(apex_x, apex_y), (valid_right_x, slot_top_y), (slot_rights[7], slot_top_y)],
            closed=True,
            facecolor=palette["cone_orange"],
            edgecolor="none",
            zorder=2.1,
        )
        axis.add_patch(leak_poly)
        draw_intervention_marker(axis, apex_x, slot_top_y, valid_right_x, slot_rights[7], False)
        draw_hatched_wedge(
            axis,
            (apex_x, apex_y),
            (valid_right_x, slot_top_y),
            (slot_rights[7], slot_top_y),
            palette["orange_hatch"],
            3.5,
        )
        axis.plot(
            [apex_x, valid_right_x],
            [apex_y, slot_top_y],
            color=palette["blue_edge"],
            linewidth=0.65,
            alpha=0.55,
            zorder=3.0,
        )
        axis.plot(
            [apex_x, slot_rights[7]],
            [apex_y, slot_top_y],
            color=palette["orange_edge"],
            linewidth=1.05,
            linestyle=(0, (3.0, 1.5)),
            solid_capstyle="round",
            zorder=3.3,
        )

    axis.plot(
        [apex_x, apex_x],
        [slot_top_y + 1.2, apex_y],
        color=palette["navy"],
        linewidth=0.9,
        linestyle=(0, (2.0, 1.5)),
        zorder=3.5,
    )
    marker_tip = patches.Polygon(
        [(apex_x - 1.9, slot_top_y + 2.8), (apex_x + 1.9, slot_top_y + 2.8), (apex_x, slot_top_y + 0.6)],
        closed=True,
        facecolor=palette["navy"],
        edgecolor="none",
        zorder=4.8,
    )
    axis.add_patch(marker_tip)

    query_dot = patches.Circle(
        (apex_x, apex_y),
        radius=slot_w / 2,
        facecolor=palette["query"],
        edgecolor="none",
        zorder=5.6,
    )
    axis.add_patch(query_dot)

    for slot_idx in range(8):
        if slot_idx <= valid_last_idx:
            slot_kind = "valid"
        elif is_dstretch:
            slot_kind = "masked"
        else:
            slot_kind = "leak"

        is_queried = slot_idx == query_idx
        draw_slot_box(
            axis,
            slot_lefts[slot_idx],
            row_y,
            slot_w,
            slot_h,
            slot_kind,
            is_queried,
            palette,
        )
        axis.text(
            slot_centers[slot_idx],
            row_y - 4.7,
            str(slot_idx + 1),
            color=palette["navy"] if is_queried else palette["index_text"],
            fontsize=8.0,
            fontweight="bold" if is_queried else "normal",
            horizontalalignment="center",
            verticalalignment="center",
            zorder=6.0,
        )

    return slot_lefts, slot_rights


def draw_block_brackets(axis, slot_lefts, slot_rights, bracket_y, palette):
    tick_h = 1.9
    for start_idx, end_idx, block_label in [(0, 3, "Native"), (4, 7, "Extended")]:
        left_x = slot_lefts[start_idx] + 0.6
        right_x = slot_rights[end_idx] - 0.6
        axis.plot(
            [left_x, left_x, right_x, right_x],
            [bracket_y + tick_h, bracket_y, bracket_y, bracket_y + tick_h],
            color=palette["bracket"],
            linewidth=0.75,
            solid_capstyle="round",
            zorder=3.0,
        )
        axis.text(
            0.5 * (left_x + right_x),
            bracket_y - 5.2,
            block_label,
            color=palette["slate_text"],
            fontsize=8.0,
            fontweight="normal",
            horizontalalignment="center",
            verticalalignment="center",
            zorder=6.0,
        )


def build_figure(output_path, include_results=True):
    width_pt = 234.0
    height_pt = 145.0
    extra_height = 100.0 if include_results else 0.0

    palette = {
        "white": "#FFFFFF",
        "navy": "#13294B",
        "blue_fill": "#2557A7",
        "blue_edge": "#1A4384",
        "cone_blue": "#DCE9FB",
        "orange_fill": "#C85214",
        "orange_edge": "#A53E09",
        "cone_orange": "#FCE3D1",
        "orange_hatch": "#D8733B",
        "mask_fill": "#F4F6F9",
        "mask_edge": "#9AA8BA",
        "mask_slash": "#8696AA",
        "boundary": "#8C9CB0",
        "wall_tick": "#64748B",
        "query": "#1F6FEB",
        "bracket": "#95A4B7",
        "slate_text": "#425268",
        "index_text": "#526278",
    }

    layout = {
        "slot_w": 11.0,
        "slot_h": 11.0,
        "inner_gap": 1.8,
        "block_gap": 7.2,
        "cone_h": 21.0,
    }

    figure = plt.figure(figsize=(width_pt / 72.0, (height_pt + extra_height) / 72.0), dpi=300)
    figure.patch.set_facecolor(palette["white"])
    axis = figure.add_axes([0.0, 0.0, 1.0, 1.0])
    axis.set_xlim(0.0, width_pt)
    axis.set_ylim(-extra_height, height_pt)
    axis.set_axis_off()

    left_panel_x = 4.0
    right_panel_x = 124.0
    draw_row_header(axis, 138.6, False)

    row_a_y = 95.0
    draw_panel(axis, left_panel_x, row_a_y, 1, False, palette, layout)
    draw_panel(axis, right_panel_x, row_a_y, 5, False, palette, layout)

    draw_row_header(axis, 79.0, True)

    row_b_y = 36.2
    left_starts, left_ends = draw_panel(axis, left_panel_x, row_b_y, 1, True, palette, layout)
    right_starts, right_ends = draw_panel(axis, right_panel_x, row_b_y, 5, True, palette, layout)

    bracket_y = 26.0
    draw_block_brackets(axis, left_starts, left_ends, bracket_y, palette)
    draw_block_brackets(axis, right_starts, right_ends, bracket_y, palette)

    draw_legend(axis, palette, draw_slot_box)

    if include_results:
        draw_results(axis, *results())
    figure.savefig(output_path, format="pdf", metadata={"CreationDate": None})
    plt.close(figure)


if __name__ == "__main__":
    build_figure(Path(__file__).resolve().parents[1] / "figure" / "overview.pdf")
