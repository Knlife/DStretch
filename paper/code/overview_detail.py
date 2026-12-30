import matplotlib.patches as patches
import matplotlib.path as mpath
from matplotlib.font_manager import FontProperties
from matplotlib.textpath import TextPath, TextToPath


def draw_badge(axis, center_x, center_y, protected):
    if protected:
        shield_offsets = [
            (0.0, 3.55),
            (1.45, 3.25),
            (3.05, 2.55),
            (3.05, -0.40),
            (1.95, -2.50),
            (0.0, -3.55),
            (-1.95, -2.50),
            (-3.05, -0.40),
            (-3.05, 2.55),
            (-1.45, 3.25),
            (0.0, 3.55),
            (0.0, 3.55),
        ]
        shield_codes = [
            mpath.Path.MOVETO,
            mpath.Path.CURVE3,
            mpath.Path.CURVE3,
            mpath.Path.CURVE4,
            mpath.Path.CURVE4,
            mpath.Path.CURVE4,
            mpath.Path.CURVE4,
            mpath.Path.CURVE4,
            mpath.Path.CURVE4,
            mpath.Path.CURVE3,
            mpath.Path.CURVE3,
            mpath.Path.CLOSEPOLY,
        ]
        shield_verts = [
            (center_x + off_x, center_y + off_y)
            for off_x, off_y in shield_offsets
        ]
        axis.add_patch(
            patches.PathPatch(
                mpath.Path(shield_verts, shield_codes),
                facecolor='#2557A7',
                edgecolor='none',
                zorder=8,
            )
        )
        check_verts = [
            (center_x - 1.50, center_y + 0.10),
            (center_x - 0.42, center_y - 1.02),
            (center_x + 1.58, center_y + 1.22),
        ]
        check_codes = [
            mpath.Path.MOVETO,
            mpath.Path.LINETO,
            mpath.Path.LINETO,
        ]
        axis.add_patch(
            patches.PathPatch(
                mpath.Path(check_verts, check_codes),
                facecolor='none',
                edgecolor='#FFFFFF',
                linewidth=1.1,
                capstyle='round',
                joinstyle='round',
                zorder=9,
            )
        )
    else:
        tri_offsets = [
            (-0.41, 3.11),
            (0.0, 3.85),
            (0.41, 3.11),
            (3.54, -2.51),
            (3.95, -3.25),
            (3.10, -3.25),
            (-3.10, -3.25),
            (-3.95, -3.25),
            (-3.54, -2.51),
            (-0.41, 3.11),
            (-0.41, 3.11),
        ]
        tri_codes = [
            mpath.Path.MOVETO,
            mpath.Path.CURVE3,
            mpath.Path.CURVE3,
            mpath.Path.LINETO,
            mpath.Path.CURVE3,
            mpath.Path.CURVE3,
            mpath.Path.LINETO,
            mpath.Path.CURVE3,
            mpath.Path.CURVE3,
            mpath.Path.LINETO,
            mpath.Path.CLOSEPOLY,
        ]
        tri_verts = [
            (center_x + off_x, center_y + off_y)
            for off_x, off_y in tri_offsets
        ]
        axis.add_patch(
            patches.PathPatch(
                mpath.Path(tri_verts, tri_codes),
                facecolor='#B3440B',
                edgecolor='none',
                zorder=8,
            )
        )
        stem_verts = [
            (center_x, center_y + 1.25),
            (center_x, center_y - 0.35),
        ]
        stem_codes = [mpath.Path.MOVETO, mpath.Path.LINETO]
        axis.add_patch(
            patches.PathPatch(
                mpath.Path(stem_verts, stem_codes),
                facecolor='none',
                edgecolor='#FFFFFF',
                linewidth=1.08,
                capstyle='round',
                zorder=9,
            )
        )
        axis.add_patch(
            patches.Circle(
                (center_x, center_y - 2.08),
                radius=0.56,
                facecolor='#FFFFFF',
                edgecolor='none',
                zorder=9,
            )
        )


def draw_row_header(axis, center_y, protected):
    label = "(b) DStretch" if protected else "(a) Naive extension"
    color = "#1D4ED8" if protected else "#000000"
    axis.text(
        4.0,
        center_y - 2.6,
        label,
        color=color,
        fontsize=8.4,
        fontweight="bold",
        fontfamily="Liberation Serif",
        ha="left",
        va="baseline",
        zorder=8,
    )


def draw_intervention_marker(
    axis, apex_x, slot_top_y, valid_right_x, last_right_x, protected
):
    if protected:
        marker_x = valid_right_x
        marker_y = slot_top_y + 8.7
    else:
        wedge_height = 21.0
        vertical_offset = 6.0
        marker_y = slot_top_y + vertical_offset
        left_edge_len = (
            (valid_right_x - apex_x) ** 2 + wedge_height ** 2
        ) ** 0.5
        right_edge_len = (
            (last_right_x - apex_x) ** 2 + wedge_height ** 2
        ) ** 0.5
        min_center_x = (
            valid_right_x
            + (apex_x - valid_right_x) * ((vertical_offset - 3.5) / wedge_height)
            + 3.9
        )
        max_center_x = last_right_x + (apex_x - last_right_x) * (
            (vertical_offset + 3.6) / wedge_height
        )
        marker_x = (
            min_center_x * right_edge_len + max_center_x * left_edge_len
        ) / (left_edge_len + right_edge_len)
    draw_badge(axis, marker_x, marker_y, protected)


def draw_legend(axis, palette, draw_slot_box):
    legend_y = 7.6
    text_y = legend_y - 2.5
    slot_size = 6.8
    axis.add_patch(
        patches.Circle(
            (11.1, legend_y),
            3.2,
            facecolor=palette["query"],
            edgecolor=palette["navy"],
            linewidth=0.4,
            zorder=8,
        )
    )
    draw_slot_box(
        axis,
        51.2,
        legend_y - slot_size / 2.0,
        slot_size,
        slot_size,
        "valid",
        False,
        palette,
    )
    draw_badge(axis, 126.2, legend_y, False)
    draw_badge(axis, 189.2, legend_y, True)
    for text_x, label in (
        (18.0, "Query"),
        (61.5, "Visible in both"),
        (133.5, "Interference"),
        (196.5, "Protected"),
    ):
        axis.text(
            text_x,
            text_y,
            label,
            color=palette["navy"],
            fontsize=8.0,
            fontfamily="Liberation Serif",
            ha="left",
            va="baseline",
            zorder=8,
        )


def result_title(lengths):
    gain_pct = ((lengths["dstretch"] / lengths["naive"]) - 1.0) * 100.0
    return f"(c) Acceptance Length: {gain_pct:+.2f}% vs. naive"


def draw_results(axis, retention, lengths):
    font_name = "Liberation Serif"
    navy = "#13294B"
    blue = "#2557A7"
    orange = "#B3440B"
    muted = "#596A7E"
    grid_color = "#DCE3EC"
    plot_top = -24.0
    plot_bottom = -68.0
    y_min = 45.0
    y_max = 104.0

    def map_y(percent):
        return plot_bottom + (percent - y_min) / (y_max - y_min) * (plot_top - plot_bottom)

    axis.text(
        4.0,
        -9.4,
        result_title(lengths),
        fontfamily=font_name,
        fontsize=8.5,
        fontweight="bold",
        color=navy,
        ha="left",
        va="baseline",
    )
    axis.text(
        230.0,
        -9.4,
        "Prefix retained (%)",
        fontfamily=font_name,
        fontsize=8.1,
        fontweight="normal",
        color=muted,
        ha="right",
        va="baseline",
    )

    panel_specs = (
        ("native", r"Native (7$\rightarrow$14)", 22.0, 120.0, 1, True),
        ("extended", r"Extended (13$\rightarrow$14)", 132.0, 230.0, 8, False),
    )
    y_ticks = (50, 75, 100)

    for panel_key, panel_title, left_x, right_x, start_pos, show_y_labels in panel_specs:
        axis.text(
            0.5 * (left_x + right_x),
            -20.0,
            panel_title,
            fontfamily=font_name,
            fontsize=8.2,
            fontweight="normal",
            color=navy,
            ha="center",
            va="baseline",
        )
        for tick_val in y_ticks:
            tick_y = map_y(tick_val)
            axis.plot(
                [left_x, right_x],
                [tick_y, tick_y],
                color=grid_color,
                linewidth=0.55,
                solid_capstyle="butt",
                zorder=1,
            )
            tick_len = 2.4 if show_y_labels else 2.0
            axis.plot(
                [left_x - tick_len, left_x],
                [tick_y, tick_y],
                color=navy,
                linewidth=0.75,
                solid_capstyle="butt",
                zorder=2,
            )
            if show_y_labels:
                axis.text(
                    left_x - 4.0,
                    tick_y,
                    str(tick_val),
                    fontfamily=font_name,
                    fontsize=8.0,
                    color=navy,
                    ha="right",
                    va="center",
                )
        axis.plot(
            [left_x, left_x, right_x],
            [plot_top, plot_bottom, plot_bottom],
            color=navy,
            linewidth=0.75,
            solid_capstyle="butt",
            solid_joinstyle="miter",
            zorder=2,
        )
        naive_vals = retention[panel_key]["naive"]
        dstretch_vals = retention[panel_key]["dstretch"]
        point_count = len(naive_vals)
        positions = list(range(start_pos, start_pos + point_count))
        pos_x_list = [
            left_x + (pos_val - start_pos + 0.5) / point_count * (right_x - left_x)
            for pos_val in positions
        ]
        for pos_val, tick_x in zip(positions, pos_x_list):
            axis.plot(
                [tick_x, tick_x],
                [plot_bottom - 2.4, plot_bottom],
                color=navy,
                linewidth=0.75,
                solid_capstyle="butt",
                zorder=2,
            )
            axis.text(
                tick_x,
                plot_bottom - 3.6,
                str(pos_val),
                fontfamily=font_name,
                fontsize=8.0,
                color=navy,
                ha="center",
                va="top",
            )
        naive_y = [map_y(val) for val in naive_vals]
        dstretch_y = [map_y(val) for val in dstretch_vals]
        axis.plot(
            pos_x_list,
            naive_y,
            color=orange,
            linestyle="-",
            linewidth=1.3,
            marker="o",
            markersize=3.1,
            markerfacecolor=orange,
            markeredgecolor=orange,
            markeredgewidth=0.2,
            zorder=3,
        )
        axis.plot(
            pos_x_list,
            dstretch_y,
            color=blue,
            linestyle="-",
            linewidth=1.35,
            marker="o",
            markersize=3.1,
            markerfacecolor=blue,
            markeredgecolor=blue,
            markeredgewidth=0.2,
            zorder=4,
        )

    axis.text(
        126.0,
        -84.4,
        "Token position",
        fontfamily=font_name,
        fontsize=8.0,
        color=muted,
        ha="center",
        va="baseline",
    )

    legend_baseline = -95.4
    label_size = 8.0
    text_metrics = TextToPath()

    def legend_text(position, text, color="black", weight="normal"):
        axis.text(
            position, legend_baseline, text,
            fontfamily=font_name, fontsize=label_size, fontweight=weight,
            color=color, ha="left", va="baseline",
        )

    legend_text(20.0, f"Native {lengths['native']:.2f}")
    legend_curves = (
        (86.1, "Naive", f"{lengths['naive']:.2f}", orange, "normal", 1.3),
        (158.7, "DStretch", f"{lengths['dstretch']:.2f}", blue, "bold", 1.35),
    )
    for swatch_left, label_word, value_text, item_color, item_weight, line_width in legend_curves:
        word_props = FontProperties(family=font_name, size=label_size, weight=item_weight)
        word_bounds = TextPath((0.0, 0.0), label_word, prop=word_props).get_extents()
        swatch_y = legend_baseline + 0.5 * (word_bounds.ymin + word_bounds.ymax)
        swatch_right = swatch_left + 6.5
        swatch_mid = 0.5 * (swatch_left + swatch_right)
        word_x = swatch_right + 2.3
        advance, _, _ = text_metrics.get_text_width_height_descent(label_word + " ", word_props, False)
        axis.plot(
            [swatch_left, swatch_mid, swatch_right],
            [swatch_y, swatch_y, swatch_y],
            color=item_color,
            linestyle="-",
            linewidth=line_width,
            marker="o",
            markevery=[1],
            markersize=3.0,
            markerfacecolor=item_color,
            markeredgecolor=item_color,
            markeredgewidth=0.2,
            zorder=4,
        )
        legend_text(word_x, label_word, item_color, item_weight)
        legend_text(word_x + advance, value_text, weight=item_weight)
