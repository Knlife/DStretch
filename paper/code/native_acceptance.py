import matplotlib as mpl
import matplotlib.patches
import numpy as np


@mpl.rc_context({"hatch.linewidth": 0.58})
def draw_domains(figure, names, first, second, more_first, more_second, labels):
    figure.clf()
    figure.set_facecolor("white")
    font, ink, ac = "Liberation Serif", "0.1", "0.2"
    tk = dict(fontsize=8, fontfamily=font, color=ink)
    positions = np.arange(len(names))
    ax = figure.add_axes([0.145, 0.24, 0.835, 0.65], facecolor="white")
    ax.set_axisbelow(True)
    for off, vals, subs, fc, dc, lbl in (
        (-0.195, first, more_first, "#1C4B78", "white", labels[0]),
        (0.195, second, more_second, "#9BC2E5", "#0B2239", labels[1]),
    ):
        ax.bar(positions + off, vals, 0.37, color=fc, lw=0, label=lbl, zorder=2)
        for center, height in zip(positions + off, subs):
            bounds = (center - 0.129, 0), 0.258, height
            ax.add_patch(mpl.patches.Rectangle(*bounds, fc="none", ec=dc, hatch="////", lw=0, zorder=3))
            ax.add_patch(mpl.patches.Rectangle(*bounds, fc="none", ec=dc, lw=0.74, ls=(0, (2.7, 1.9)), zorder=3))
    ymax = 45
    yt = range(0, ymax + 1, 20 if ymax > 60 else 10)
    ax.set(xlim=(-0.6, positions[-1] + 0.6), ylim=(0, ymax), yticks=yt, xticks=positions)
    ax.set_yticklabels([str(tick) for tick in yt], **tk)
    ax.set_xticklabels(names, rotation=45, ha="right", va="top", rotation_mode="anchor", **tk)
    ax.set_ylabel("Full acceptance (%)", fontsize=9, fontfamily=font, color=ink, labelpad=3)
    ax.xaxis.grid(False)
    ax.yaxis.grid(True, color="#DCE3EA", lw=0.6, zorder=0)
    ax.tick_params(length=2.5, width=0.7, pad=2, color=ac)
    for side, spine in ax.spines.items():
        spine.set(visible=side in ("left", "bottom"), color=ac, lw=0.8, zorder=4)
    ax.legend(
        loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=2, frameon=False,
        handlelength=1.2, handletextpad=0.4, columnspacing=1.2, borderpad=0,
        labelcolor=ink, prop={"family": font, "size": 8},
    )
    return ax
