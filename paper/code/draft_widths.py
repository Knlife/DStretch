"""Render the three width comparisons."""

from pathlib import Path

import matplotlib as mpl

from mask_panel import INK, layouts
from training_widths import width_figures


CODE = Path(__file__).resolve().parent


if __name__ == "__main__":
    with mpl.rc_context({"font.family": "Liberation Serif", "pdf.fonttype": 42, "text.color": INK,
                         "axes.labelcolor": INK, "axes.labelsize": 9, "axes.labelpad": 3,
                         "xtick.color": INK, "ytick.color": INK, "legend.fontsize": 8.5,
                         "legend.frameon": False, "legend.borderaxespad": 0, "legend.borderpad": 0,
                         "legend.handletextpad": 0.45}):
        layouts().savefig(CODE.parent / "figure/mask-widths.pdf", metadata={"CreationDate": None, "ModDate": None})
    with mpl.rc_context({"pdf.fonttype": 42}):
        for stem, figure in width_figures().items():
            figure.savefig(CODE.parent / f"figure/{stem}.pdf", metadata={"CreationDate": None, "ModDate": None})
