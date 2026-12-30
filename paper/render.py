"""Render the paper figures and tables from the released aggregate measurements."""

import os
from pathlib import Path
import subprocess
import sys


ROOT = Path(__file__).resolve().parent
SCRIPTS = ("overview", "prefix_tradeoff", "attention_masks", "draft_widths", "attention_boundary",
           "delayed_stretch", "extension_positions", "delay_controls", "result_tables")


if __name__ == "__main__":
    os.environ.setdefault("MPLBACKEND", "Agg")
    for folder in ("figure", "table"):
        (ROOT / folder).mkdir(exist_ok=True)
    for name in SCRIPTS:
        print(name, flush=True)
        subprocess.run([sys.executable, "-B", ROOT / "code" / f"{name}.py"], check=True, cwd=ROOT)
    for folder, pattern in (("figure", "*.pdf"), ("table", "*.tex")):
        print(f"{folder}/: {len(list((ROOT / folder).glob(pattern)))} files")
