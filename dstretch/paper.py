"""Check the paper's main comparisons from anonymous conversation counts and aggregate CSVs."""

from collections import Counter
import csv
from pathlib import Path

import numpy as np

from .replay import domain_means


PAPER = Path(__file__).resolve().parents[1] / "paper"
LABELS = {"spark-4b": "DSpark 4B", "b7-4b": "DFlash 4B", "spark-8b": "DSpark 8B", "b7-8b": "DFlash 8B"}


def records(name):
    if not (PAPER / name).is_file():
        raise FileNotFoundError(f"Missing paper/{name}. Run from the source checkout with pip install -e .")
    with (PAPER / name).open(newline="") as stream:
        return list(csv.DictReader(stream))


def main_results():
    data = records("conversations.csv")
    table = {row["model"]: row for row in records("code/main-results.csv")}
    sweep = {(row["model"], row["arm"]): row for row in records("code/mask-sweep.csv")}
    arms = ("native", "plain7", "causal7")
    print("Mean acceptance length       Native    Naive   DStretch   vs Native (95% CI)    vs Naive")
    for model, label in LABELS.items():
        subset = [dict(row, question_id=index) for index, row in enumerate(data) if row["model"] == model]
        if sorted(Counter(row["domain"] for row in subset).values()) != [80] * 11:
            raise ValueError(f"Expected 80 conversations in each domain for {model}")
        counts = np.array([[[int(row[f"{arm}_{field}"]) for field in ("rounds", "accepted")]
                            for arm in arms] for row in subset])
        samples, domains = domain_means(subset, counts, draws=20000)
        native, naive, stretched = samples[0]
        gains = 100 * (samples[:, 2] / samples[:, 0] - 1)
        low, high = np.percentile(gains[1:], [2.5, 97.5])
        expected = [float(table[model][key]) for key in ("native", "extended", "gain", "low", "high")]
        np.testing.assert_allclose([native, stretched, gains[0], low, high], expected, atol=1e-9)
        np.testing.assert_allclose(samples[0], [float(sweep[model, arm]["tau_round"]) for arm in arms])
        if not all(values[2] > values[0] for values in domains.values()):
            raise ValueError(f"Domain-level result disagrees for {model}")
        print(f"{label:<28}{native:6.3f}   {naive:6.3f}   {stretched:7.3f}"
              f"    {gains[0]:5.2f}% [{low:.2f}, {high:.2f}]   {100*(stretched/naive-1):6.2f}%")


def training():
    curves = {(row["family"], int(row["trained_width"]), int(row["physical_width"])): float(row["tau_round"])
              for row in records("code/training-curves.csv")}
    times = {(row["family"], int(row["width"])): (float(row["forward_seconds"]) + float(row["reverse_seconds"])) / 2
             for row in records("code/training-cost.csv")}
    print("\nSelf-trained checkpoints: acceptance at seven proposals and time per training update")
    for family in ("dspark", "dflash"):
        for width in (4, 5):
            ratio = curves[family, width, 7] / curves[family, 7, 7]
            saving = 100 * (1 - times[family, width] / times[family, 7])
            print(f"{family:7} {width}+{7-width}: {100*(ratio-1):+.2f}% vs b7, {saving:.2f}% less time/update")


def diagnostics():
    prefix = next(row for row in records("code/prefix-tradeoff.csv")
                  if row["model"] == "spark-4b" and row["arm"] == "plain7")
    recovery = 100 * int(prefix["added"]) / -int(prefix["native_change"])
    print(f"\nNaive 7+7, DSpark 4B: added matches offset {recovery:.2f}% of the native loss.")
    data = records("code/fixed-positions.csv")
    print("Conditional accepted extension length, change in tokens vs matched slot-7 baseline:")
    for model, label in LABELS.items():
        changes = []
        for arm, name in (("M4", "slot6-RMS"), ("M6", "other"), ("M5", "shared"), ("M7c", "no-native")):
            group = [row for row in data if row["model"] == model and row["arm"] == arm]
            if sorted(int(row["position"]) for row in group) != list(range(8, 15)):
                raise ValueError(f"Incomplete curve for {model}/{arm}")
            total = sum(int(row["accepted"]) - int(row["baseline_accepted"]) for row in group)
            changes.append(f"{name} {total/int(group[0]['starts']):+.3f}")
        print(f"{label}: " + ", ".join(changes))


if __name__ == "__main__":
    main_results()
    training()
    diagnostics()
