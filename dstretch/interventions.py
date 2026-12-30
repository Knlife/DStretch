"""Fixed-prefix statistics for Appendix F."""

import csv
from pathlib import Path

import numpy as np


ARMS = ("M1", "M4", "M5", "M6", "M7c")
FULL_ARMS = ("M0", "M1", "M2", "M3", "M4", "M5", "M6", "M7c")
READOUT = {"C": "independent_off", "D": "shared_off"}


def _references(rows):
    questions = sorted({row["question_id"] for row in rows})
    lookup = {question: index for index, question in enumerate(questions)}
    lengths = [max(0, len(row["output_ids"]) - 1) for row in rows]
    groups = np.repeat(np.array([lookup[row["question_id"]] for row in rows], dtype=int), lengths)
    truth = np.full((sum(lengths), 14), -1, dtype=np.int64)
    start = 0
    for row, length in zip(rows, lengths, strict=True):
        tokens = row["output_ids"][1:]
        for offset in range(min(length, 14)):
            truth[start:start + length - offset, offset] = tokens[offset:]
        start += length
    return truth, groups, len(questions)


def _interval(weights, totals, differences):
    """Drop resamples with no eligible starts. Empty intervals become blank CSV cells."""
    denominators = weights @ totals
    valid = denominators > 0
    if not valid.any():
        return [(None, None)] * differences.shape[1]
    rates = 100 * (weights @ differences)[valid] / denominators[valid, None]
    return np.percentile(rates, [2.5, 97.5], axis=0).T


def _write(path, records):
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(records[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(records)


def summarize(rows, predictions, matched, output, draws=20000, seed=980406, *, model=None):
    """Write one model's Appendix F tables into output.

    Each prediction row follows one anchor in output_ids, omitting the final
    token. All arms share seven native predictions. Supply M0 (Full Stretch
    with zero delay), M2 (mask) and M3 (raw slot six) together or omit all
    three. DSpark's independent_off and shared_off appear as C and D.
    Pass model to include the size in the
    label, e.g. spark-4b. Empty cohorts retain zero counts and blank rates.
    """
    if draws < 1:
        raise ValueError("draws must be positive")
    spark = any(key in predictions for key in READOUT.values())
    arms = FULL_ARMS if any(arm in predictions for arm in ("M0", "M2", "M3")) else ARMS
    keys = {arm: arm for arm in arms}
    if spark:
        keys.update(READOUT)
    if set(predictions) != set(keys.values()):
        raise ValueError(f"Expected prediction arms {list(keys.values())}")
    model = model or ("spark" if spark else "b7")
    truth, groups, count = _references(rows)
    matched = np.asarray(matched)
    if matched.shape != (len(truth),) or matched.dtype != np.bool_:
        raise ValueError("matched must be a boolean vector with one entry per anchor")
    native = predictions["M1"][:, :7]
    for arm, values in predictions.items():
        if values.shape != truth.shape or not np.issubdtype(values.dtype, np.integer):
            raise ValueError(f"{arm} must be an integer array of shape {truth.shape}")
        if not np.array_equal(values[:, :7], native):
            raise ValueError(f"{arm} differs from M1 on the native prefix")

    available = (truth[:, 7] >= 0) & (native == truth[:, :7]).all(axis=1)
    complete = available & (truth[:, 13] >= 0)
    weights = np.random.default_rng(seed).multinomial(
        count, np.full(count, 1 / count), draws
    ).astype(float) if count else np.empty((draws, 0))
    totals = np.bincount(groups[complete], minlength=count)
    hits = {
        arm: predictions[key][complete, 7:] == truth[complete, 7:]
        for arm, key in keys.items()
    }
    positions = []
    lengths = []
    by_question = {}
    for arm, correct in hits.items():
        baseline = hits["M1"]
        selected = groups[complete]
        if arm == "M6":
            correct = correct[matched[complete]]
            baseline = baseline[matched[complete]]
            selected = groups[complete & matched]
        starts = len(correct)
        accepted = np.logical_and.accumulate(correct, axis=1).sum(axis=0)
        baseline_accepted = np.logical_and.accumulate(baseline, axis=1).sum(axis=0)
        by_question[arm] = np.zeros((count, 7), dtype=np.int64)
        np.add.at(by_question[arm], selected, correct)
        reference = np.zeros_like(by_question[arm])
        np.add.at(reference, selected, baseline)
        denominator = np.bincount(selected, minlength=count)
        bounds = _interval(weights, denominator, by_question[arm] - reference)
        subset = "matched" if arm == "M6" else "all"
        for offset, (low, high) in enumerate(bounds):
            matches = correct[:, offset].sum()
            base = baseline[:, offset].sum()
            positions.append(dict(
                model=model, cohort="complete", arm=arm, position=offset + 8,
                subset=subset, starts=starts, correct=matches, accepted=accepted[offset],
                baseline=base, accuracy_pct=100 * matches / starts if starts else None,
                delta_pp=100 * (matches - base) / starts if starts else None,
                low_pp=low, high_pp=high, baseline_accepted=baseline_accepted[offset],
            ))
        passed = accepted.sum()
        base_passed = baseline_accepted.sum()
        lengths.append(dict(
            model=model, arm=arm, cohort="complete", subset=subset, starts=starts,
            accepted=passed, baseline_accepted=base_passed,
            tau_ext=passed / starts if starts else None,
            baseline_ext=base_passed / starts if starts else None,
            delta_ext=(passed - base_passed) / starts if starts else None,
        ))

    repetition = []
    repeat_arms = ("M1", "M5", "C", "D", "truth") if spark else ("M1", "M5", "truth")
    for cohort, eligible in (("complete", complete), ("available", available)):
        starts = int(eligible.sum())
        for arm in repeat_arms:
            tokens = truth if arm == "truth" else predictions[keys[arm]]
            repeats = int((tokens[eligible, 7] == native[eligible, 6]).sum())
            repetition.append(dict(
                model=model, cohort=cohort, arm=arm, starts=starts, repeats=repeats,
                repeat_pct=100 * repeats / starts if starts else None,
            ))

    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    _write(output / "fixed-positions.csv", positions)
    _write(output / "extension-length.csv", lengths)
    _write(output / "repetition.csv", repetition)
    if spark:
        markov = by_question["M1"] - by_question["M5"]
        base = by_question["C"] - by_question["D"]
        effects = []
        starts = int(complete.sum())
        for contrast, difference in (("markov", markov), ("base", base),
                                     ("interaction", base - markov)):
            for offset, (low, high) in enumerate(_interval(weights, totals, difference)):
                effects.append(dict(
                    model=model, cohort="complete", position=offset + 8, metric="hit_loss",
                    starts=starts, contrast=contrast,
                    estimate_pp=100 * difference[:, offset].sum() / starts if starts else None,
                    low_pp=low, high_pp=high,
                ))
        effects.sort(key=lambda record: record["position"])
        _write(output / "phase-effects.csv", effects)
