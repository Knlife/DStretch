"""Measure candidate blocks once, then replay independent greedy trajectories on CPU."""

import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np

from .replay import counts, delayed_positions, domain_means, prefix_diagnostics


def write_csv(path, records):
    rows = list(records)
    fields = list(dict.fromkeys(field for row in rows for field in row))
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def read_references(path):
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    questions = {}
    turns = set()
    for row in rows:
        key = row["question_id"], row["turn"]
        group = row["domain"], row.get("source", "base")
        if key in turns or group != questions.setdefault(key[0], group):
            raise ValueError(f"Duplicate turn or inconsistent conversation: {key}")
        turns.add(key)
        if not row["input_ids"] or not row["output_ids"]:
            raise ValueError(f"Missing prompt or response for {key}")
    if not any(len(row["output_ids"]) > 1 for row in rows):
        raise ValueError("No anchors to evaluate")
    return rows


def measure(args, rows, digest):
    from .collect import collect, fixed_predictions
    from .model import load_models

    target, draft = load_models(args.target, args.draft, args.device)
    family = "spark" if draft.markov_head is not None else "b7"
    size = {2560: "4b", 4096: "8b"}.get(target.config.hidden_size, "other")
    metadata = dict(suite=args.suite, references=digest, native=draft.block_size,
                    model=f"{family}-{size}", chunk=args.chunk, checkpoint=Path(args.draft).name)
    if args.suite == "fixed":
        predictions, matched = fixed_predictions(target, draft, rows, args.chunk)
        arrays = dict(matched=matched, **predictions)
    else:
        hits, correct = collect(target, draft, rows, args.suite, args.chunk)
        offsets = np.cumsum([0] + [len(row["output_ids"]) - 1 for row in rows])
        arrays = dict(offsets=offsets, **hits, **{f"correct_{key}": values for key, values in correct.items()})
    with (args.output / "measurements.npz").open("xb") as stream:
        np.savez_compressed(stream, metadata=json.dumps(metadata), **arrays)


def load(folder, digest):
    with np.load(folder / "measurements.npz", allow_pickle=False) as archive:
        metadata = json.loads(str(archive["metadata"]))
        if metadata["references"] != digest:
            raise ValueError("Replay requires the exact original reference file")
        arrays = {key: archive[key] for key in archive.files if key != "metadata"}
    return metadata, arrays


def retained_gain(value, native, full):
    """Share of the full seven-position gain, undefined when full and native tie."""
    return 100 * (value - native) / (full - native) if full != native else None


def report(rows, offsets, hits, correct, suite, output, draws):
    totals, native, remaining = counts(rows, offsets, hits)
    means, domains = domain_means(rows, totals, draws, trained=suite == "trained")
    names = list(hits)
    lengths = dict(zip(names, means[0], strict=True))
    reference = "self_b7" if "self_b7" in names else "native"
    results = []
    for index, name in enumerate(names):
        rounds, accepted = totals[:, index].sum(axis=0)
        row = dict(arm=name, rounds=rounds, accepted=accepted, tau=lengths[name])
        if suite == "delay" and name.startswith("e7_d"):
            depth = int(name.removeprefix("e7_d"))
            row["total_saved_pct"] = 100 * (7 * depth) / (14 * 5)
            row["retention_pct"] = retained_gain(lengths[name], lengths["native"], lengths["e7_d0"])
        if suite == "masks" and (name == "native" or name.startswith("causal")):
            row["fraction_pct"] = retained_gain(lengths[name], lengths["native"], lengths["causal7"])
        for baseline in (reference, "plain7", "plain3" if suite == "trained" else None):
            if baseline not in hits:
                continue
            gain = 100 * (means[:, index] / means[:, names.index(baseline)] - 1)
            key = f"gain_vs_{baseline}_pct"
            row[key] = gain[0]
            if draws:
                row[key + "_low"], row[key + "_high"] = np.nanpercentile(gain[1:], [2.5, 97.5])
        results.append(row)
        print(f"{name:>14}  rounds={rounds:>7}  tau={row['tau']:.5f}")
    write_csv(output / "summary.csv", results)
    write_csv(output / "domains.csv", [dict(domain=domain, **dict(zip(names, values, strict=True)))
                                       for domain, values in domains.items()])
    if suite == "masks":
        write_csv(output / "prefixes.csv", prefix_diagnostics(rows, offsets, hits, native, remaining))
    if suite == "delay":
        write_csv(output / "positions.csv", delayed_positions(hits, correct, remaining))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--target", type=Path)
    parser.add_argument("--draft", type=Path)
    parser.add_argument("--references", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--suite", choices=("main", "masks", "boundary", "trained", "delay", "fixed"))
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--chunk", type=int, help="Anchors per batch (64 for boundary, otherwise 96)")
    parser.add_argument("--draws", type=int, default=20000)
    parser.add_argument("--replay", action="store_true", help="Read measurements.npz in --output, without models")
    parser.add_argument("--baseline", type=Path, help="Results of the same family's self-trained b7 run")
    args = parser.parse_args()
    if args.chunk is None:
        args.chunk = 64 if args.suite == "boundary" else 96
    if args.chunk < 1 or args.draws < 1:
        parser.error("--chunk and --draws must be positive")
    rows = read_references(args.references)
    digest = hashlib.sha256(args.references.read_bytes()).hexdigest()
    if not args.replay:
        if not args.draft or not args.target:
            parser.error("provide --target and --draft for inference")
        args.suite = args.suite or "main"
        if (args.output / "measurements.npz").exists():
            parser.error("output contains existing measurements; use --replay or a fresh folder")
        args.output.mkdir(parents=True, exist_ok=True)
        measure(args, rows, digest)
    metadata, arrays = load(args.output, digest)
    suite = metadata["suite"]
    if args.suite and args.suite != suite:
        parser.error("the selected suite does not match the saved run")
    if args.baseline:
        base, saved = load(args.baseline, digest)
        if (suite != "trained" or base["suite"] != "trained" or base["native"] != 7
                or base["model"] != metadata["model"] or not np.array_equal(arrays["offsets"], saved["offsets"])):
            parser.error("expected a paired --suite trained run with the same architecture at width seven")
        arrays["self_b7"] = saved["native"]
    if suite == "fixed":
        from .interventions import summarize
        matched = arrays.pop("matched")
        summarize(rows, arrays, matched, args.output, args.draws, model=metadata["model"])
    else:
        offsets = arrays.pop("offsets")
        correct = {key[8:]: arrays.pop(key) for key in list(arrays) if key.startswith("correct_")}
        report(rows, offsets, arrays, correct, suite, args.output, args.draws)


if __name__ == "__main__":
    main()
