"""Greedy verification over saved prefix matches, independent of the model backend."""

from collections import defaultdict

import numpy as np


def trajectory(hits):
    """Indices visited by one independent replay. Count the bonus even on the last step."""
    visits = []
    start = 0
    while start < len(hits):
        visits.append(start)
        accepted = int(hits[start])
        if not 0 <= accepted <= len(hits) - start:
            raise ValueError("Invalid prefix length for this response")
        start += 1 + accepted
    return np.array(visits, dtype=np.int64)


def counts(rows, offsets, hits):
    """Return [request, arm, (rounds, accepted)] and native-trajectory start indices."""
    sizes = np.array([len(row["output_ids"]) - 1 for row in rows])
    if not np.array_equal(offsets, np.cumsum([0, *sizes])):
        raise ValueError("The archive does not match the reference lengths")
    remaining = np.repeat(offsets[1:], sizes) - np.arange(offsets[-1])
    totals = np.zeros((len(rows), len(hits), 2), dtype=np.int64)
    native = []
    for column, (name, values) in enumerate(hits.items()):
        if values.shape != remaining.shape or np.any(values < 0) or np.any(values > remaining):
            raise ValueError(f"Invalid match lengths: {name}")
        for index, (start, end) in enumerate(zip(offsets[:-1], offsets[1:])):
            visits = start + trajectory(values[start:end])
            totals[index, column] = len(visits), values[visits].sum()
            if name == "native":
                native.append(visits)
    return totals, np.concatenate(native) if native else np.empty(0, dtype=int), remaining


def domain_means(rows, totals, draws=0, seed=980406, *, trained=False):
    """Pair all arms within a conversation. Bootstrap inside domain and source."""
    groups = defaultdict(lambda: defaultdict(dict))
    for row, values in zip(rows, totals, strict=True):
        bucket = groups[row["domain"]][row.get("source", "base")]
        question = row["question_id"]
        bucket[question] = bucket.get(question, 0) + values
    estimates = np.zeros((draws + 1, totals.shape[1]))
    by_domain = {}
    retained_rng = np.random.default_rng(seed)
    for index, domain in enumerate(sorted(groups)):
        samples = np.zeros((draws + 1, *totals.shape[1:]))
        strata = groups[domain]
        for source in sorted(strata):
            bucket = strata[source]
            values = np.stack([bucket[question] for question in sorted(bucket)])
            samples[0] += values.sum(axis=0)
            if draws:
                part = int(source == "hle")
                rng = retained_rng if trained and part == 0 else np.random.default_rng([seed, index, part])
                size = len(values)
                weights = rng.multinomial(size, np.full(size, 1 / size), size=draws)
                flat = values.reshape(size, -1).astype(float)
                samples[1:] += (weights @ flat).reshape(samples[1:].shape)
        rounds, accepted = samples.transpose(2, 0, 1)
        if not rounds[0].all():
            raise ValueError(f"No verification rounds in {domain}")
        means = 1 + np.divide(accepted, rounds, out=np.full_like(accepted, np.nan), where=rounds > 0)
        by_domain[domain] = means[0]
        estimates += means / len(groups)
    return estimates, by_domain


def prefix_diagnostics(rows, offsets, hits, native, remaining):
    """Figures 1–3 and Table 5 use shared starts, not each arm's own trajectory."""
    groups = np.repeat([row["domain"] for row in rows], np.diff(offsets))
    eligible = native[remaining[native] >= 15]
    original = hits["native"]
    for domain in [*sorted(set(groups)), "pooled"]:
        starts = eligible if domain == "pooled" else eligible[groups[eligible] == domain]
        visits = native if domain == "pooled" else native[groups[native] == domain]
        full = original[starts] == 7
        joint = full & (hits["plain1"][starts] == 8)
        yield dict(metric="rounds", domain=domain, rounds=len(visits),
                   full=int((original[visits] == 7).sum()), eligible=len(starts),
                   native_seven=int(full.sum()), both_eight=int(joint.sum()))
    for extra in range(8):
        arm = f"plain{extra}" if extra else "native"
        values = hits[arm][eligible]
        for position in range(1, 8 + extra):
            yield dict(metric="prefix", arm=arm, position=position, starts=len(eligible),
                       kept=int((values >= position).sum()))
    for arm in ("plain7", "chain7", "layer0_7", "causal7"):
        for position in range(1, 8):
            cohort = eligible[original[eligible] >= position]
            yield dict(metric="native_retention", arm=arm, position=position, starts=len(cohort),
                       kept=int((hits[arm][cohort] >= position).sum()))
    for position in range(8, 14):
        good = (hits["plain6"][eligible] >= position) & (hits["causal6"][eligible] >= position)
        good &= (hits["plain7"][eligible] >= 7) & (hits["causal7"][eligible] >= 7)
        for arm in ("plain7", "causal7"):
            yield dict(metric="extension_retention", arm=arm, position=position,
                       starts=int(good.sum()), kept=int((hits[arm][eligible[good]] >= position).sum()))
    for arm in ("plain7", "chain7", "causal7"):
        yield dict(metric="exchange", arm=arm, starts=len(eligible),
                   loss=int(original[eligible].sum()) - int(hits[arm][eligible].clip(max=7).sum()),
                   gain=int(np.maximum(hits[arm][eligible].astype(int) - 7, 0).sum()))
    for arm in ("plain7", "causal7"):
        same = np.minimum(hits[arm], 7) == original
        yield dict(metric="unchanged", arm=arm, starts=len(same), kept=int(same.sum()))


def delayed_positions(hits, correct, remaining):
    """Separate intersections for delays and for initializations (Figures 9 and 10)."""
    groups = {"delay": [f"e7_d{depth}" for depth in range(5)],
              "init": ["e7_d2", "init_copy6", "init_mask"]}
    for group, names in groups.items():
        common = (remaining >= 14) & (hits["native"] == 7)
        for name in names:
            common &= hits[name] >= 7
        for name in names:
            for index in range(7):
                yield dict(group=group, arm=name, position=index + 8, starts=int(common.sum()),
                           correct=int(correct[name][common, index].sum()),
                           accepted=int((hits[name][common] >= index + 8).sum()))
