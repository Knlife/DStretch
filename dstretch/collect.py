"""Collect all possible starts once, including those skipped by greedy verification."""

from dataclasses import dataclass

import numpy as np
import torch

from .masks import attention_mask
from .model import boundary_proposals, context, features, propose


@dataclass(frozen=True)
class Arm:
    width: int
    mask: str = "causal"
    delay: int = 0
    init: str = "last"
    first_only: bool = False
    boundary: int | None = None


def design(suite, native):
    if suite == "trained":
        arms = {"native": Arm(native)}
        arms.update({f"causal{extra}": Arm(native + extra) for extra in range(1, 6)})
        if native == 4:
            arms["plain3"] = Arm(7, "plain")
        return arms
    if native != 7:
        raise ValueError("The published-model suites require a seven-token checkpoint")
    if suite == "boundary":
        return {f"span{span}": Arm(14, boundary=span) for span in range(1, 15)}
    arms = {"native": Arm(7)}
    if suite == "main":
        arms.update(plain7=Arm(14, "plain"), causal7=Arm(14))
    elif suite == "masks":
        for extra in range(8):
            width = native + extra
            arms[f"fullcausal{width}"] = Arm(width, "fullcausal")
            if extra:
                for mask in ("plain", "chain", "causal"):
                    arms[f"{mask}{extra}"] = Arm(width, mask)
        arms["layer0_7"] = Arm(14, "chain", first_only=True)
    elif suite == "delay":
        arms.update({f"e7_d{depth}": Arm(14, delay=depth) for depth in range(5)})
        arms.update(init_copy6=Arm(14, delay=2, init="previous"), init_mask=Arm(14, delay=2, init="mask"))
    else:
        raise ValueError(f"Unknown suite {suite}")
    return arms


def donor_indices(rows):
    """Nearest absolute position with the same anchor token, in a different conversation."""
    lengths = [len(row["output_ids"]) - 1 for row in rows]
    tokens = np.concatenate([row["output_ids"][:-1] for row in rows])
    positions = np.concatenate([len(row["input_ids"]) + np.arange(count)
                                for row, count in zip(rows, lengths, strict=True)])
    questions = np.repeat([row["question_id"] for row in rows], lengths)
    indices = np.arange(len(tokens))
    order = np.lexsort((indices, positions, tokens))
    boundary = ((questions[order[1:]] != questions[order[:-1]]) |
                (tokens[order[1:]] != tokens[order[:-1]]))
    left = np.maximum.accumulate(np.where(np.r_[True, boundary], indices - 1, -1))
    right = np.minimum.accumulate(np.where(np.r_[boundary, True], indices + 1, len(order))[::-1])[::-1]
    distances = np.full(len(indices), np.inf)
    donors = np.full(len(indices), -1)
    for neighbor in (left, right):
        other = order[neighbor.clip(0, len(order) - 1)]
        gap = abs(positions[other] - positions[order])
        valid = (tokens[other] == tokens[order]) & (questions[other] != questions[order]) & (gap < distances)
        donors[order[valid]] = other[valid]
        distances[valid] = gap[valid]
    return donors


def batches(target, draft, rows, chunk, *, boundary=False):
    device = next(draft.parameters()).device
    offset = 0
    for row in rows:
        if len(row["output_ids"]) == 1:
            continue
        prompt = len(row["input_ids"])
        ids = torch.tensor(row["input_ids"] + row["output_ids"], device=device)
        cache = features(target, draft, ids) if boundary else context(target, draft, ids, replay=True)
        for anchors in torch.arange(prompt, len(ids) - 1, device=device).split(chunk):
            region = slice(offset, offset + len(anchors))
            yield region, ids, anchors, cache
            offset += len(anchors)


@torch.inference_mode()
def collect(target, draft, rows, suite, chunk):
    native = draft.block_size
    arms = design(suite, native)
    device = next(draft.parameters()).device
    layouts = {}
    for name, arm in arms.items():
        split = arm.boundary or native
        layouts[name] = attention_mask(split, arm.width - split, arm.mask, device=device)
    count = sum(len(row["output_ids"]) - 1 for row in rows)
    hits = {name: np.empty(count, dtype=np.uint8) for name in arms}
    correct = {name: np.empty((count, 7), dtype=bool) for name in arms
               if suite == "delay" and name != "native"}
    width = max(arm.width for arm in arms.values())
    for region, ids, anchors, cache in batches(target, draft, rows, chunk, boundary=suite == "boundary"):
        positions = anchors[:, None] + torch.arange(1, width + 1, device=device)
        truth = ids[positions.clamp(max=len(ids) - 1)].masked_fill(positions >= len(ids), -1)
        for name, arm in arms.items():
            if suite == "boundary":
                tokens = boundary_proposals(draft, ids, anchors, cache, layouts[name])
            else:
                tokens = propose(draft, ids, anchors, cache, layouts[name], delay=arm.delay,
                                 init=arm.init, first_layer_only=arm.first_only)
            matches = tokens == truth[:, :arm.width]
            hits[name][region] = matches.cumprod(dim=1).sum(dim=1).cpu().numpy()
            if name in correct:
                correct[name][region] = matches[:, native:].cpu().numpy()
    return hits, correct


@torch.inference_mode()
def fixed_predictions(target, draft, rows, chunk):
    """Reuse the same native token IDs for all interventions. Keep donor states on CPU."""
    if draft.block_size != 7:
        raise ValueError("Fixed-prefix interventions use a 7+7 layout")
    device = next(draft.parameters()).device
    donors = donor_indices(rows)
    native = attention_mask(7, 0, device=device)
    wide = attention_mask(7, 7, device=device)
    isolated = attention_mask(7, 7, "isolated", device=device)
    bank = torch.empty((len(donors), draft.config.hidden_size), dtype=draft.dtype, device="cpu")
    for region, ids, anchors, cache in batches(target, draft, rows, chunk):
        state = propose(draft, ids, anchors, cache, wide, delay=2, return_state=True)
        bank[region] = state.cpu()
    variants = {"M0": {"delay": 0}, "M1": {}, "M2": {"init": "mask"}, "M3": {"init": "previous"},
                "M4": {"init": "rms"}, "M5": {"shared_phase": True},
                "M6": {"init": "foreign"}, "M7c": {"layout": isolated}}
    if draft.markov_head is not None:
        variants.update(independent_off={"markov": False}, shared_off={"markov": False, "shared_phase": True})
    predictions = {name: np.empty((len(donors), 14), dtype=np.int32) for name in variants}
    for region, ids, anchors, cache in batches(target, draft, rows, chunk):
        fixed = propose(draft, ids, anchors, cache, native)
        source = donors[region]
        indices = np.where(source >= 0, source, np.arange(region.start, region.stop))
        foreign = bank[indices].to(device)
        for name, options in variants.items():
            parameters = {"layout": wide, "delay": 2, "fixed": fixed, **options}
            if name == "M6":
                parameters["foreign"] = foreign
            tokens = propose(draft, ids, anchors, cache, **parameters)
            predictions[name][region] = tokens.cpu().numpy()
    return predictions, donors >= 0
