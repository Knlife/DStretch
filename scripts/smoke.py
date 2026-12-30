"""Run packed inference, greedy verification and all measurement families on tiny CPU models."""

from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch
from transformers import Qwen3Config, Qwen3ForCausalLM

from dstretch.collect import collect, fixed_predictions
from dstretch.generate import generate
from dstretch.interventions import summarize
from dstretch.masks import attention_mask
from dstretch.model import Qwen3DSparkModel, context, load_models, propose
from dstretch.replay import counts, delayed_positions, prefix_diagnostics


def config(layers, **kwargs):
    return Qwen3Config(vocab_size=64, hidden_size=32, intermediate_size=64,
                       num_hidden_layers=layers, num_attention_heads=4, num_key_value_heads=2,
                       head_dim=8, max_position_embeddings=128, attention_dropout=0.0,
                       attn_implementation="sdpa", **kwargs)


def tiny_pair(folder, rank):
    config_draft = config(5, block_size=7, target_layer_ids=[0, 1], num_target_layers=2,
                          mask_token_id=63, num_anchors=4, enable_confidence_head=False,
                          markov_rank=rank, markov_head_type="vanilla")
    target = Qwen3ForCausalLM(config(2)).eval()
    draft = Qwen3DSparkModel(config_draft).eval()
    target.save_pretrained(folder / "target")
    draft.save_pretrained(folder / "draft")
    return load_models(folder / "target", folder / "draft", "cpu")


@torch.inference_mode()
def check(folder, rank):
    target, draft = tiny_pair(folder, rank)
    ids = torch.tensor([5, 17, 2, 19, 8, 20, 7, 17, 2, 19, 8, 22])
    anchors = torch.tensor([3, 6])
    wide = attention_mask(7, 7)
    assert wide[:7, :7].all() and not wide[:7, 7:].any()
    assert wide[7:, :7].all() and torch.equal(wide[7:, 7:], torch.ones(7, 7, dtype=torch.bool).tril())
    cache = context(target, draft, ids, replay=True)
    original = propose(draft, ids, anchors, cache, wide)
    altered = ids.clone()
    altered[7:] += 1
    replacement = context(target, draft, altered, replay=True)
    assert torch.equal(propose(draft, altered, anchors, replacement, wide), original)
    greedy = ids
    for _ in range(12):
        token = target(input_ids=greedy[None], use_cache=False).logits[0, -1:].argmax(-1)
        greedy = torch.cat((greedy, token))
    for delay in (0, 2):
        actual, _ = generate(target, draft, ids, max_tokens=12, delay=delay)
        assert actual == greedy[len(ids):].tolist()

    rows = [dict(question_id=str(index), domain="example", turn=0, input_ids=[5, 17, 2 + index],
                 output_ids=list(range(1, 20))) for index in range(2)]
    offsets = np.array([0, 18, 36])
    for suite in ("main", "masks", "boundary", "trained", "delay"):
        hits, correct = collect(target, draft, rows, suite, chunk=8)
        _, native, remaining = counts(rows, offsets, hits)
        if suite == "masks":
            assert len(list(prefix_diagnostics(rows, offsets, hits, native, remaining))) > 100
        if suite == "delay":
            assert len(list(delayed_positions(hits, correct, remaining))) == 56
    predictions, matched = fixed_predictions(target, draft, rows, chunk=8)
    assert matched.all()
    summarize(rows, predictions, matched, folder, draws=20)
    assert (folder / "phase-effects.csv").exists() == bool(rank)
    print(f"Passed: {'DSpark' if rank else 'DFlash'}")


if __name__ == "__main__":
    torch.manual_seed(1234)
    torch.set_num_threads(1)
    for rank in (0, 8):
        with TemporaryDirectory() as directory:
            check(Path(directory), rank)
