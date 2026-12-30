"""Estimate major matrix FLOPs for one DeepSpec update.

Without inputs, use the paper's aggregate batch statistics. With --data, --target
and --output, rebuild the first batch on CPU. Supply --checkpoints in b4, b5, b7
order to time one update per width on one GPU. Repeat with --reverse on a second GPU.
"""

import argparse
import gc
import json
import os
from pathlib import Path
import sys
import tempfile
import time

from train import ANCHORS, BATCH, DIMENSIONS, FAMILIES, LAYERS, RUNTIME, WIDTHS, add_inputs, validate_inputs

REFERENCE = dict(tokens=520475, squared_lengths=1105619705, anchors=196822,
                 prefix_sum=137916924, labels=[784723, 979840, 1368776])


def summarize(bank):
    import torch

    lengths = [sample["input_ids"].size(1) for sample in bank]
    labels = torch.zeros(7, dtype=torch.long)
    for sample in bank:
        mask = sample["loss_mask"].flatten().bool()
        starts = sample["anchors"][sample["keep"]]
        positions = starts[:, None] + torch.arange(1, 8)
        valid = (positions < mask.numel()) & mask[positions.clamp_max(mask.numel() - 1)]
        labels += valid.cumprod(dim=1).sum(dim=0)
    return dict(tokens=sum(lengths), squared_lengths=sum(length**2 for length in lengths),
                anchors=sum(int(sample["keep"].sum()) for sample in bank),
                prefix_sum=sum(int(sample["anchors"][sample["keep"]].sum()) for sample in bank),
                labels=[int(labels[:width].sum()) for width in WIDTHS])


def estimate(batch, family, width):
    """Count two FLOPs per multiply-add and only visible attention pairs."""
    hidden = DIMENSIONS["hidden_size"]
    query = DIMENSIONS["num_attention_heads"] * DIMENSIONS["head_dim"]
    kv = DIMENSIONS["num_key_value_heads"] * DIMENSIONS["head_dim"]
    mlp = DIMENSIONS["intermediate_size"]
    vocab = DIMENSIONS["vocab_size"]
    layers = len(LAYERS)
    rank = 256 if family == "dspark" else 0
    tokens = batch["tokens"]
    rows = BATCH * ANCHORS * width
    pairs = width * (batch["prefix_sum"] + batch["anchors"] * width)
    weights = hidden * (2 * query + 2 * kv + 3 * mlp)
    terms = dict(
        target_linears=2 * 36 * tokens * weights,
        target_attention=2 * 36 * query * (batch["squared_lengths"] + tokens),
        fusion=4 * tokens * layers * hidden**2,
        context_kv=12 * layers * tokens * hidden * kv,
        draft_linears=6 * layers * rows * weights,
        draft_attention=12 * layers * query * pairs,
        draft_logits=4 * rows * hidden * vocab,
        teacher_logits=2 * rows * hidden * vocab,
        markov=6 * rows * rank * vocab,
        confidence=6 * rows * (hidden + rank) if rank else 0,
    )
    return dict(width=width, labels=batch["labels"][WIDTHS.index(width)], allocated_rows=rows,
                attention_pairs=pairs, flops=terms, major_pf=sum(terms.values()) / 1e15)


def first_batch(args):
    import torch
    from transformers import AutoTokenizer
    from deepspec.data.conversation_dataset import (
        JsonLineDataset, OnlineConversationCollator, _TokenCounter, _token_counts_cache_path,
    )
    from deepspec.modeling.dspark.common import sample_anchor_positions

    tokenizer = AutoTokenizer.from_pretrained(args.target, local_files_only=True)
    settings = dict(tokenizer=tokenizer, chat_template="qwen", max_length=4096, min_loss_tokens=14)
    records = JsonLineDataset([str(args.data)])
    counter_settings = dict(tokenizer=tokenizer, chat_template="qwen", max_length=4096)
    cache = Path(_token_counts_cache_path(records=records, **counter_settings))
    if cache.is_file():
        counts = torch.load(cache, map_location="cpu", weights_only=True)
    else:
        loader = torch.utils.data.DataLoader(records, batch_size=256, num_workers=args.workers,
                                             collate_fn=_TokenCounter(**counter_settings))
        counts = torch.cat(list(loader))
    eligible = torch.nonzero(counts[:, 1] >= 14).flatten()
    if len(eligible) < BATCH:
        raise ValueError("At least 512 eligible conversations are required.")
    order = torch.randperm(len(eligible), generator=torch.Generator().manual_seed(42))[:BATCH]
    collate = OnlineConversationCollator(**settings)
    torch.manual_seed(20261222)
    bank = []
    for index in eligible[order].tolist():
        sample = collate([records[index]])
        anchors, keep = sample_anchor_positions(seq_len=sample["input_ids"].size(1),
                                                loss_mask=sample["loss_mask"],
                                                num_anchors=ANCHORS, device="cpu")
        bank.append(dict(sample, anchors=anchors, keep=keep))
    records.close()
    return bank


def check_draft(path, family, width):
    config = json.loads((path / "config.json").read_text())
    spark = family == "dspark"
    expected = dict(DIMENSIONS, block_size=width, num_anchors=ANCHORS, num_hidden_layers=len(LAYERS),
                    target_layer_ids=LAYERS, markov_rank=256 if spark else 0, enable_confidence_head=spark)
    if config.get("block_causal") or any(config.get(key) != value for key, value in expected.items()):
        raise ValueError(f"Expected a bidirectional {family} b{width} checkpoint at {path}")
    if not (path / "model.safetensors").is_file():
        raise ValueError(f"Missing model.safetensors in {path}")
    return config


def time_update(path, family, width, teacher, bank):
    import torch
    from safetensors.torch import load_file
    from transformers import Qwen3Config
    from deepspec.data.target_forward import run_target_forward_with_hooks
    from deepspec.modeling.dspark import qwen3
    from deepspec.modeling.dspark.loss import compute_dspark_loss
    from deepspec.utils import BF16Optimizer, metrics

    config = Qwen3Config.from_dict(check_draft(path, family, width))
    config._attn_implementation = "flex_attention"
    model = qwen3.modeling.Qwen3DSparkModel(config).to(device="cuda", dtype=torch.bfloat16)
    initial = load_file(str(path / "model.safetensors"), device="cuda:0")
    model.load_state_dict(initial)
    model.requires_grad_(True)
    model.set_embedding_head_trainable(False)
    params = [param for param in model.parameters() if param.requires_grad]
    compiled = torch.compile(model.train(), dynamic=True)
    anchors = torch.empty((1, ANCHORS), device="cuda", dtype=torch.long)
    keep = torch.empty_like(anchors, dtype=torch.bool)
    spark = family == "dspark"

    def micro(sample):
        features = run_target_forward_with_hooks(target_model=teacher, input_ids=sample["input_ids"],
                                                 attention_mask=sample["attention_mask"], target_layer_ids=LAYERS)
        mask = sample["attention_mask"].unsqueeze(-1).to(features.target_hidden_states.dtype)
        anchors.copy_(sample["anchors"])
        keep.copy_(sample["keep"])
        output = compiled(input_ids=sample["input_ids"], loss_mask=sample["loss_mask"],
                          target_hidden_states=features.target_hidden_states * mask,
                          target_last_hidden_states=features.target_last_hidden_states * mask)
        loss = compute_dspark_loss(outputs=output, loss_decay_gamma=4., ce_loss_alpha=.1 if spark else 1.,
                                   l1_loss_alpha=.9 if spark else 0., confidence_head_alpha=float(spark))
        (loss / BATCH).backward()
        return loss.detach()

    original = qwen3.modeling.sample_anchor_positions
    qwen3.modeling.sample_anchor_positions = lambda **kwargs: (anchors, keep)
    try:
        lengths = [sample["input_ids"].size(1) for sample in bank]
        for index in (0, 1, 2, lengths.index(min(lengths)), lengths.index(max(lengths))):
            micro(bank[index])
        for attempt in range(3):
            metrics.reset()
            model.load_state_dict(initial)
            optimizer = BF16Optimizer(model, 6e-4, total_steps=26160, warmup_ratio=.04)
            for param in params:
                param.grad = torch.zeros_like(param)
            optimizer.step()
            graphs = torch._dynamo.utils.counters["stats"]["unique_graphs"]
            torch.cuda.synchronize()
            started = time.perf_counter()
            losses = [micro(sample) for sample in bank]
            norm = torch.nn.utils.clip_grad_norm_(params, 1.)
            optimizer.step()
            torch.cuda.synchronize()
            elapsed = time.perf_counter() - started
            if graphs == torch._dynamo.utils.counters["stats"]["unique_graphs"]:
                return dict(seconds=elapsed, loss=torch.stack(losses).mean().item(), grad_norm=norm.item(),
                            attempts=attempt + 1)
            del optimizer
        raise RuntimeError("Compilation occurred in all three timed updates.")
    finally:
        qwen3.modeling.sample_anchor_positions = original
        metrics.reset()


def benchmark(args, bank, rows):
    import torch
    from deepspec.data.cuda_prefetcher import move_batch_to_device
    from deepspec.data.target_forward import load_target_model

    if torch.cuda.device_count() != 1:
        raise ValueError("Expose exactly one GPU per timing process.")
    torch.manual_seed(42)
    torch.set_float32_matmul_precision("high")
    torch._dynamo.config.recompile_limit = 32
    bank = [move_batch_to_device(sample, torch.device("cuda")) for sample in bank]
    teacher = load_target_model(str(args.target), device="cuda")
    jobs = list(zip(args.checkpoints, rows, strict=True))
    if args.reverse:
        jobs.reverse()
    for path, row in jobs:
        row.update(time_update(path, args.family, row["width"], teacher, bank))
        row["seconds_per_million_labels"] = row["seconds"] * 1e6 / row["labels"]
        torch._dynamo.reset()
        gc.collect()
        torch.cuda.empty_cache()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("family", choices=FAMILIES)
    add_inputs(parser, required=False)
    parser.add_argument("--workers", type=int, default=0, help="Token counting workers for uncached JSONL.")
    parser.add_argument("--checkpoints", nargs=3, type=Path, metavar=("B4", "B5", "B7"))
    parser.add_argument("--reverse", action="store_true", help="Time b7, b5, b4 instead of b4, b5, b7.")
    args = parser.parse_args()
    if args.workers < 0:
        parser.error("--workers must be nonnegative")
    if args.reverse and not args.checkpoints:
        parser.error("--reverse requires --checkpoints")
    if any((args.data, args.target, args.output, args.checkpoints)):
        if not all((args.data, args.target, args.output)):
            parser.error("Provide --data, --target and --output together.")
        try:
            os.environ.update(validate_inputs(args))
            for path, width in zip(args.checkpoints or [], WIDTHS):
                check_draft(path, args.family, width)
        except (OSError, ValueError) as error:
            parser.error(str(error))
        sys.path.insert(0, str(RUNTIME))
        bank = first_batch(args)
        batch = summarize(bank)
        rows = [estimate(batch, args.family, width) for width in WIDTHS]
        if args.checkpoints:
            import torch.distributed as dist

            with tempfile.TemporaryDirectory() as directory:
                store = Path(directory) / "gloo"
                dist.init_process_group("gloo", init_method=store.as_uri(), rank=0, world_size=1)
                try:
                    benchmark(args, bank, rows)
                finally:
                    dist.destroy_process_group()
    else:
        batch = REFERENCE
        rows = [estimate(batch, args.family, width) for width in WIDTHS]
    baseline = rows[-1]
    for row in rows:
        for key in ("major_pf", "labels", "seconds"):
            if key in row:
                row[f"{key}_saved_pct"] = 100 * (1 - row[key] / baseline[key])
    print(json.dumps(dict(family=args.family, batch=batch, results=rows), indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
