"""Minimal greedy DStretch decoding. Recompute prefixes for clarity, not speed."""

import argparse
from pathlib import Path

import torch
from transformers import AutoTokenizer

from .masks import attention_mask
from .model import context, load_models, propose


@torch.inference_mode()
def generate(target, draft, prompt, *, extra=7, delay=0, max_tokens=128, eos=()):
    """Return generated IDs and per-round accepted draft counts, excluding the bonus."""
    if max_tokens < 1 or prompt.ndim != 1 or len(prompt) == 0:
        raise ValueError("Expected a nonempty 1D prompt and positive max_tokens")
    layout = attention_mask(draft.block_size, extra, device=prompt.device)
    limit = len(prompt) + max_tokens
    first = target(input_ids=prompt[None], use_cache=False, logits_to_keep=1).logits[0].argmax(-1)
    ids = torch.cat((prompt, first))
    rounds = []
    while len(ids) < limit and ids[-1].item() not in eos:
        anchor = ids.new_tensor([len(ids) - 1])
        cache = context(target, draft, ids)
        candidates = propose(draft, ids, anchor, cache, layout, delay=delay)[0]
        sequence = torch.cat((ids, candidates))
        scores = target(input_ids=sequence[None], use_cache=False, logits_to_keep=len(candidates) + 1)
        truth = scores.logits[0].argmax(-1)
        accepted = 0
        for position, token in enumerate(truth.tolist()):
            matches = position < len(candidates) and token == candidates[position].item()
            accepted += int(matches)
            if token in eos or not matches or len(ids) + position + 1 == limit:
                ids = torch.cat((ids, truth[:position + 1]))
                break
        rounds.append(accepted)
    return ids[len(prompt):].tolist(), rounds


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--target", required=True, type=Path)
    parser.add_argument("--draft", required=True, type=Path)
    parser.add_argument("--prompt", required=True)
    parser.add_argument("--extra", type=int, default=7)
    parser.add_argument("--delay", type=int, default=0)
    parser.add_argument("--max-tokens", type=int, default=128)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    tokenizer = AutoTokenizer.from_pretrained(args.target, local_files_only=True)
    target, draft = load_models(args.target, args.draft, args.device)
    messages = [{"role": "user", "content": args.prompt}]
    prompt = tokenizer.apply_chat_template(messages, tokenize=True, add_generation_prompt=True,
                                           enable_thinking=False, return_dict=False, return_tensors="pt")
    eos = target.generation_config.eos_token_id
    output, rounds = generate(target, draft, prompt[0].to(args.device), extra=args.extra, delay=args.delay,
                              max_tokens=args.max_tokens, eos=eos if isinstance(eos, list) else [eos])
    print(tokenizer.decode(output, skip_special_tokens=True))
    print(f"Accepted drafts by verification round: {rounds}")
