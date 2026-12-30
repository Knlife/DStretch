"""Prepare the independent Figure 6 references from authorized local inputs.

By default, reconstruct all 36 prompts from the pinned DeepSpec submodule.
Generate with a local Qwen/Qwen3-8B snapshot at revision
b968826d9c46dd6066d109eabc6255188de91218 (PyTorch 2.9.1, Transformers 5.10.2):
  python scripts/prepare_boundary.py --target checkpoints/qwen3-8b --output boundary.jsonl

Alternatively, pass --input with the original split.json or test JSONL
(dataset, index, input_ids), or convert an archive of the 36 NPZ files on CPU:
  python scripts/prepare_boundary.py --anchors anchors --output boundary.jsonl

Both routes check the exact archived output token digest before publishing.
"""

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import random
import tempfile


PROMPT_SHA256 = "2866defeee6dc75f6cb612e8f18362659f77470838981da4c77eebb925ac02de"
RESPONSE_SHA256 = "92917aeb36c0d1eec39996a65a95a8ba2ff02a1a16d67bbb86da89f6a07cf503"
LENGTH = 128
SEED = 980406
DATASETS = ("gsm8k", "math500", "aime25", "humaneval", "mbpp", "livecodebench",
            "mt-bench", "alpaca", "arena-hard-v2")


def digest(values):
    return hashlib.sha256(json.dumps(values, separators=(",", ":")).encode()).hexdigest()


def deepspec_prompts(target):
    """Shuffle each dataset independently, then hold out four of its first eight prompts."""
    from transformers import AutoTokenizer

    root = Path(__file__).resolve().parents[1] / "third_party/DeepSpec/eval_datasets"
    tokenizer = AutoTokenizer.from_pretrained(target, local_files_only=True)
    rng = random.Random(SEED)
    development = {name: rng.sample(range(8), 4) for name in sorted(DATASETS)}
    prompts = []
    for name in DATASETS:
        with (root / f"{name}.jsonl").open(encoding="utf-8") as stream:
            turns = [json.loads(line)["turns"][0] for line in stream if line.strip()]
        random.Random(SEED).shuffle(turns)
        for index, turn in enumerate(turns[:8]):
            if index in development[name]:
                continue
            messages = [{"role": "user", "content": turn}]
            text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True,
                                                 enable_thinking=False)
            ids = tokenizer.encode(text, add_special_tokens=False)
            prompts.append(dict(dataset=name, index=index, input_ids=ids))
    return prompts


def read_prompts(path):
    text = path.read_text(encoding="utf-8")
    if path.suffix == ".jsonl":
        return [json.loads(line) for line in text.splitlines()]
    return [row for row in json.loads(text)["prompts"] if row["split"] == "test"]


def read_anchors(folder):
    import numpy as np

    prompts = []
    responses = []
    for path in sorted(folder.glob("*.npz")):
        with np.load(path, allow_pickle=False) as archive:
            prompts.append(dict(dataset=str(archive["dataset"]), index=int(archive["index"]),
                                input_ids=archive["input_ids"].tolist()))
            responses.append(archive["response_ids"].tolist())
    return prompts, responses


def check_prompts(rows):
    counts = Counter(row["dataset"] for row in rows)
    if len(counts) != 9 or any(count != 4 for count in counts.values()):
        raise ValueError("Expected four test prompts from each of nine datasets")
    inputs = [[row["dataset"], row["index"], row["input_ids"]] for row in rows]
    if digest(inputs) != PROMPT_SHA256:
        raise ValueError("Prompt identities, token IDs or order differ from Figure 6")


def generate(target, rows):
    import torch
    from transformers import AutoModelForCausalLM

    model = AutoModelForCausalLM.from_pretrained(
        target, dtype=torch.bfloat16, attn_implementation="sdpa", local_files_only=True,
    ).cuda().eval()
    if model.config.model_type != "qwen3" or model.config.hidden_size != 4096:
        raise ValueError("Expected Qwen3-8B")
    responses = []
    with torch.inference_mode():
        for row in rows:
            current = torch.tensor([row["input_ids"]], device="cuda")
            cache = None
            tokens = []
            for step in range(LENGTH):
                result = model(input_ids=current, past_key_values=cache, use_cache=True, logits_to_keep=1)
                cache = result.past_key_values
                current = result.logits[:, -1].argmax(-1, keepdim=True)
                tokens.append(current)
            responses.append(torch.cat(tokens, dim=1)[0].tolist())
    return responses


def write_references(path, rows, responses):
    if len(responses) != len(rows) or any(len(tokens) != LENGTH for tokens in responses):
        raise ValueError("Expected 36 responses of 128 tokens each")
    if digest(responses) != RESPONSE_SHA256:
        raise ValueError("Responses differ from Figure 6. Check the model revision and inference environment.")
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=path.parent) as folder:
        pending = Path(folder) / "boundary.jsonl"
        with pending.open("w", encoding="utf-8", newline="\n") as stream:
            for row, tokens in zip(rows, responses, strict=True):
                domain = row["dataset"]
                record = dict(question_id=f"{domain}:{row['index']}", domain=domain, turn=0,
                              input_ids=row["input_ids"], output_ids=tokens)
                stream.write(json.dumps(record) + "\n")
        path.hardlink_to(pending)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    inputs = parser.add_mutually_exclusive_group()
    inputs.add_argument("--input", type=Path, help="Original split.json or test prompt JSONL")
    inputs.add_argument("--anchors", type=Path, help="Directory of original NPZ anchors with input and response IDs")
    parser.add_argument("--target", type=Path, help="Local Qwen3-8B snapshot for greedy BF16 decoding through EOS")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Output already exists. Choose a new file.")
    if not args.anchors:
        if not args.target:
            parser.error("provide --target to generate references or --anchors to reuse them")
        rows = read_prompts(args.input) if args.input else deepspec_prompts(args.target)
        check_prompts(rows)
        responses = generate(args.target, rows)
    else:
        rows, responses = read_anchors(args.anchors)
        check_prompts(rows)
    write_references(args.output, rows, responses)
    print("Verified 36 conversations across nine datasets, each with 128 output tokens.")


if __name__ == "__main__":
    main()
