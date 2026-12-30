"""Generate greedy Qwen3 references from locally restored SPEED-Bench conversations.

Use a separate vLLM 0.35.0 environment with PyTorch 2.14.0 and Transformers
5.25.1. The input is UTF-8 JSONL with question_id, domain, turns (user strings),
source (upstream URL), and src_id. See scripts/prepare_speed.py for restoration.
"""

import argparse
from collections import Counter
import hashlib
import json
import os
from pathlib import Path
import re
import tempfile


TARGETS = {
    "Qwen/Qwen3-4B": "1cfa9a7208912126459214e8b04321603b3df60c",
    "Qwen/Qwen3-8B": "b968826d9c46dd6066d109eabc6255188de91218",
}
HLE_SOURCE = "https://huggingface.co/datasets/cais/hle/tree/021a3d71f516a7ac28ceb8d284969902edf1edeb"
PARTITION_HASHES = {
    "retained": "d2fc1f36fde2b07feeb578184b7f94ee157e082d6249cf9317dc6a6e1fed63fd",
    "hle": "9556f4d2c3e80f6161df05c07b6635b3156bcfbfc0d2b7c6e8ac6b37cf956368",
}
DOMAINS = ("coding", "humanities", "math", "multilingual", "qa", "rag", "reasoning",
           "roleplay", "stem", "summarization", "writing")
PLACEHOLDER = re.compile(
    r"FULL\s+BENCHMARK\s+DATA\s+SHOULD\s+BE\s+FETCHED\s+FROM\s+THE\s+SOURCE\s+USING\s+SPECDEC_BENCH",
    re.IGNORECASE,
)
CONTEXT = 40960
MAX_OUTPUT = 512
MAX_INPUT = CONTEXT - MAX_OUTPUT - 18
GROUP_SIZE = 128
EOS = {151643, 151645}
THINK_OFF = "<think>\n\n</think>\n\n"


def read_requests(path):
    with path.open(encoding="utf-8") as stream:
        return [json.loads(line) for line in stream]


def partition(rows, *, full):
    groups = {"retained": [], "hle": []}
    seen = set()
    for index, row in enumerate(rows):
        if not isinstance(row, dict):
            raise ValueError(f"Expected a JSON object at row {index}")
        for field in ("question_id", "domain", "source"):
            if not isinstance(row.get(field), str) or not row[field].strip():
                raise ValueError(f"Invalid {field} at row {index}")
        src_id = row.get("src_id")
        if not (type(src_id) is int or isinstance(src_id, str) and src_id.strip()):
            raise ValueError(f"Invalid src_id at row {index}")
        if row["question_id"] in seen:
            raise ValueError(f"Duplicate question_id at row {index}")
        seen.add(row["question_id"])
        turns = row.get("turns")
        if not isinstance(turns, list) or not turns or any(
            not isinstance(turn, str) or not turn.strip() or PLACEHOLDER.search(turn)
            for turn in turns
        ):
            raise ValueError(f"Invalid or unrestored user turns at row {index}")
        source = "hle" if "cais/hle" in row["source"] else "retained"
        if source == "hle" and (row["source"] != HLE_SOURCE or len(turns) != 1):
            raise ValueError(f"Expected a single turn from the pinned HLE source at row {index}")
        groups[source].append((index, row))
    if not rows:
        raise ValueError("Empty input")
    if full:
        domains = Counter(row["domain"] for row in rows)
        hle = Counter(row["domain"] for _, row in groups["hle"])
        if (domains != dict.fromkeys(DOMAINS, 80) or hle != {"math": 62, "humanities": 72, "stem": 74}
                or sum(len(row["turns"]) for row in rows) != 1138):
            raise ValueError("Expected 880 conversations, 1138 user turns and 208 HLE conversations")
        for source, entries in groups.items():
            digest = hashlib.sha256()
            for _, row in entries:
                request = {field: row[field] for field in ("question_id", "domain", "turns", "source", "src_id")}
                digest.update((json.dumps(request, ensure_ascii=False) + "\n").encode())
            if digest.hexdigest() != PARTITION_HASHES[source]:
                raise ValueError(f"{source} requests differ from the paper in content or order")
    return groups


def write_jsonl(path, records):
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=path.parent) as folder:
        pending = Path(folder) / "records.jsonl"
        with pending.open("w", encoding="utf-8", newline="\n") as stream:
            for record in records:
                stream.write(json.dumps(record, ensure_ascii=False) + "\n")
        path.hardlink_to(pending)


def prompt(tokenizer, user):
    text = tokenizer.apply_chat_template(
        [{"role": "user", "content": user}],
        add_generation_prompt=True, enable_thinking=False, tokenize=False,
    )
    if not text.endswith("<|im_start|>assistant\n" + THINK_OFF):
        raise ValueError("Expected the Qwen3 non-thinking chat template")
    options = dict(add_special_tokens=False, truncation=False, verbose=False)
    return tokenizer.encode(text, **options), tokenizer.encode(text.removesuffix(THINK_OFF), **options)


def generate(groups, tokenizer, engine, sampling, vocab_size):
    end = tokenizer.encode("<|im_end|>\n", add_special_tokens=False)
    for source, entries in groups.items():
        for start in range(0, len(entries), GROUP_SIZE):
            active = [(index, row, []) for index, row in entries[start:start + GROUP_SIZE]]
            turn = 0
            while active:
                prompts = []
                frames = []
                for index, row, history in active:
                    current, frame = prompt(tokenizer, row["turns"][turn])
                    ids = history + current
                    if len(ids) > MAX_INPUT:
                        raise ValueError(f"Input row {index}, turn {turn} exceeds {MAX_INPUT} tokens")
                    prompts.append({"prompt_token_ids": ids})
                    frames.append(history + frame)
                results = engine.generate(prompts, sampling, use_tqdm=False)
                following = []
                for entry, request, frame, result in zip(active, prompts, frames, results, strict=True):
                    index, row, _ = entry
                    ids = request["prompt_token_ids"]
                    if not result.finished or result.prompt_token_ids != ids or len(result.outputs) != 1:
                        raise ValueError(f"Unexpected engine result at row {index}, turn {turn}")
                    completion = result.outputs[0]
                    tokens = list(completion.token_ids)
                    if (not 0 < len(tokens) <= MAX_OUTPUT or EOS.intersection(tokens[:-1])
                            or any(type(token) is not int or not 0 <= token < vocab_size for token in tokens)):
                        raise ValueError(f"Invalid output IDs at row {index}, turn {turn}")
                    stopped = tokens[-1] in EOS
                    if not ((stopped and completion.finish_reason == "stop")
                            or (len(tokens) == MAX_OUTPUT and completion.finish_reason == "length")):
                        raise ValueError(f"Unexpected finish reason at row {index}, turn {turn}")
                    yield dict(question_id=row["question_id"], domain=row["domain"], turn=turn,
                               source=source, input_row=index, input_ids=ids, output_ids=tokens,
                               finish_reason="eos" if stopped else "length")
                    if turn + 1 < len(row["turns"]):
                        content = tokens[:-1] if stopped else tokens
                        following.append((index, row, frame + content + end))
                active = following
                turn += 1


def load_engine(target, revision):
    os.environ.update(
        VLLM_ENABLE_V1_MULTIPROCESSING="0", VLLM_USE_V2_MODEL_RUNNER="1",
        VLLM_USE_FLASHINFER_SAMPLER="0", VLLM_BATCH_INVARIANT="1",
        VLLM_NO_USAGE_STATS="1", DO_NOT_TRACK="1", TOKENIZERS_PARALLELISM="false",
    )
    from transformers import AutoConfig, AutoTokenizer, GenerationConfig
    from vllm import LLM, SamplingParams

    options = dict(revision=revision, local_files_only=Path(target).is_dir())
    config = AutoConfig.from_pretrained(target, **options)
    generation = GenerationConfig.from_pretrained(target, **options)
    if (config.model_type != "qwen3" or config.max_position_embeddings != CONTEXT
            or config.eos_token_id not in EOS or set(generation.eos_token_id) != EOS):
        raise ValueError("Expected Qwen3-4B or Qwen3-8B with the paper context and EOS IDs")
    tokenizer = AutoTokenizer.from_pretrained(target, **options)
    engine = LLM(
        model=target, revision=revision, dtype="bfloat16", tensor_parallel_size=1,
        max_model_len=CONTEXT, generation_config="vllm", skip_tokenizer_init=True,
        enforce_eager=True, gpu_memory_utilization=0.88, max_num_seqs=GROUP_SIZE,
        max_num_batched_tokens=8192, enable_chunked_prefill=True, enable_prefix_caching=True,
        seed=0, disable_log_stats=False,
    )
    sampling = SamplingParams(temperature=0.0, max_tokens=MAX_OUTPUT,
                              stop_token_ids=sorted(EOS), detokenize=False)
    return tokenizer, engine, sampling, config.vocab_size


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True, help="Restored conversation JSONL")
    parser.add_argument("--hle", type=Path, help="Optional separate restored HLE JSONL")
    parser.add_argument("--target", help="Qwen3 HF model ID or local checkpoint directory")
    parser.add_argument("--revision", help="HF revision, defaulting to the paper pin for Qwen3-4B/8B")
    parser.add_argument("--output", type=Path, help="Reference JSONL, one record per user turn")
    parser.add_argument("--limit", type=int, help="Use the first N conversations for a quick run")
    parser.add_argument("--check-only", action="store_true", help="Validate input without loading a model")
    args = parser.parse_args()
    if args.limit is not None and args.limit < 1:
        parser.error("--limit must be positive")
    if not args.check_only and (not args.target or not args.output):
        parser.error("--target and --output are required for generation")
    rows = read_requests(args.input)
    if args.hle:
        rows.extend(read_requests(args.hle))
    groups = partition(rows[:args.limit], full=args.limit is None or len(rows) >= 880 and args.limit >= 880)
    for source, entries in groups.items():
        turns = sum(len(row["turns"]) for _, row in entries)
        print(f"{source}: {len(entries)} conversations, {turns} turns", flush=True)
    if args.check_only:
        return
    if args.output.exists():
        parser.error("Output already exists. Choose a new file.")
    revision = args.revision or TARGETS.get(args.target)
    write_jsonl(args.output, generate(groups, *load_engine(args.target, revision)))


if __name__ == "__main__":
    main()
