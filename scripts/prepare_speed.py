"""Prepare SPEED-Bench v1.1 Qualitative entirely from local files.

Run from the repository root with authorized local inputs. The script makes no
downloads. Check source licenses and keep the resulting data local.

Already restored:
  python scripts/prepare_speed.py --input retained.jsonl --hle hle.jsonl --output speed.jsonl

Restore the raw split with the pinned AIPerf resolver:
  python scripts/prepare_speed.py --parquet qualitative.parquet --aiperf speed_bench_prepare.py \
      --sources sources --hle hle.parquet --output speed.jsonl

Use nvidia/SPEED-Bench revision 9a5e0b3efca111030a2c0fbaa05180d33f06d0d4,
qualitative/test-00000-of-00001.parquet. Use ai-dynamo/aiperf revision
68c966d0e4559a0187d8074b9770d2527eb51df0, src/aiperf/dataset/loader/vendor/speed_bench_prepare.py.
Install datasets, pyarrow, pandas, numpy and tiktoken for this route.

Stage the public files under --sources using the dataset revisions in the
SPEED-Bench source column. The names below are local names followed by upstream paths.

cnn.parquet                  abisee/cnn_dailymail 3.0.0/test-00000-of-00001.parquet
contests.parquet             deepmind/code_contests data/test-00000-of-00001-9c49eeff30aacaa8.parquet
mmlu.parquet                 TIGER-Lab/MMLU-Pro data/test-00000-of-00001.parquet
opus-<config>.parquet        Helsinki-NLP/opus-100 <config>/test-00000-of-00001.parquet
rag-<split>.json             nvidia/ChatRAG-Bench data/<split>/test.json (hybridial, sqa)
coser.json                   Neph0s/CoSER test/test_set.json
role-desc.json               ZenMoore/RoleBench profiles-eng/desc.json
role-<config>.jsonl          ZenMoore/RoleBench rolebench-eng/<config>/role_specific/test.jsonl
                             (instruction-generalization, role-generalization)
mtbench.jsonl                mtbench101/mt-bench-101 data/subjective/mtbench101.jsonl
lcb-selected.jsonl           livecodebench/code_generation_lite test*.jsonl, selected by
                             matching question_id to the benchmark src_id. Keep only
                             question_id, question_content and starter_code.

Each restored JSONL row has question_id, domain, turns (user strings), source
(upstream URL) and src_id. HLE uses cais/hle revision 021a3d71f516a7ac28ceb8d284969902edf1edeb.
Pass its authorized data/test-00000-of-00001.parquet with --parquet, or supply
the restored HLE JSONL. Only the id and question columns are read.
Both routes verify the paper's exact restored content and order by partition.
"""

import argparse
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from dstretch.references import HLE_SOURCE, PLACEHOLDER, partition, read_requests, write_jsonl


def check_file(path, expected):
    with path.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != expected:
            raise ValueError(f"Unexpected SHA-256 for {path.name}")


def resolver(script, sources, hle):
    check_file(script, "640de89c585d6e7a7ad8a5e09ef3621c3471e459e992848d1387f43d7e47ec8a")
    os.environ.update(HF_HUB_OFFLINE="1", HF_DATASETS_OFFLINE="1")
    import pandas as pd
    import pyarrow.parquet as pq
    from datasets import Dataset, concatenate_datasets, load_dataset

    spec = importlib.util.spec_from_file_location("speed_bench_prepare", script)
    upstream = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(upstream)
    parquet = {
        "abisee/cnn_dailymail": ("cnn.parquet", ["id", "article"]),
        "deepmind/code_contests": ("contests.parquet", ["name", "description"]),
        "TIGER-Lab/MMLU-Pro": ("mmlu.parquet", ["category", "question", "options"]),
    }
    json_files = {
        "mtbench101/mt-bench-101": "mtbench.jsonl",
        "ZenMoore/RoleBench/roles": "role-desc.json",
        "Neph0s/CoSER": "coser.json",
    }

    class LocalResolver(upstream._ExternalDataResolver):
        def _get_external_dataset(self, dataset_name, config_name="default"):
            key = (dataset_name, str(config_name))
            if key not in self.datasets:
                self.datasets[key] = self.load_local(dataset_name, config_name)
            return self.datasets[key]

        def load_local(self, name, config):
            if name == "cais/hle":
                check_file(hle, "6d0ee0602e8aea6b159509577e884f48ecac7b8e3f6822a35f51335a446c726a")
                return Dataset(pq.read_table(hle, columns=["id", "question"]))
            if name in parquet:
                filename, columns = parquet[name]
                return Dataset(pq.read_table(sources / filename, columns=columns))
            if name == "Helsinki-NLP/opus-100":
                return Dataset(pq.read_table(sources / f"opus-{config}.parquet", columns=["translation"]))
            if name in json_files:
                return load_dataset("json", data_files=str(sources / json_files[name]), split="train")
            if name == "ZenMoore/RoleBench":
                return pd.read_json(sources / f"role-{config.split('/')[-3]}.jsonl", lines=True)
            if name == "nvidia/ChatRAG-Bench":
                return concatenate_datasets([
                    Dataset.from_list(json.loads((sources / f"rag-{split}.json").read_bytes()))
                    for split in config
                ])
            if name == "livecodebench/code_generation_lite":
                return Dataset.from_list(read_requests(sources / "lcb-selected.jsonl"))
            raise ValueError(f"Unsupported local source: {name}")

    return LocalResolver()


def restore(parquet, script, sources, hle):
    check_file(parquet, "bb5ddc59123d0d3aebfb5bd70654dd6b56dde00a44b27153f408616073d08afb")
    import pyarrow.parquet as pq

    upstream = resolver(script, sources, hle)
    hle_rows = None
    if hle.suffix != ".parquet":
        supplied = read_requests(hle)
        hle_rows = {row["question_id"]: row for _, row in partition(supplied, full=False)["hle"]}
        if len(hle_rows) != len(supplied):
            raise ValueError("Expected only restored HLE rows in --hle")
    rows = []
    for raw in pq.read_table(parquet).to_pylist():
        question = raw["question_id"]
        turns = raw["turns"]
        if raw["source"] == HLE_SOURCE and hle_rows is not None:
            restored = hle_rows.pop(question, None)
            if restored is None:
                raise ValueError("Missing restored HLE conversation")
            if any(restored[field] != raw[field] for field in ("source", "src_id")) or (
                restored["domain"] != raw["category"]
            ):
                raise ValueError("HLE metadata differs from the pinned split")
            turns = restored["turns"]
        elif any(PLACEHOLDER.search(turn) for turn in turns):
            turns = upstream._fetch_all_turns_data(raw, "qualitative")["turns"]
        rows.append(dict(question_id=question, domain=raw["category"], turns=turns,
                         source=raw["source"], src_id=raw["src_id"]))
    if hle_rows:
        raise ValueError("Unexpected extra HLE rows")
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    inputs = parser.add_mutually_exclusive_group(required=True)
    inputs.add_argument("--input", type=Path, help="Restored JSONL, full or retained only")
    inputs.add_argument("--parquet", type=Path, help="Pinned SPEED-Bench Qualitative split")
    parser.add_argument("--sources", type=Path)
    parser.add_argument("--aiperf", type=Path)
    parser.add_argument("--hle", type=Path, help="Restored HLE JSONL, or authorized HLE parquet with --parquet")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Output already exists. Choose a new file.")
    if args.parquet and not (args.aiperf and args.sources and args.hle):
        parser.error("--parquet requires --aiperf, --sources and --hle")
    if args.parquet:
        rows = restore(args.parquet, args.aiperf, args.sources, args.hle)
    else:
        if args.hle and args.hle.suffix == ".parquet":
            parser.error("Use --parquet to match raw HLE questions to SPEED-Bench metadata")
        hle = read_requests(args.hle) if args.hle else []
        rows = read_requests(args.input) + hle
    partition(rows, full=True)
    write_jsonl(args.output, rows)
    print("Verified 880 conversations and 1138 turns across 11 domains, including 208 HLE conversations.")


if __name__ == "__main__":
    main()
