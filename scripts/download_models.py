"""Fetch only the requested Qwen3 target and DeepSpec block-seven drafter."""

import argparse
from pathlib import Path

from huggingface_hub import snapshot_download


REVISIONS = {
    "qwen3-4b": ("Qwen/Qwen3-4B", "1cfa9a7208912126459214e8b04321603b3df60c"),
    "qwen3-8b": ("Qwen/Qwen3-8B", "b968826d9c46dd6066d109eabc6255188de91218"),
    "dspark-4b": ("deepseek-ai/dspark_qwen3_4b_block7", "3457dff1417cb84927f6098a5fcb7cee85c934b7"),
    "dspark-8b": ("deepseek-ai/dspark_qwen3_8b_block7", "03326e5043815da1f81b109078b2889737c26017"),
    "dflash-4b": ("deepseek-ai/dflash_qwen3_4b_block7", "02d530b7962ea1412beaf41a05c0b8e36d5f9b1d"),
    "dflash-8b": ("deepseek-ai/dflash_qwen3_8b_block7", "9e44dbbb6cb68b0c943abf9c5fc3c17c00897cdf"),
}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--family", choices=["dspark", "dflash"], required=True)
    parser.add_argument("--size", choices=["4b", "8b"], required=True)
    parser.add_argument("--output", type=Path, default=Path("checkpoints"))
    args = parser.parse_args()
    for name in ("qwen3", args.family):
        key = f"{name}-{args.size}"
        repo, revision = REVISIONS[key]
        snapshot_download(repo_id=repo, revision=revision, local_dir=args.output / key,
                          allow_patterns=["*.safetensors", "*.json", "*.txt", "*.jinja", "*.model"])
