"""Train a bidirectional Qwen3-4B drafter using the prepared DeepSpec runtime."""

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys

RUNTIME = Path(__file__).resolve().parents[1] / ".runtime/train"
WIDTHS = (4, 5, 7)
FAMILIES = ("dspark", "dflash")
BATCH = 512
ANCHORS = 512
LAYERS = [1, 9, 17, 25, 33]
DIMENSIONS = dict(hidden_size=2560, intermediate_size=9728, head_dim=128,
                  num_attention_heads=32, num_key_value_heads=8, vocab_size=151936)


def add_inputs(parser, required=True):
    for name in ("data", "target", "output"):
        parser.add_argument(f"--{name}", type=Path, required=required)


def validate_inputs(args):
    if not (RUNTIME / "train.py").is_file():
        raise ValueError("Run scripts/prepare_deepspec.py first.")
    args.data = args.data.resolve(strict=True)
    args.target = args.target.resolve(strict=True)
    args.output = args.output.resolve()
    if not args.data.is_file() or not args.data.stat().st_size:
        raise ValueError("Expected a nonempty regenerated JSONL file.")
    with args.data.open(encoding="utf-8") as stream:
        record = json.loads(stream.readline())
    if not isinstance(record, dict) or not isinstance(record.get("conversations"), list):
        raise ValueError("Expected a conversations list in each JSONL record.")
    config = json.loads((args.target / "config.json").read_text())
    expected = dict(DIMENSIONS, model_type="qwen3", num_hidden_layers=36)
    if any(config.get(key) != value for key, value in expected.items()):
        raise ValueError("Expected the Qwen3-4B target configuration.")
    if not (args.target / "tokenizer_config.json").is_file() or not any(
        args.target.glob("*.safetensors")
    ):
        raise ValueError("Expected local tokenizer files and target safetensors.")
    if args.output.is_file() or args.output.is_relative_to(args.target):
        raise ValueError("Choose an output directory outside the target directory.")
    return dict(os.environ, HF_HUB_OFFLINE="1", PYTHONDONTWRITEBYTECODE="1",
                DEEPSPEC_CKPT_DIR=str(args.output / "checkpoints"),
                DEEPSPEC_TB_DIR=str(args.output / "tensorboard"),
                DEEPSPEC_CACHE_DIR=str(args.output / "index"))


def command(args):
    family, width = args.family, args.width
    config = RUNTIME / "config" / family / f"{family}_qwen3_4b.py"
    if not config.is_file():
        raise ValueError(f"Missing config {config}")
    name = f"{family}_block{width}_qwen3_4b"
    interval = 500 if family == "dspark" or width == 5 else 1000 if width == 4 else 3000
    options = {
        "exp_name": name,
        "model.block_size": width,
        "model.target_model_name_or_path": str(args.target),
        "data.train_data_path": str(args.data),
        "logging.checkpointing_steps": interval,
        "logging.prune_old_training_state": True,
    }
    launch = [sys.executable, "-Bu", str(RUNTIME / "train.py"), "--config", str(config)]
    for key, value in options.items():
        launch.extend(["--opts", f"{key}={json.dumps(value, ensure_ascii=False)}"])
    return launch


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("family", choices=FAMILIES)
    parser.add_argument("width", type=int, choices=WIDTHS)
    add_inputs(parser)
    parser.add_argument("--dry-run", action="store_true", help="Validate paths and print the launch plan.")
    args = parser.parse_args()
    try:
        env = validate_inputs(args)
        launch = command(args)
        nodes = int(env.get("WORLD_SIZE", 1))
        rank = int(env.get("RANK", 0))
        devices = 8 if args.family == "dspark" else {4: 4, 5: 8, 7: 16}[args.width]
        if not 0 <= rank < nodes or devices % nodes:
            raise ValueError("Invalid node rank or node count for this recipe.")
        local = devices // nodes
        print(json.dumps(dict(command=launch, output=str(args.output), nodes=nodes,
                              gpus_per_node=local, accumulation=BATCH // devices,
                              global_batch=BATCH, updates=10 * (1_339_816 // BATCH)), indent=2))
        if args.dry_run:
            return
        import torch

        if torch.cuda.device_count() != local:
            raise ValueError(f"Expected {local} visible GPUs on each node.")
        if nodes > 1 and not env.get("MASTER_ADDR"):
            raise ValueError("Set MASTER_ADDR to the first node for multi-node training.")
        env.update(RANK=str(rank), WORLD_SIZE=str(nodes))
        raise SystemExit(subprocess.call(launch, cwd=RUNTIME, env=env))
    except (OSError, ValueError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
