"""Export the pinned DeepSpec checkout without modifying the submodule."""

import argparse
import io
from pathlib import Path
import subprocess
import tarfile
import tempfile

ROOT = Path(__file__).resolve().parents[1]
UPSTREAM = ROOT / "third_party" / "DeepSpec"
REVISION = "005e03b81cec38b7da6399833d609ee89a2587f2"


def export(mode):
    if not (UPSTREAM / ".git").exists():
        raise SystemExit("Initialize the submodule with git submodule update --init")
    actual = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=UPSTREAM, text=True).strip()
    if actual != REVISION:
        raise SystemExit(f"Expected DeepSpec {REVISION}; got {actual}")
    destination = ROOT / ".runtime" / mode
    destination.parent.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(dir=destination.parent) as temp:
        stage = Path(temp)
        archive = subprocess.check_output(
            ["git", "archive", REVISION, "deepspec", "train.py", "config", "requirements.txt",
             "LICENSE", "NOTICE"], cwd=UPSTREAM,
        )
        with tarfile.open(fileobj=io.BytesIO(archive)) as source:
            source.extractall(stage, filter="data")
        if mode == "train":
            patch = ROOT / "scripts" / "train.patch"
            subprocess.run(["git", "apply", "--whitespace=nowarn", "--directory",
                            str(stage.relative_to(ROOT)), str(patch)], cwd=ROOT, check=True)
        if destination.exists():
            previous = {path.relative_to(destination): path.read_bytes() for path in destination.rglob("*")
                        if path.is_file() and "__pycache__" not in path.parts}
            fresh = {path.relative_to(stage): path.read_bytes() for path in stage.rglob("*") if path.is_file()}
            if previous != fresh:
                raise SystemExit(f"{destination} differs; move it aside before rebuilding")
        else:
            stage.rename(destination)
    print(f"{mode}: {destination}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=["eval", "train", "both"], default="both")
    options = parser.parse_args()
    for mode in ("eval", "train") if options.mode == "both" else (options.mode,):
        export(mode)
