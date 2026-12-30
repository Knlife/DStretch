# DStretch

**Train Short, Draft Long: Extending the Prediction Horizon of Block Diffusion Drafters**

[Recompute the results](#recompute-the-paper-results-offline) · [Run the models](#run-the-models) · [Reproduce the experiments](REPRODUCE.md)

DStretch lets DSpark and DFlash propose more tokens in one forward pass without retraining. It appends mask slots to the drafter’s original block and changes which slots can attend to each other.

- **Original block** — The native slots keep bidirectional attention and cannot see the added slots.
- **Extension** — Each added slot can see the entire native block, itself and earlier added slots.

All slots retain access to the target history. At a fixed starting point, extending the draft further leaves the attention pattern of every existing slot intact.

<p align="center">
  <img src="paper/overview.png" width="480" alt="DStretch masks future slots to protect native and extended prefixes. DSpark with Qwen3-4B gains 10.99% in mean acceptance length over naive extension on SPEED-Bench.">
</p>

[masks.py](dstretch/masks.py) defines the attention layouts, [model.py](dstretch/model.py) generates proposals, and [replay.py](dstretch/replay.py) computes acceptance lengths from prefix matches.

## Results

With the same weights and 14 proposals, DStretch improves mean acceptance length by **9.59–15.95%** over fully bidirectional extension. Relative to the native seven proposals, the gains are **6.73–7.38%** for DSpark and **3.17–3.44%** for DFlash.

| Target | Drafter | Native (7) | Bidirectional (14) | DStretch (7+7) |
| --- | --- | ---: | ---: | ---: |
| Qwen3-4B | DSpark | 3.783 | 3.637 | **4.037** |
| Qwen3-4B | DFlash | 3.427 | 3.226 | **3.535** |
| Qwen3-8B | DSpark | 3.807 | 3.620 | **4.087** |
| Qwen3-8B | DFlash | 3.420 | 3.051 | **3.537** |

Table 1 uses the Qualitative split of SPEED-Bench v1.1 (880 conversations, 1,138 user turns). Each method replays the same greedy target responses for a given model and advances by its own accepted prefix plus one target token. Acceptance length counts both per verification round. We average over rounds within each domain and weight the 11 domains equally. These are token counts from replay. End-to-end speed depends on the cost of drafting and verification.

## Recompute the paper results offline

Use a source checkout and an editable install with Python 3.12. The package reads `paper/` and `.runtime/` from the checkout. From the repository root, run `python -m pip install -e .`. NumPy is the only runtime dependency for this step.

```bash
python -m dstretch.paper
```

This recomputes Table 1 and key appendix metrics from the bundled aggregate CSVs without a GPU, model weights or downloads. The [rendering recipe](REPRODUCE.md#check-the-published-results-offline) uses a separate environment and reads only the frozen aggregate tables.

## Run the models

For GPU inference, initialize the pinned DeepSpec submodule and prepare a local copy. This example pairs Qwen3-4B with DSpark.

```bash
git submodule update --init --recursive
python -m pip install -r third_party/DeepSpec/requirements.txt
python -m pip install -e '.[models]'
python scripts/prepare_deepspec.py
python scripts/smoke.py
python scripts/download_models.py --size 4b --family dspark
python -m dstretch.generate --target checkpoints/qwen3-4b --draft checkpoints/dspark-4b \
  --prompt "Why does the Moon have phases?" --extra 7
```

The optional smoke check runs tiny randomly initialized DSpark and DFlash models on CPU offline, without data or downloaded weights.

To rerun the main comparison, first prepare the target responses in `data/4b.jsonl` using the [reproduction guide](REPRODUCE.md).

```bash
python -m dstretch.evaluate --target checkpoints/qwen3-4b --draft checkpoints/dspark-4b \
  --references data/4b.jsonl --suite main --output outputs/dspark-4b
```

The [reproduction guide](REPRODUCE.md) maps the `main`, `masks`, `boundary`, `delay`, `fixed` and `trained` suites to the paper and covers data preparation and training.
