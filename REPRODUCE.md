# Reproducing DStretch

Run from the source checkout root with Bash and Python 3.12. An editable install is required because the package reads `paper/` and `.runtime/` from the checkout. Use authorized data and keep prompts, token IDs, checkpoints and measurements local.

## Check the published results offline
`dstretch.paper` recomputes Table 1 and key appendix metrics from bundled CSVs. Rendering reads only the frozen aggregate tables. Compare fresh measurements in `outputs/` with the published values in [README.md](README.md).
```bash
python -m venv .venv-paper
.venv-paper/bin/python -m pip install -e .
.venv-paper/bin/python -m dstretch.paper
.venv-paper/bin/python -m pip install -e '.[paper]' 'matplotlib==3.10.1' 'numpy==2.2.5'
.venv-paper/bin/python paper/render.py
```
Exact rendering was verified with these versions. Fonts can affect PDF bytes. Keep this environment separate from DeepSpec, which pins Matplotlib 3.10.9.

## Set up the model environment
```bash
python -m venv .venv
source .venv/bin/activate
git submodule update --init --recursive
python -m pip install -r third_party/DeepSpec/requirements.txt
python -m pip install -e '.[models]'
python scripts/prepare_deepspec.py
python scripts/smoke.py
mkdir -p data outputs
for size in 4b 8b; do
  for family in dspark dflash; do
    python scripts/download_models.py --size "$size" --family "$family"
  done
done
```

The optional smoke check runs tiny random models of both families offline on CPU without data or weights. For GPU runs, use a CUDA-compatible PyTorch build. The [download script](scripts/download_models.py) pins both Qwen3 targets and all four DeepSpec block-seven drafters. You can also stage these snapshots locally as `checkpoints/qwen3-4b`, `checkpoints/qwen3-8b` and `checkpoints/<family>-<size>`.

## Prepare SPEED-Bench references
For SPEED-Bench v1.1 Qualitative, supply 672 restored conversations in `data/retained.jsonl` and 208 locally restored Humanity’s Last Exam conversations in `data/hle.jsonl`. Each row needs `question_id`, `domain`, `turns` (user strings), `source` (upstream URL) and `src_id`. The script checks content and order within each partition.

```bash
python scripts/prepare_speed.py --input data/retained.jsonl --hle data/hle.jsonl --output data/speed.jsonl
python -m dstretch.references --input data/speed.jsonl --check-only
```

For a single restored file, pass it as `--input` and omit `--hle`. To restore from source files, stage the files listed by `python scripts/prepare_speed.py --help` and supply the authorized local `cais/hle` parquet or restored `data/hle.jsonl`. Replace the first command above with these two.
```bash
python -m pip install datasets pyarrow pandas numpy tiktoken
python scripts/prepare_speed.py --parquet data/qualitative.parquet --aiperf data/speed_bench_prepare.py \
  --sources data/sources --hle data/hle.parquet --output data/speed.jsonl
```

Generate one set per target in a separate vLLM environment. Each set contains 1,138 turns across 880 conversations. Greedy BF16 generation disables thinking and stops at EOS or 512 tokens per turn.
```bash
python -m venv .venv-vllm
.venv-vllm/bin/python -m pip install 'vllm==0.35.0' 'torch==2.14.0' 'transformers==5.25.1'
for size in 4b 8b; do
  .venv-vllm/bin/python -m dstretch.references --input data/speed.jsonl \
    --target "checkpoints/qwen3-$size" --output "data/$size.jsonl"
done
```

## Evaluate the published drafters
Use the model environment. The evaluator measures candidate matches at every possible start, then replays each method’s own trajectory. Use a fresh directory for each run. Start with `main` for Table 1.

```bash
for size in 4b 8b; do
  for family in dspark dflash; do
    for suite in main masks delay fixed; do
      python -m dstretch.evaluate --target "checkpoints/qwen3-$size" \
        --draft "checkpoints/$family-$size" --references "data/$size.jsonl" \
        --suite "$suite" --output "outputs/$family-$size/$suite"
    done
  done
done
```

Figure 6 uses 36 separate Qwen3-8B responses of 128 tokens, four per domain across nine domains. By default, the script reconstructs prompts from the pinned DeepSpec `eval_datasets` with the target tokenizer. All prompt token IDs matched the original 36 prompts. Optional `--input` and `--anchors` routes are documented in `python scripts/prepare_boundary.py --help`.
```bash
python scripts/prepare_boundary.py --target checkpoints/qwen3-8b --output data/boundary.jsonl
for family in dspark dflash; do
  python -m dstretch.evaluate --target checkpoints/qwen3-8b --draft "checkpoints/$family-8b" \
    --references data/boundary.jsonl --suite boundary --output "outputs/$family-8b/boundary"
done
```

Every suite saves `measurements.npz`. For paired CPU replay, use the exact original reference file and output directory. Replay rewrites the CSVs with 20,000 bootstrap draws by default.
```bash
python -m dstretch.evaluate --replay --references data/4b.jsonl --output outputs/dspark-4b/main
```

## Match outputs to the paper
For trajectory results, `summary.csv` reports rounds, accepted proposals and `tau`. Average the accepted prefix length plus one target token over rounds within each domain, then weight domains equally. The extra token counts even on a clipped final round. See `domains.csv` for individual domains.

| Paper | Suite | Readout |
| --- | --- | --- |
| Table 1 | `main` | `native`, `plain7` (fully bidirectional) and `causal7` (DStretch) |
| Figs. 1–3 and Table 3 | `masks` | Qwen3-4B, `prefixes.csv` for shared starts and `summary.csv` for independent replays |
| Figs. 4–5, 7 and Tables 4–5 | `masks` | `plain`, `chain`, `causal` and `fullcausal` sweeps. The first three suffixes count added slots. `fullcausal` uses total width. Compare `layer0_7`, `plain7` and `chain7` for protection depth |
| Fig. 6 | `boundary` | Total rounds for `span1` through `span14` |
| Fig. 8 and Table 6 | `trained` | Six self-trained runs and the cost measurements below |
| Fig. 9, Table 2 and Fig. 10 | `delay` | `e7_d0` through `e7_d4`, `init_copy6` and `init_mask`. See `positions.csv` for per-position counts and `summary.csv` for query rows saved (`total_saved_pct`) and gain retained (`retention_pct`) |
| Figs. 11–14 | `fixed` | `fixed-positions.csv`, `extension-length.csv`, `repetition.csv` and DSpark’s `phase-effects.csv` |

- **§2 and Appendix B** use native trajectory starts with at least **15** reference tokens left. In `prefixes.csv`, divide `native_seven` and `both_eight` by `eligible` for Full and Joint. Conditional is `both_eight / native_seven`.
- **Delay** scores positions separately at all starts with at least **14** tokens left and seven matches shared by native and every variant in the relevant group. The delay and initialization groups use separate intersections.
- **Appendix F fixed controls** hold the native seven predictions fixed at all matching starts with at least **14** tokens left, including skipped starts. The donor swap uses its matched subset. Extension length counts consecutive matches from position eight without a bonus. The `available` repetition cohort needs only eight tokens.

## Train and compare six Qwen3-4B drafters
Stage Qwen3-4B-regenerated Open PerfectBlend as `data/perfectblend_train_regen.jsonl`, one `conversations` list per record. See [DeepSpec data preparation](third_party/DeepSpec/scripts/data/README.md) for splitting and regeneration. Training computes target features online. The paper uses 1,339,816 examples after filtering for at least 14 supervised tokens, with a 4,096-token cap, global batch 512 and 26,160 updates. Different regenerated data can change the results.

Run once per family and width. DSpark uses eight GPUs for every width. DFlash uses four, eight and sixteen for widths 4, 5 and 7 respectively. For multiple nodes, launch once per node with `WORLD_SIZE` set to the node count, zero-based node `RANK` and a shared `MASTER_ADDR` and output directory. Add `--dry-run` to check the launch plan.
```bash
family=dspark
width=5
python training/train.py "$family" "$width" --data data/perfectblend_train_regen.jsonl \
  --target checkpoints/qwen3-4b --output outputs/train
```

Evaluate b7 first for each family. The paired baseline gives `gain_vs_self_b7_pct` and its interval. At seven proposals read `causal3` for b4, `causal2` for b5 and `native` for b7.
```bash
for family in dspark dflash; do
  for width in 7 4 5; do
    draft="outputs/train/checkpoints/deepspec/${family}_block${width}_qwen3_4b/step_26160"
    baseline=()
    if [[ "$width" != 7 ]]; then baseline=(--baseline "outputs/$family-b7"); fi
    python -m dstretch.evaluate --target checkpoints/qwen3-4b --draft "$draft" \
      --references data/4b.jsonl --suite trained --output "outputs/$family-b$width" "${baseline[@]}"
  done
done
```

## Measure training cost
Run `python training/cost.py dspark` or `python training/cost.py dflash` for major matrix FLOP estimates from the paper’s batch statistics. To rebuild the first batch on CPU, supply the three paths below and omit `--checkpoints`. For timing, expose one H200 per process and use step 3,000. Repeat with `--reverse` on a second H200 and average the two times per width before computing savings.
```bash
family=dspark
root=outputs/train/checkpoints/deepspec
python training/cost.py "$family" --data data/perfectblend_train_regen.jsonl \
  --target checkpoints/qwen3-4b --output outputs/cost \
  --checkpoints "$root/${family}_block"{4,5,7}_qwen3_4b/step_3000
```
