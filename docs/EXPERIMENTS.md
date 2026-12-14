# Experiments: data, protocol, and how to run them

Every command below runs from the repository root after `uv sync`. The model (Qwen/Qwen2.5-VL-3B-Instruct) downloads
from the Hugging Face Hub on first use. Our runs used one NVIDIA GB10 (bf16, CUDA). The code also runs on Apple
silicon (MPS), where memory is capped at 0.7 of the working set (`ktv/runtime/env.py`; override with
`PYTORCH_MPS_HIGH_WATERMARK_RATIO`).

## Data

```bash
uv run hf download --repo-type dataset lmms-lab/ChartQA --local-dir data/chartqa
uv run hf download --repo-type dataset lmms-lab/textvqa --include 'data/validation-*' --local-dir data/textvqa
uv run hf download --repo-type dataset laolao77/MMDU benchmark.json mmdu_pics.zip --local-dir data/mmdu
```

The frozen splits are committed in `splits/` (rebuild with `uv run python -I scripts/make_splits.py`):

| suite | a session | splits |
| --- | --- | --- |
| `chartqa_textvqa` | 8 images, half ChartQA (test) charts and half TextVQA (validation) photos, one per turn; the question about image *j* comes after image *j* + 3 arrives (the last ones at the end) | 60 / 10 / 30 train / val / test by image (2807 / 471 / 1397 images) |
| `mmdu` | one [MMDU](https://arxiv.org/abs/2406.11833) dialogue: 2–20 images introduced over the turns, each user question as written, the dialogue's own long answers teacher-forced | the 110 benchmark dialogues by id, 15 / 85 val / test (14 / 96) |

MMDU is CC BY-NC 4.0; ChartQA and TextVQA remain under their own licenses.

## Protocol (`ktv/eval/protocol.py`)

- Every session is run once uncompressed (`full`), which produces each turn's prefix; each compressed arm starts from
  `full` at its first binding step and then follows its own cache through the session. History is teacher-forced, so
  every arm sees the same conversation.
- After every step, each arm must hold its images' KV within `cap × (the session's images at 16 bits)`, measured on
  the real packed cache. `cap_peak` (max image bytes over the session / budget) is recorded per row and is ≤ 1 for
  every capped arm. `kivi` ignores the cap and is a reference only.
- At each question, the arm generates an answer (greedy, 16 tokens; `--max-new-tokens`) and the reference answer is
  teacher-forced to compute:
  - `score`: the dataset's metric (ChartQA relaxed accuracy, TextVQA VQA accuracy; MMDU ROUGE-L F1, or -1 without
    generation);
  - `nll`: mean per-token NLL of the reference answer;
  - `kl`: mean per-token KL(full ‖ arm) along the reference answer, on `full`'s top-64 tokens plus a tail bucket (a
    lower bound on the exact KL).
- Randomness (k-means seeds, reference-row draws) comes from a generator seeded by the session id, so a run is
  deterministic given the session.

`scripts/evaluate.py` writes `<out>.jsonl` (one row per question per arm), `<out>.steps.jsonl` (one row per arm per
step: budget, image bytes, measured tensor bytes, allocator bytes, stage seconds) and `<out>.meta.json` (the
arguments).

## Analysis

- `scripts/analyze.py <rows.jsonl ...>`: every arm against `full` (score, ΔNLL, KL with 95 % session-bootstrap CIs),
  diagnostic-question accuracy, the cap check, memory and seconds per step.
- `scripts/analyze_contrasts.py <rows.jsonl ...> --ref attention_matching --metric kl`: paired contrasts against one
  arm, on questions about older images (`--scope old`, the default: every image but the session's last) or all
  questions, with 95 % paired session-bootstrap CIs (10,000 resamples, seed 0). The significance tests in
  [RESULTS.md](RESULTS.md) come from this script.

Both accept the committed result files, whose arm names predate the renaming (they are mapped automatically).

## Reproducing the results

The committed outputs are in `results/` (see `results/README.md`). Compression is GPU-heavy: a DRS session takes
about 20–30 s per arm and cap on a GB10.

**Held-out cohort (main result, `results/heldout/`).** 37 sessions built only from test images that sessions 0–74
do not use (`--fresh-after 75`); nothing was tuned on them.

```bash
uv run python -I scripts/evaluate.py --suite chartqa_textvqa --split test --n-sessions 37 --fresh-after 75 \
    --caps 0.03125,0.0625 --timed --out results/heldout/method --policies ktv,ktv_lsq,ktv_no_refit
uv run python -I scripts/evaluate.py --suite chartqa_textvqa --split test --n-sessions 37 --fresh-after 75 \
    --caps 0.03125,0.0625 --timed --out results/heldout/base \
    --policies attention_matching,h2o,streammem,value_norm,spatial_pool,merge_no_refit,random_evict,kivi
uv run python -I scripts/analyze_contrasts.py results/heldout/{method,base}.jsonl --ref attention_matching --metric kl
```

**Selection sessions.** Test sessions 0–74 (`--n-sessions 75`, no `--fresh-after`) are where the pipeline and its
constants were chosen. The stage ablations (`results/ablations/stages/`) ran there:

```bash
uv run python -I scripts/evaluate.py --suite chartqa_textvqa --split test --n-sessions 75 --caps 0.03125,0.0625 \
    --policies ktv_lsq,ktv_lsq_no_refit,ktv_no_refit,ktv_lsq_quant_first,ktv_lsq_refit_first --out results/stages
```

The value-rounding and drift ablations (`results/ablations/{gptq_values,anchor_oracle}/`) used sessions 0–24 of the
same cohort: `--n-sessions 75 --stop 25 --policies ktv_lsq_gptq_values` (or `ktv_lsq_anchor_oracle`), compared
against `ktv_lsq` rows of the same sessions.

**MMDU (`results/mmdu/`).** All 96 test dialogues, teacher-forced only (`--max-new-tokens 0`); shard with
`--start/--stop` to run in parallel:

```bash
uv run python -I scripts/evaluate.py --suite mmdu --split test --n-sessions 0 --start 0 --stop 48 \
    --caps 0.03125,0.0625 --max-new-tokens 0 --timed --policies ktv,attention_matching,h2o --out results/mmdu/shard0
uv run python -I scripts/analyze_contrasts.py results/mmdu/shard*.jsonl --ref attention_matching --metric kl
```

**Latency and memory (`results/latency/`).** One fixed 8-image session: stock Hugging Face (`DynamicCache`), our
runtime uncompressed, and each arm; TTFT and TPOT are medians of `--repeats` warm runs, compression is one timed pass.

```bash
uv run python -I scripts/bench_latency.py --n-images 8 --caps 0.03125,0.0625 \
    --policies ktv,attention_matching,ktv_lsq --out results/latency/bench.jsonl [--pixels]
```

`--pixels` adds the relaxed reference of storing each picture as WebP and re-prefilling the conversation at question
time.

**Demo video (`results/demo/`).** See the docstring of `scripts/demo_video.py` (`record`, then `render`).

## Tests

```bash
uv run pytest -q                      # tiny random model on CPU (needs the ChartQA data above)
KTV_REAL_MODEL=1 uv run pytest -q     # the real 3B model (bf16, Apple MPS)
```

The tests check, among other things: that every policy stays within its cap after every step of a session, the
packed storage round trip and its byte accounting, the fast attention scores against a dense softmax, the
closed-form refit and key fit, and that the demo's tracking leaves compression bit-identical.
