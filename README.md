# KTV: question-blind compression of a vision-language model's image KV cache

A vision-language model (Qwen2.5-VL-3B-Instruct) chats about images that arrive one per turn. After every turn,
the image part of its KV cache must fit a **hard memory cap**: 3.125 % or 6.25 % of what the images would take at
16 bits. The compressor never sees the questions (they come later and do not say which image they are about), and
the original tokens are not kept anywhere else, so earlier images are re-compressed from what is left of them as
new ones arrive.

**KTV** compresses each image, per layer, in four steps:
1. Score the entries by the attention they get from question-blind reference queries.
2. Keep the top entries unmerged, evict the bottom, and k-means-merge the middle.
3. Store keys at 3 bits and values at 2 bits.
4. Refit every entry's attention bias and value in closed form so that attention to the image matches the cache
   before this compression.

It builds on the fit of [Attention Matching](https://proceedings.mlr.press/v306/zweiger26a.html) (Zweiger et al.,
2026). Details: [docs/METHOD.md](docs/METHOD.md).

The cache is real: compressed entries are physically removed, keys and values are bit-packed, and every reported
byte is measured on the cache tensors.

<p align="center"><img src="results/demo/ktv_demo_frame8.png" width="800" alt="KTV compressing an 8-image session: each picture's tokens tinted by the merged entry that stands for them"></p>

**Demo:** [watch the demo video](https://drive.google.com/file/d/181607sJIgRqxetKzksm52JWqWbF6IDcI/view?usp=sharing)

## Results

On 37 held-out sessions of ChartQA and TextVQA images (8 images per session), KL from the uncompressed model's
answers on older-image questions:

| | 3.125 % cap | 6.25 % cap |
| --- | --- | --- |
| **KTV** | **0.140** | **0.044** |
| Attention Matching (same storage and refit, H2O selection) | 0.188 | 0.058 |
| H2O / SnapKV, question-blind | 0.286 | 0.071 |
| ToMe-style merging | 0.408 | 0.123 |
| StreamMem-style | 0.701 | 0.245 |

- **Against Attention Matching**, KTV is significantly better at 3.125 %: KTV − AM = −0.048 [−0.076, −0.024]. At
  6.25 % the difference is smaller and not significant: −0.014 [−0.034, +0.005].
- **Answer accuracy** ties between the two.
- **Every non-fitted baseline** is worse.
- **Cost.** On an idle GB10, KTV compresses an image in 1.3–1.8 s, which is 1.10–1.14× Attention Matching's time.
  The cache is 9–12× smaller than stock Hugging Face's.

The full tables, ablations, MMDU and latency results, and the limits are in [docs/RESULTS.md](docs/RESULTS.md).

## Try the demo

The demo is a local web page. You share pictures with Qwen2.5-VL-3B and ask about them, and the page shows side by
side how the uncompressed cache, KTV and two baselines answer under a memory cap you can move.

You need:
- an NVIDIA GPU, or an Apple-silicon Mac with at least 16 GB of RAM;
- about 8 GB of free disk;
- [uv](https://docs.astral.sh/uv/).

```bash
git clone --depth 1 --filter=blob:none --no-checkout https://github.com/sleepypandu/tinyml_final_project.git
cd tinyml_final_project
git sparse-checkout set --no-cone '/*' '!/results/'
git checkout main
./demo.sh
```

These commands skip the experiment outputs in `results/`. `./demo.sh --tiny` shows the interface in seconds with a
tiny random model, whose answers are noise. More: [docs/DEMO.md](docs/DEMO.md).

## Run the experiments

```bash
uv sync
# data: see docs/EXPERIMENTS.md (ChartQA, TextVQA, MMDU from the Hugging Face Hub)
uv run python -I scripts/evaluate.py --suite chartqa_textvqa --split test --n-sessions 37 --fresh-after 75 \
    --policies ktv,attention_matching,h2o --out results/my_run
uv run python -I scripts/analyze_contrasts.py results/my_run.jsonl --ref attention_matching --metric kl
uv run pytest -q    # CPU tests on a tiny random model
```

Every experiment and its exact command: [docs/EXPERIMENTS.md](docs/EXPERIMENTS.md).

## Layout

```
ktv/
  models/ runtime/   the model adapter; the conversation runner and the attention hook over the packed cache
  cache/             the compressed KV cache: dense text + bit-packed images, byte accounting
  compression/       shares, synthetic reference queries, merging, quantization, the closed-form refit, the key fit
  policies/          KTV and its ablations (ktv.py), the baselines (baselines.py), the registry (base.py)
  eval/ bench/       datasets, splits, the streaming protocol and metrics; memory, timing, FLOPs
  demo/              the live demo's sessions and region maps
scripts/             evaluate, analyze, analyze_contrasts, bench_latency, demo, demo_video, make_splits
results/             the outputs behind docs/RESULTS.md (results/README.md)
splits/              frozen train / val / test splits
tests/               CPU tests
```

## History

`main` holds the final method only. Earlier work remains on other branches of this repository:

- [`lsq-keys`](../../tree/lsq-keys): the full development history of the online method, with every attempt and its
  write-up (`docs/ablations/`), and the offline line (`ktv/offline/`).
- [`latency-goal`](../../tree/latency-goal): the latency-focused online version and its original demo.
- [`ktv-demo`](../../tree/ktv-demo) and [`et-amr`](../../tree/et-amr): the latency-goal demo and ET-AMR (the
  source of the GPTQ-style value rounding used in one ablation).

## License

The code is under the MIT License (`LICENSE`). The model weights are not part of this repository; they download
from Hugging Face under the [Qwen Research License](https://huggingface.co/Qwen/Qwen2.5-VL-3B-Instruct/blob/main/LICENSE).
The datasets remain under their own licenses (MMDU: CC BY-NC 4.0). The demo's sample pictures and their credits are
listed in `scripts/demo_samples/samples.json`.

This is a final project for MIT 6.5940 (TinyML and Efficient Deep Learning Computing).
