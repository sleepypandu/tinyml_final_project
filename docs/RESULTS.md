# Results

Setup, metrics and commands: [EXPERIMENTS.md](EXPERIMENTS.md). Arms: [METHOD.md](METHOD.md#arms). Every number
below comes from the files in `results/` and was produced on the real packed cache, with `tensor_bytes == kv_bytes`
on every row. Intervals are 95 % paired session-bootstrap CIs. "Older-image questions" are those about any image
but the session's last one; KL and NLL are per reference-answer token, measured from the uncompressed cache.

## Headline

- **Against Attention Matching** (AM, the strongest baseline: the same storage and refit with H2O selection),
  KTV lowers KL from the uncompressed cache by a quarter at the tight cap (3.125 %), significantly, and by a small,
  non-significant amount at 6.25 %. Answer scores tie.
- **Against every non-fitted baseline** (H2O / SnapKV, StreamMem-style, InfiniPot-V-style, ToMe-style merging,
  random eviction, pooling, and KIVI at 3.125 %), KTV is better on KL and NLL at both caps.
- **Cost:** 1.10–1.14× AM's compression time on an idle GPU; the same cache bytes, TTFT and TPOT.
- **MMDU** confirms the ordering KTV < AM < H2O on KL, but the effects there are tiny, because MMDU's answers
  barely depend on the images.

## Held-out cohort (main result)

37 sessions, 259 older-image questions, built from test images the selection sessions do not use
(`results/heldout/`). No arm or setting was chosen on this cohort. The primary contrast was declared before any
held-out result was read: KTV − AM, KL at 6.25 %.

| KTV − AM | 3.125 % | 6.25 % |
| --- | --- | --- |
| KL | **−0.048 [−0.076, −0.024]** | −0.014 [−0.034, +0.005] |
| ΔNLL | **−0.073 [−0.116, −0.030]** | −0.026 [−0.060, +0.007] |
| score | +0.000 [−0.048, +0.048] | −0.010 [−0.035, +0.015] |

**The primary contrast is not significant on this cohort** (the 75 selection sessions gave −0.016 [−0.025, −0.008],
the same sign and size). The gain is clear at 3.125 %.

All arms (older-image questions; seconds are compression time per 8-image session, from two concurrent runs on a
shared GPU, so read them as rough ratios; see Latency below for clean timings):

| arm | KL 3.125 % | ΔNLL 3.125 % | score 3.125 % | KL 6.25 % | ΔNLL 6.25 % | score 6.25 % | s/session |
| --- | --- | --- | --- | --- | --- | --- | --- |
| **KTV** (`ktv`) | **0.140** | **+0.129** | 0.611 | **0.044** | **+0.045** | 0.645 | 24.1 / 28.9 |
| KTV-LSQ (`ktv_lsq`) | 0.142 | +0.138 | 0.611 | 0.051 | +0.070 | 0.614 | 27.3 / 31.7 |
| Attention Matching | 0.188 | +0.202 | 0.611 | 0.058 | +0.071 | 0.655 | 18.1 / 22.8 |
| H2O / SnapKV (`h2o`) | 0.286 | +0.303 | 0.565 | 0.071 | +0.092 | 0.637 | 15.7 / 17.1 |
| KTV without refit (`ktv_no_refit`) | 0.204 | +0.212 | 0.584 | 0.062 | +0.062 | 0.637 | 16.2 / 17.4 |
| ToMe-style merge, no fit | 0.408 | +0.357 | 0.515 | 0.123 | +0.099 | 0.613 | 6.0 / 6.1 |
| KIVI-2 only (over the cap) | 0.244 | +0.273 | 0.550 | – | – | – | 0.3 |
| StreamMem-style | 0.701 | +0.703 | 0.440 | 0.245 | +0.250 | 0.582 | 4.8 / 4.4 |
| random eviction | 0.771 | +0.733 | 0.317 | 0.258 | +0.281 | 0.511 | 2.4 / 2.3 |
| InfiniPot-V-style (`value_norm`) | 0.810 | +0.828 | 0.328 | 0.259 | +0.266 | 0.539 | 3.0 / 2.9 |
| spatial pooling | 1.723 | +1.664 | 0.084 | 1.071 | +1.033 | 0.284 | 3.6 / 3.5 |

Notes:
- KTV has the lowest KL and NLL of every arm at both caps. On score it is better than every non-fitted baseline at
  3.125 %; at 6.25 % it is not significantly different from H2O (H2O − KTV = −0.008 [−0.032, +0.017]).
- Against its own no-refit ablation, KTV is significantly better only at 3.125 %.

## Why it works: selection × refit

KL on the held-out cohort, 3.125 % / 6.25 %:

| | no fit | closed-form refit | effect of the refit |
| --- | --- | --- | --- |
| H2O selection | 0.286 / 0.071 (`h2o`) | 0.188 / 0.058 (AM) | −0.098 / −0.013 |
| keep + evict + merge | 0.204 / 0.062 (`ktv_no_refit`) | **0.140 / 0.044 (KTV)** | −0.065 / −0.018 |
| effect of the selection | −0.082 / −0.010 | −0.048 / −0.014 | |

Both components lower KL in every cell, and their effects are sub-additive (each gains less when the other is
present). Not every cell difference is significant: keep + evict + merge without a fit is statistically
indistinguishable from AM (+0.016 [−0.015, +0.053] at 3.125 %), and most differences at 6.25 % are within noise.
`h2o` and AM's selection are separate implementations, so the factorial is not a perfectly clean one-factor swap.
Merging alone is not enough: ToMe-style merging with no fit (0.408) is worse than plain H2O eviction (0.286).

A plausible reading, not measured directly: merged entries keep a summary of the attention mass that pure eviction
drops, and the refit re-weights all entries so that attention to the image matches the previous cache.

## The LSQ key fit (extra arm)

KTV-LSQ − KTV on the held-out cohort: KL +0.002 [−0.022, +0.026] / +0.007 [−0.003, +0.018]; ΔNLL +0.009 /
**+0.024 [+0.005, +0.046]**; score +0.000 / **−0.031 [−0.058, −0.004]**. The key fit adds nothing at 3.125 % and hurts
at 6.25 %, so KTV leaves it out (decided before the held-out run). Its small gains on the selection sessions may
have been winner's curse.

## Stage ablations (selection sessions 0–74)

Δ vs KTV-LSQ, 75 sessions, 525 older-image questions (`results/ablations/stages/`). Bold: the CI excludes 0.

| arm | Δscore 3.125 % | Δscore 6.25 % | ΔNLL 3.125 % | ΔNLL 6.25 % |
| --- | --- | --- | --- | --- |
| no refit (`ktv_lsq_no_refit`) | **−0.039** | **−0.024** | **+0.054** | **+0.022** |
| neither fit (`ktv_no_refit`) | −0.030 | **−0.019** | **+0.052** | **+0.033** |
| keys quantized before the key fit | −0.002 | −0.008 | +0.015 | +0.006 |
| key fit after the refit | −0.017 | −0.010 | **+0.040** | **+0.017** |

The closed-form refit carries the result; a key fit, if used, must come before quantization and the refit.

## What does not limit the method (sessions 0–24, on top of KTV-LSQ)

- **Drift across re-compressions** (`results/ablations/anchor_oracle/`). An oracle that refits every
  re-compression against the image's original tokens (kept outside the budget) does not help: ΔNLL +0.010
  [−0.048, +0.067] / +0.017 [−0.012, +0.044]. Error at 3 re-compressions is about the same as at 1–2. Each question
  comes at most 3 images after its picture, so longer horizons are untested.
- **Value rounding** (`results/ablations/gptq_values/`). GPTQ-style rounding of the 2-bit values against the
  refit's Hessian makes NLL worse, not significantly: +0.032 [−0.017, +0.083] / +0.032 [−0.003, +0.073].

Both are consistent with the question-blind reference queries being the main remaining limit, but this was not
measured for KTV.

## MMDU (96 test dialogues)

1,245 older-image questions, teacher-forced only, so there is no score (`results/mmdu/`). The cap holds on all
11,592 rows (max cap peak 1.0000). Primary contrast, declared before the run: KTV − AM, KL at 3.125 % =
**−0.0002 [−0.0002, −0.0001]**, confirmed.

| | KL 3.125 % | ΔNLL 3.125 % | KL 6.25 % | ΔNLL 6.25 % |
| --- | --- | --- | --- | --- |
| **KTV** | **0.0019** | **+0.0006** | **0.0013** | **+0.0005** |
| Attention Matching | 0.0021 | +0.0012 | 0.0014 | +0.0007 |
| H2O / SnapKV | 0.0030 | +0.0020 | 0.0018 | +0.0009 |
| `no_image` | 0.0216 | +0.0169 | | |

The ordering matches the main benchmark, but dropping every image costs only 0.017 nats on MMDU, so the effects are
statistically clear and practically negligible.

## Latency and memory

One fixed 8-image session (`results/latency/`). TTFT and TPOT are medians of 5 warm runs; compression is a single
timed pass, so treat ±10 % as noise. The cache column includes the uncompressed text.

**NVIDIA GB10, idle:**

| config | cache | TTFT | TPOT | compression / session | per image |
| --- | --- | --- | --- | --- | --- |
| stock HF (`DynamicCache`) | 143.0 MiB | 52.7 ms | 38.9 ms | – | – |
| our runtime, uncompressed | 144.1 MiB | 56.5 ms | 41.9 ms | – | – |
| **KTV @3.125 %** | 11.4 MiB | 54.8 ms | 48.6 ms | **10.72 s** | **1.34 s** |
| AM @3.125 % | 11.4 MiB | 54.8 ms | 48.9 ms | 9.39 s | 1.17 s |
| KTV-LSQ @3.125 % | 11.4 MiB | 54.3 ms | 48.8 ms | 12.17 s | 1.52 s |
| **KTV @6.25 %** | 15.7 MiB | 58.4 ms | 52.9 ms | **14.42 s** | **1.80 s** |
| AM @6.25 % | 15.7 MiB | 59.1 ms | 51.3 ms | 13.10 s | 1.64 s |
| KTV-LSQ @6.25 % | 15.7 MiB | 59.2 ms | 51.3 ms | 15.83 s | 1.98 s |

**Apple M3 Pro laptop (18 GB, MPS, bf16):**

| config | cache | TTFT | TPOT | compression / session | per image |
| --- | --- | --- | --- | --- | --- |
| stock HF | 143.0 MiB | 165.9 ms | 60.4 ms | – | – |
| our runtime, uncompressed | 144.1 MiB | 139.9 ms | 60.5 ms | – | – |
| stored WebP q90 + re-prefill | 0.3 MiB | 12,723 ms | – | – | – |
| **KTV @3.125 %** | 11.4 MiB | 137.1 ms | 79.8 ms | **29.5 s** | **3.69 s** |
| AM @3.125 % | 11.4 MiB | 137.2 ms | 79.7 ms | 25.1 s | 3.13 s |
| **KTV @6.25 %** | 15.7 MiB | 158.8 ms | 97.4 ms | **38.5 s** | **4.81 s** |
| AM @6.25 % | 15.7 MiB | 163.4 ms | 96.6 ms | 33.6 s | 4.20 s |

- KTV costs 1.14× / 1.10× AM's compression time on the GB10 and 1.18× / 1.15× on the laptop.
- The compressed cache is 12.5× / 9.1× smaller than stock HF's (text included).
- Decoding from the packed cache is slower: keys and values are dequantized per layer and forward in plain
  PyTorch, so TPOT rises by 25–36 % on the GB10 and 32–61 % on the laptop, for KTV and AM alike. A fused low-bit
  attention kernel would remove most of this.
- Laptop runs: machine load unknown; one invocation per arm.

## Limits

- **Data.** Mainly ChartQA + TextVQA sessions of 8 images, each question at most 3 images after its picture, at
  two caps. MMDU separates the arms only weakly.
- **Power.** The held-out cohort has 37 sessions, the most the test split allows without reusing images.
- **Selection.** The pipeline's components and constants (keep 25 %, evict ½, 3 k-means iterations) were chosen
  on validation sessions and test sessions 0–74. Only the held-out cohort is free of that selection.
- **Statistics.** One seed per session; variance across seeds was not measured. Only the primary contrasts were
  pre-declared, and there is no multiple-comparison correction, so treat the secondary contrasts as descriptive.
- **KL** is a lower bound on the exact KL (top-64 tokens plus a tail bucket).
- **AM** is our re-implementation of Attention Matching's fit inside our storage format and budgets, not the
  authors' code.
- **Demo video** (`results/demo/`): one held-out session (the first of the cohort, not hand-picked) at 3.125 %,
  layer 20 only. Merge membership is exact (the demo's replay of the k-means, `ktv/demo/tracking.py`); "unmerged"
  cells are entries that stand for one token (the kept top 25 % plus singleton clusters), still 3-bit and refit.
