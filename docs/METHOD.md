# Method

## The problem

A vision-language model (Qwen2.5-VL-3B-Instruct) chats about images that arrive one per turn. After **every** turn,
the image part of its KV cache must fit a hard memory cap: a fraction (3.125 % or 6.25 % in our experiments) of what
the session's images would take at 16 bits. Two rules make this hard:

- **Question-blind.** An image has to be compressed when it arrives, before anyone asks about it, and later
  questions do not say which image they are about. The compressor cannot use the question.
- **RAM-only.** The original tokens are not kept anywhere else. When a new image arrives, the earlier images'
  shares shrink and they are re-compressed from what is left of them.

The cache is real, not simulated: compressed entries are physically removed, keys and values are stored as
bit-packed low-bit codes, and memory is the measured byte size of the cache tensors (`tensor_bytes == kv_bytes` is
checked on every result row). Text tokens are kept uncompressed and are not counted against the cap.

## Budgets

At every step (each image arrival, and once more before the final questions) the policy
(`ktv/policies/base.py: EqualShare`):

1. **Splits the cap equally across images.** Water-filling gives every image the same fraction of its own 16-bit
   size (`compression/allocate.py: water_fill`). Shares only shrink. An image whose share cannot even pay for its
   quantization metadata is evicted entirely.
2. **Splits an image's bytes across layers.** The first 10 of the 36 layers get a third as many entries as each
   other layer (`allocate.layer_weights`); they put far less attention on the image. Every layer is charged its
   exact bytes, metadata included (`cache/accounting.py`).
3. **Compresses every image whose entry count must fall** to its new per-layer count *k*.

## KTV: one compression

`ktv/policies/ktv.py`, policy `ktv`. Each layer of an image's block goes from *m* entries to *k*:

1. **Score.** Each entry gets the attention mass it receives from question-blind **reference queries**:
   - the image's **own queries** at ingest (only at the image's first compression, since they describe the original
     tokens), and
   - a **bank** of 1,024 synthetic queries placed after the conversation (`compression/bank.py:
     QueryBank.synthetic`): isotropic Gaussian inputs passed through each layer's own input norm and query
     projection, at offsets of 1–256 tokens. They are data-free; no question or dataset is used.

   Scores are the H2O heavy-hitter score, computed exactly but cheaply. Only this image's entries are scored; the
   softmax denominators over the rest of the cache are cached (`compression/refit.py: BankMass`).
2. **Keep, evict, merge.**
   - **Evict** the `round(0.5 · (m − k))` lowest-scoring entries.
   - **Keep** the `min(round(0.25 · k), k − 1)` highest-scoring entries unmerged (own key and position).
   - **Merge** everything else into the remaining slots with k-means on the keys with the rotary embedding removed
     and unit-normalized (both KV heads jointly, one partition per layer): k-center seeds, then 3 iterations
     (`compression/merge.py`).
     - At an image's first compression the k-means is unweighted. A merged entry gets the plain mean key
       (re-rotated at the position of the cluster's medoid), the plain mean value, and an attention bias of
       log(cluster size), so it attracts the attention its members would have.
     - At re-compressions, entries carry masses exp(bias): the k-means is mass-weighted, keys and values are
       mass-weighted means, and the bias is log(total mass).
3. **3-bit keys** on the image's per-channel grid, after a Hadamard rotation (`compression/quant.py`).
4. **Closed-form refit** of every entry's bias and value (`compression/refit.py: fit_block`), given the quantized
   keys. This is our implementation of the fit in Attention Matching (Zweiger et al., 2026):
   - first a per-entry attention-mass correction (the bias), by ridge-regularized relative least squares on the
     block's attention mass, clamped in log space;
   - then the values, by ridge least squares on the block's normalized attention output.

   Both match the block's previous state (the original tokens at the first compression) on the reference queries.
5. **2-bit values**, Hadamard-rotated, in per-token groups of 32. Everything is bit-packed into `uint8`
   (`cache/packing.py`). Per entry the cache also stores an fp16 bias per KV head and an int16 token slot.

"Kept" entries are unmerged, not exact: their keys are still quantized and their biases and values are refit
like every other entry's.

## How KTV differs from Attention Matching

Attention Matching (AM, policy `attention_matching`) is the same pipeline with `keep_frac = 0, evict_frac = 1`:
keep the H2O top-*k*, evict the rest, then the same refit, with the same storage and budgets. KTV keeps fewer
entries unmerged and spends the rest of the share on merged entries, which summarize part of the attention mass
that eviction would drop, and the refit then has those merged entries to work with.

## Arms

Every arm uses the same equal shares, the same k3v2i storage (except `kivi`) and the same byte accounting. The
pipeline arms are `KTVConfig` settings (`ktv/policies/ktv.py`); the baselines are in `ktv/policies/baselines.py`.
The committed result files predate the renaming and use the legacy names; `analyze.py`,
`analyze_contrasts.py` and `policies.make` map them automatically (`ktv/policies/__init__.py: LEGACY_NAMES`).

| policy | what it is | legacy name |
| --- | --- | --- |
| `ktv` | **the method** | `abl_no_keyfit` |
| `attention_matching` | Attention Matching: H2O selection + the same refit | `ktv_h2o_refit_fs` |
| `ktv_no_refit` | KTV's keep / evict / merge, no refit | `abl_neither` |
| `ktv_lsq` | KTV + a least-squares key fit at the first compression (extra arm, below) | `ktv_equal_kme_fs_lsqm_multi_first_km3` |
| `ktv_lsq_no_refit` | `ktv_lsq` without the refit | `abl_no_refit` |
| `ktv_lsq_quant_first` | `ktv_lsq`, keys quantized before the key fit | `abl_quant_first` |
| `ktv_lsq_refit_first` | `ktv_lsq`, key fit after the refit | `abl_refit_first` |
| `ktv_lsq_gptq_values` | `ktv_lsq` with GPTQ-style 2-bit value rounding against the refit's Hessian | `lsqf_gptqv` |
| `ktv_lsq_anchor_oracle` | `ktv_lsq`, refit against the original tokens at every re-compression (oracle; originals kept outside the budget) | `lsqf_anchor_oracle` |
| `merge_no_refit` | ToMe-style merging (k-center + k-means on every entry), no scores, no fit | `merge_no_refit` |
| `h2o` | H2O / SnapKV, question-blind: keep the top-attention entries, no fit | `attn_evict` |
| `streammem` | StreamMem-style: chat-template queries, keep + one prototype per layer | `streammem_style` |
| `value_norm` | InfiniPot-V-style value-norm eviction | `van_evict` |
| `spatial_pool` | average-pool the image's token grid | `spatial_pool` |
| `random_evict` | random eviction | `random_evict` |
| `kivi` | 2-bit KIVI on every image, no reduction (does not meet the cap: reference only) | `kivi_only` |
| `full`, `no_image` | controls: the uncompressed cache; every image dropped at question time | |

`h2o` is a separate implementation from AM's selection: both score entries by attention from the own and bank
queries, but not identically.

**KTV-LSQ.** Between steps 2 and 3, at an image's first compression, each merged entry's key and bias solve a
mass-weighted ridge least squares so that its logit matches the log-sum-exp of its cluster's original logits on
2,048 reference queries (`compression/keyfit.py`). It was slightly better on the selection sessions but worse on
held-out data at 6.25 % (see [RESULTS.md](RESULTS.md)), so KTV leaves it out.

## Code map

```
ktv/
  models/        model adapter: every model-specific touch point (Qwen2-VL / Qwen2.5-VL)
  runtime/       Conversation, Runner (incremental multi-turn driver), the attention hook over the packed cache
  cache/         KVCache (dense text + packed compressed images; fork / checkpoint; measured bytes), packing, accounting
  compression/   allocate (shares), bank (synthetic queries), cluster + merge, quant, refit, keyfit
  policies/      base (Policy, EqualShare, registry), ktv (the pipeline and its arms), baselines
  eval/          sessions, datasets (chartqa_textvqa, mmdu), splits, protocol (the session loop), metrics
  bench/         memory, timing, FLOPs
scripts/         evaluate, analyze, analyze_contrasts, bench_latency, make_splits, demo, demo_video
tests/           CPU tests on a tiny random model built from the real config
```

A policy subclasses `Policy` (or `EqualShare` for per-image shares) and implements `compress(ctx, image, seg,
entries)`; registering it with `@register("name")` makes it available to every script.
