"""KTV, Attention Matching, and their ablations: one compression pipeline, configured by ``KTVConfig``.

Every time an image must shrink (its share of the cap falls), each layer of its block goes from ``m`` entries to
``k``:

1. **Score.** Every entry's importance is the attention it receives from question-blind reference queries (H2O's
   heavy-hitter score, adapted): the image's own queries at ingest (first compression only, read causally) and a
   bank of synthetic queries placed after the cache, summed over KV heads, averaged within each source, sources
   added. Softmax denominators come from the cached bank masses (``refit.BankMass``) and the refit weights, so only
   this image's entries are scored.
2. **Select.** Evict the ``round(evict_frac * (m - k))`` lowest-scoring entries; keep the
   ``round(keep_frac * k)`` highest-scoring ones unmerged (at most k - 1 when anything is left to merge); merge the
   rest into the remaining entries (``merge.merge_originals`` at the first compression, the mass-aware
   ``merge.remerge`` after).
3. **Store.** Optional least-squares key fit, 3-bit keys on the image's grid, the closed-form refit of every
   entry's bias and value against the image as it was before this compression, 2-bit values
   (``refit.store_compressed``).

``evict_frac = 1`` is pure selection: Attention Matching (Zweiger et al.) is H2O selection + the same refit.
KTV keeps fewer unmerged entries and spends the rest of the share on merged entries, which summarize part of the
mass that eviction drops.

The arms registered below are the final method, the baselines that share this pipeline, and the ablations reported
in docs/RESULTS.md.
"""

from __future__ import annotations

import dataclasses
from dataclasses import dataclass

import torch

from ..bench import timing
from ..cache.kvcache import Block
from ..compression import merge
from ..compression.quant import K3V2I
from ..compression.refit import BankMass, RefQueries, group_heads, store_compressed
from .base import EqualShare, register

SCORE_CHUNK = 2048  # reference query rows scored at once (bounds the [H, rows, entries] logits)


@dataclass(frozen=True)
class KTVConfig:
    """What a pipeline arm does at each compression. The defaults are KTV."""

    select: bool = True  # score entries and keep / evict / merge by score; False: merge everything (no scores)
    keep_frac: float = 0.25  # of the layer's new entry count, kept unmerged (the top-scoring entries)
    evict_frac: float = 0.5  # of the reduction m - k, evicted (the lowest-scoring entries)
    kmeans_iters: int = 3  # k-means iterations of the merge
    key_fit: bool = False  # least-squares key fit of the merged entries, at an image's first compression only
    refit: bool = True  # closed-form refit of every entry's bias and value
    stage_order: str = "fit_quant_refit"  # order of key fit, key quantization and refit (``store_compressed``)
    value_quant: str = "plain"  # "plain" round-to-nearest, or "gptq" against the value fit's Hessian
    anchor_to_originals: bool = False  # oracle: refit re-compressions against the image's original tokens

    def __post_init__(self):
        for attr in ("keep_frac", "evict_frac"):
            if not 0.0 <= getattr(self, attr) <= 1.0:
                raise ValueError(f"{attr} must be in [0, 1]")


def _cat(blocks: list[Block]) -> Block:
    """Concatenate blocks of one layer, sorted by slot."""
    k = torch.cat([b.k for b in blocks], 1)
    v = torch.cat([b.v for b in blocks], 1)
    bias = torch.cat([b.bias for b in blocks], 1)
    slots = torch.cat([b.slots for b in blocks])
    order = torch.argsort(slots)
    o = order.to(k.device)
    return Block(k[:, o], v[:, o], bias[:, o], slots[order], blocks[0].grid, blocks[0].spec)


def _source_scores(q: torch.Tensor, k: torch.Tensor, bias: torch.Tensor, total: torch.Tensor,
                   slots: torch.Tensor | None = None, causal: torch.Tensor | None = None) -> torch.Tensor:
    """[m]: the attention each of the entries (keys ``k`` [H, m, d], ``bias`` [H, m]) receives from queries ``q``
    [H, M, d], summed over heads and queries, given each query's log attention mass over the whole cache ``total``
    [H, M] (the softmax denominator). ``causal`` [M] with ``slots`` [m]: a query sees only slots below its end."""
    scale = k.shape[-1] ** -0.5
    acc = torch.zeros(k.shape[1], device=k.device)
    for r0 in range(0, q.shape[1], SCORE_CHUNK):
        logits = (q[:, r0:r0 + SCORE_CHUNK] @ k.transpose(-1, -2)) * scale + bias[:, None, :]
        if causal is not None:
            logits.masked_fill_(~(slots[None, :] < causal[r0:r0 + SCORE_CHUNK, None])[None], float("-inf"))
        acc += (logits - total[:, r0:r0 + SCORE_CHUNK, None]).exp().nan_to_num(0.0).sum((0, 1))
    return acc


class KTVPipeline(EqualShare):
    """The configurable pipeline (see the module docstring); subclasses set ``config``."""

    spec = K3V2I
    config = KTVConfig()

    def __init__(self):
        super().__init__()
        c = self.config
        uses_ref = c.select or c.key_fit or c.refit
        self.needs_own_queries = self.needs_bank = uses_ref

    def start(self, runner) -> None:
        super().start(runner)
        self._originals = {}  # image -> {layer: Block}: its original tokens (``anchor_to_originals`` only)

    def begin_step(self, ctx) -> None:
        self.bank_q = self.bank_mass = None  # the bank is placed after the cache and scored once per step, lazily

    def reference(self, ctx, image: int, seg: int) -> RefQueries:
        """This image's reference queries: the bank (placed after the cache) and, at the image's first compression,
        its own queries at ingest."""
        runner = ctx.runner
        cache = runner.cache
        if self.bank_q is None:
            self.bank_q = ctx.bank.rotated_after(runner.adapter, runner.text_position(), runner.device,
                                                 dtype=torch.bfloat16)
            self.bank_mass = BankMass(cache, self.bank_q, cache.n_kv)
        return RefQueries(cache.n_kv, seg, runner.image_spans[image], self.bank_q, self.bank_mass, image,
                          own=self._own(ctx, image))

    def _own(self, ctx, image: int):
        return ctx.own[image] if self.images[image].assigned >= 1.0 else None

    # ------------------------------------------------------------------------------------------------- compress
    @torch.inference_mode()
    def compress(self, ctx, image, seg, entries):
        c = self.config
        runner = ctx.runner
        cache = runner.cache
        L = cache.num_layers
        ref = self.reference(ctx, image, seg) if self.needs_bank else None
        before = {layer: cache.get_block(layer, seg) for layer in range(L)}
        first = self._is_original(cache, seg, before)
        targets = None
        if c.anchor_to_originals:
            if image not in self._originals:  # first compression: the block is still the original tokens
                self._originals[image] = dict(before)
            else:
                targets = self._originals[image]
        key_fit = c.key_fit and first
        weights = None
        if c.refit or key_fit:
            with timing.stage("weights"):  # also records the own queries' softmax denominators for the scores
                weights = {layer: ref.weights(cache, layer) for layer in range(L)}
        want = {layer: entries[layer] for layer in range(L)}
        kept = {} if key_fit else None
        with timing.stage("merge"):
            if c.select:
                blocks = self._select(ctx, image, seg, ref, before, want, first, kept)
            else:
                blocks = self._merge_all(runner, ctx.generator, before, want, first)
        store_compressed(runner, seg, before, blocks, weights, ref, self.spec, ctx.generator, key_fit=key_fit,
                         refit=c.refit, frozen=kept, stage_order=c.stage_order, value_quant=c.value_quant,
                         targets=targets)
        if self.bank_mass is not None:
            self.bank_mass.update(cache, image)  # only this image changed

    @staticmethod
    def _is_original(cache, seg: int, before: dict) -> bool:
        """Whether the image still holds its original tokens (its first compression)."""
        n = cache.segments[seg].n
        return all(b.m == n and b.grid is None and bool((b.bias == 0).all()) for b in before.values())

    def _merge_all(self, runner, generator, before: dict, want: dict, first: bool) -> dict:
        """No selection: merge every entry (ToMe-style)."""
        args = (runner.adapter, runner.positions)
        if first:
            return merge.merge_originals(*args, before, want, generator, runner.cache.dtype,
                                         iters=self.config.kmeans_iters)
        if any(want[layer] < b.m for layer, b in before.items()):
            return merge.remerge(*args, before, want, generator, runner.cache.dtype, iters=self.config.kmeans_iters)
        return dict(before)

    def _select(self, ctx, image: int, seg: int, ref: RefQueries, before: dict, want: dict, first: bool,
                kept: dict | None) -> dict:
        """Evict / keep / merge every layer by score. Fills ``kept`` {layer: bool [k]} (in the output block's
        order) with the entries kept unmerged, if given."""
        c = self.config
        r = ctx.runner
        plan, mids, want_mid = {}, {}, {}
        for layer, b in before.items():
            m, k = b.m, want[layer]
            if m <= k:
                continue
            with timing.stage("score"):
                score = self._scores(ctx, image, seg, layer, b, ref)
            order = torch.argsort(score, descending=True, stable=True)
            alive = order[:m - round(c.evict_frac * (m - k))]
            n_keep = len(alive) if len(alive) <= k else min(round(c.keep_frac * k), k - 1)
            plan[layer] = alive[:n_keep]
            if len(alive) > n_keep:
                mids[layer] = merge.keep_entries(b, alive[n_keep:])
                want_mid[layer] = k - n_keep
        merged = {}
        if mids:
            fn_merge = merge.merge_originals if first else merge.remerge
            with timing.stage("cluster"):
                merged = fn_merge(r.adapter, r.positions, mids, want_mid, ctx.generator, r.cache.dtype,
                                  iters=c.kmeans_iters)
        out = {}
        for layer, b in before.items():
            if layer not in plan:
                out[layer] = b
                continue
            parts = [merge.keep_entries(b, plan[layer])] if len(plan[layer]) else []
            if layer in merged:
                parts.append(merged[layer])
            out[layer] = _cat(parts)
            if kept is not None:
                kept[layer] = torch.isin(out[layer].slots, b.slots[plan[layer]])
        self.on_select(image, before, plan, mids, merged, out)
        return out

    def on_select(self, image: int, before: dict, plan: dict, mids: dict, merged: dict, out: dict) -> None:
        """Read-only hook after every selection: ``plan`` {layer: kept positions in ``before``}, ``mids`` {layer:
        Block of the entries sent to the merge}, ``merged`` {layer: their merged Block}, ``out`` {layer: the
        selected Block}. Used by the demo to track which original tokens every entry stands for."""

    @torch.inference_mode()
    def _scores(self, ctx, image: int, seg: int, layer: int, block: Block, ref: RefQueries) -> torch.Tensor:
        """[m] importance of the block's entries (slot order), on the CPU (step 1 of the module docstring)."""
        k, b = block.k.float(), block.bias.float()
        sl = block.slots.to(k.device)
        n_kv = self.bank_mass.n_kv
        bank_q = group_heads(self.bank_q[layer].to(k.device).float(), n_kv)
        score = _source_scores(bank_q, k, b, self.bank_mass.total(layer).to(k.device)) / bank_q.shape[1]
        own = self._own(ctx, image)
        if own is None:
            return score.cpu()
        s, e = ctx.runner.image_spans[image]
        q = group_heads(own[layer].to(k.device).float(), n_kv)
        causal = (torch.arange(s, e, device=k.device) + 1).repeat(q.shape[1] // (e - s))
        if layer in ref.own_totals:  # the refit weights already hold the own queries' denominators
            acc = _source_scores(q, k, b, ref.own_totals[layer].to(k.device), sl, causal)
        else:  # no refit weights were computed (arms without any fit): softmax over the visible cache
            acc = self._own_scores_full(ctx.runner.cache, layer, seg, q, causal)
        return (score + acc / q.shape[1]).cpu()

    @staticmethod
    def _own_scores_full(cache, layer: int, seg: int, q: torch.Tensor, causal: torch.Tensor) -> torch.Tensor:
        keys, _, bias, slots, runs = cache.view(layer)
        o, m = runs[seg]
        sl = slots.to(keys.device)
        acc = torch.zeros(m, device=keys.device)
        for r0 in range(0, q.shape[1], SCORE_CHUNK):
            logits = (q[:, r0:r0 + SCORE_CHUNK] @ keys.float().transpose(-1, -2)) * keys.shape[-1] ** -0.5 \
                + bias.float()[:, None, :]
            visible = sl[None, :] < causal[r0:r0 + SCORE_CHUNK].to(keys.device)[:, None]
            logits.masked_fill_(~visible[None], float("-inf"))
            acc += logits.softmax(-1).nan_to_num(0.0)[:, :, o:o + m].sum((0, 1))
        return acc


def _arm(name: str, doc: str, **config) -> type:
    """Register a pipeline arm: a ``KTVPipeline`` subclass with its own config."""
    cls = type(name, (KTVPipeline,), {"config": KTVConfig(**config), "__doc__": doc})
    return register(name)(cls)


# The final method and the main baseline.
_arm("ktv", "KTV: keep 25 % of the share unmerged, evict half of the reduction, merge the rest (3 k-means "
     "iterations); 3-bit keys, closed-form bias / value refit, 2-bit values.")
_arm("attention_matching", "Attention Matching (Zweiger et al.): H2O selection (evict everything below the top-k) "
     "and the same closed-form refit and storage as KTV.", keep_frac=0.0, evict_frac=1.0, kmeans_iters=10)

# Factorial ablations: selection x refit (with ``attn_evict``, H2O selection without any fit, in baselines.py).
_arm("ktv_no_refit", "KTV's keep / evict / merge selection with no fit at all (biases log(mass), merged means).",
     refit=False)
_arm("merge_no_refit", "ToMe-style merging: every entry merged by k-center + k-means (10 iterations), no selection, "
     "no fit.", select=False, refit=False, kmeans_iters=10)

# KTV-LSQ: KTV plus the least-squares key fit at an image's first compression, and ablations of its stages.
_arm("ktv_lsq", "KTV plus the least-squares key fit of the merged entries at an image's first compression "
     "(kept entries keep their keys).", key_fit=True)
_arm("ktv_lsq_no_refit", "KTV-LSQ without the closed-form refit (biases from the key fit, values the merged means).",
     key_fit=True, refit=False)
_arm("ktv_lsq_quant_first", "KTV-LSQ with the merged keys quantized before the key fit.", key_fit=True,
     stage_order="quant_fit_refit")
_arm("ktv_lsq_refit_first", "KTV-LSQ with the key fit last, after quantization and the refit.", key_fit=True,
     stage_order="quant_refit_fit")
_arm("ktv_lsq_gptq_values", "KTV-LSQ with the 2-bit values rounded GPTQ-style against the value fit's Hessian.",
     key_fit=True, value_quant="gptq")
_arm("ktv_lsq_anchor_oracle", "Oracle: KTV-LSQ whose refit at every re-compression matches the image's original "
     "tokens (kept in RAM outside the budget). Tests whether drift across re-compressions limits the method.",
     key_fit=True, anchor_to_originals=True)


def configured(base: str, **changes) -> type:
    """A pipeline arm with some config fields changed (for experiments: ``configured("ktv", keep_frac=0.5)``),
    named ``base`` plus the changes."""
    from .base import REGISTRY

    parent = REGISTRY[base]
    cfg = dataclasses.replace(parent.config, **changes)
    name = base + "".join(f"_{k}{v}" for k, v in sorted(changes.items()))
    return type(name, (parent,), {"config": cfg, "name": name})
