"""Baselines that do not share the KTV pipeline. All use the same equal shares, layer split and packed k3v2i storage
as KTV (KIVI excepted), and the same byte accounting; only the choice of entries differs, and none is refit."""

from __future__ import annotations

import torch

from ..cache.kvcache import Block
from ..compression.merge import keep_entries, random_evict, spatial_pool, unrope
from ..compression.quant import K3V2I, KIVI2
from ..compression.refit import group_heads, quantize_block
from .base import EqualShare, ImageState, PerLayer, register


@register("h2o")
class H2O(PerLayer):
    """Question-blind H2O / SnapKV: each layer keeps the k entries that receive the most attention from the reference
    queries -- the image's own queries at ingest (first compression, read causally) and the synthetic bank placed
    after the cache -- summed over queries and KV heads, each source averaged over its queries. Kept entries are
    unchanged (no mass correction, no refit)."""

    spec = K3V2I
    needs_own_queries = True
    needs_bank = True

    def begin_step(self, ctx):
        self.bank_q = None

    def shrink(self, ctx, image, seg, layer, block, k):
        if k >= block.m:
            return block
        r = ctx.runner
        cache = r.cache
        if self.bank_q is None:
            self.bank_q = ctx.bank.rotated_after(r.adapter, r.text_position(), r.device, dtype=torch.bfloat16)
        keys, _, bias, slots, runs = cache.view(layer)
        o, m = runs[seg]
        queries = [(group_heads(self.bank_q[layer].float(), cache.n_kv), None)]
        own = ctx.own[image] if self.images[image].assigned >= 1.0 else None
        if own is not None:
            s, e = r.image_spans[image]
            q = group_heads(own[layer].to(r.device).float(), cache.n_kv)
            queries.append((q, (torch.arange(s, e) + 1).repeat(q.shape[1] // (e - s))))
        score = torch.zeros(m, device=keys.device)
        for q, causal in queries:
            logits = (q @ keys.transpose(-1, -2)) * keys.shape[-1] ** -0.5 + bias[:, None, :]
            if causal is not None:
                visible = slots[None, :] < causal[:, None]
                logits = logits.masked_fill(~visible.to(logits.device)[None], float("-inf"))
            p = logits.softmax(-1).nan_to_num(0.0)[:, :, o:o + m]
            score += p.sum((0, 1)) / q.shape[1]  # each source counts equally
        return keep_entries(block, torch.topk(score, k).indices)


@register("random_evict")
class RandomEvict(PerLayer):
    """Each layer keeps k random entries unchanged and drops the rest."""

    spec = K3V2I

    def shrink(self, ctx, image, seg, layer, block, k):
        return random_evict(block, k, ctx.generator)


@register("value_norm")
class ValueNorm(PerLayer):
    """InfiniPot-V's value-norm criterion for still images: keep the k entries with the largest value norm."""

    spec = K3V2I

    def shrink(self, ctx, image, seg, layer, block, k):
        if k >= block.m:
            return block
        squared_norm = block.v.float().square().sum(dim=(0, 2))
        return keep_entries(block, squared_norm.argsort(descending=True, stable=True)[:k])


@register("spatial_pool")
class SpatialPool(PerLayer):
    """Average-pool the image's token grid into about k cells (merged by mass): question- and content-blind, the
    simplest vision-token reduction."""

    spec = K3V2I

    def shrink(self, ctx, image, seg, layer, block, k):
        r = ctx.runner
        start = r.image_spans[image][0]
        return spatial_pool(r.adapter, r.positions, block, k, r.image_grids[image], start, r.cache.dtype)


@register("streammem")
class StreamMem(PerLayer):
    """StreamMem-style: score entries by the attention of the chat template's queries after the image turn, keep the
    top k - 1, and add one attention-weighted prototype of the whole image per layer."""

    spec = K3V2I
    needs_template_queries = True

    def shrink(self, ctx, image, seg, layer, block, k):
        if k >= block.m:
            return block
        runner = ctx.runner
        query = group_heads(ctx.template[layer].to(device=block.k.device, dtype=torch.float32), block.k.shape[0])
        attention = (query @ block.k.float().transpose(-1, -2)) * block.k.shape[-1] ** -0.5
        score = attention.softmax(-1).mean(dim=(0, 1))
        # Reserve the last original slot for the prototype, after every selected entry.
        selected = score[:-1].argsort(descending=True, stable=True)[:k - 1]
        kept = keep_entries(block, selected)

        slot = block.slots[-1:]
        keys = unrope(runner.adapter, runner.positions, block)
        key_mean = (keys * score[None, :, None]).sum(dim=1, keepdim=True)
        value_mean = (block.v.float() * score[None, :, None]).sum(dim=1, keepdim=True)
        cos, sin, _ = runner.adapter.cos_sin(runner.positions[..., slot].float(), block.k.device)
        prototype = runner.adapter.apply_rope(key_mean, cos, sin)
        bias = kept.bias.new_zeros((kept.bias.shape[0], 1))
        return Block(torch.cat((kept.k, prototype), dim=1), torch.cat((kept.v, value_mean), dim=1),
                     torch.cat((kept.bias, bias), dim=1), torch.cat((kept.slots, slot)), block.grid, block.spec)


@register("kivi")
class Kivi(EqualShare):
    """Quantization only (KIVI-style 2-bit keys and values, no eviction): every image is quantized whole once the cap
    binds. It cannot reach the caps (2-bit codes plus metadata are 15-19 % of 16-bit), which is the point: its memory
    is reported, and ``cap_peak`` shows the overshoot. Its memory does not depend on the cap."""

    spec = KIVI2
    uncapped = True

    def on_step(self, ctx):
        runner = ctx.runner
        cache = runner.cache
        while len(self.images) < len(runner.image_spans):
            self.images.append(ImageState())
        if cache.image_bytes() <= ctx.budget_bytes:
            return
        for k, im in enumerate(self.images):
            if im.storage == self.spec.name:
                continue
            seg = cache.segment_of_image(k)
            for layer in range(cache.num_layers):
                quantize_block(cache, layer, seg, cache.get_block(layer, seg), self.spec)
            im.storage, im.entries = self.spec.name, 1.0
            im.assigned = cache.image_bytes([k]) / (cache.full_bytes_of(seg))
