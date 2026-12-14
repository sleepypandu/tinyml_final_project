"""The KTV pipeline (ktv/policies/ktv.py): the keep / evict / merge selection per layer, and the configured arms."""

import pytest
import torch
from helpers import ingest

from ktv import policies
from ktv.compression.bank import QueryBank
from ktv.policies.base import ImageState, StepContext
from ktv.policies.ktv import KTVConfig, configured


def _select(adapter, name, k):
    """One image's first compression to ``k`` entries per layer: (blocks before, scores, selected blocks, kept)."""
    runner, _, own = ingest(adapter, n_images=1)
    policy = policies.make(name)
    policy.start(runner)
    policy.images = [ImageState()]
    ctx = StepContext(runner, 0, 0.0, torch.Generator().manual_seed(0), own, QueryBank.synthetic(adapter, size=16))
    policy.begin_step(ctx)
    seg = runner.cache.segment_of_image(0)
    ref = policy.reference(ctx, 0, seg)
    L = runner.cache.num_layers
    for layer in range(L):
        ref.weights(runner.cache, layer)  # the own queries' denominators, as a fitted arm computes them
    before = {layer: runner.cache.get_block(layer, seg) for layer in range(L)}
    scores = {layer: policy._scores(ctx, 0, seg, layer, before[layer], ref) for layer in range(L)}
    kept = {}
    out = policy._select(ctx, 0, seg, ref, before, {layer: k for layer in range(L)}, True, kept)
    return before, scores, out, kept


def test_attention_matching_keeps_the_heaviest_hitters_unchanged(adapter):
    before, scores, out, _ = _select(adapter, "attention_matching", 7)
    for layer, b in out.items():
        assert b.m == 7
        top = torch.sort(torch.topk(scores[layer], 7).indices).values
        assert torch.equal(b.slots, before[layer].slots[top])
        assert torch.equal(b.k, before[layer].k[:, top.to(b.k.device)])  # selected, not merged
        assert bool((b.bias == 0).all())


def test_ktv_keeps_the_top_evicts_the_bottom_and_merges_the_middle(adapter):
    k = 8
    before, scores, out, kept = _select(adapter, "ktv", k)
    for layer, b in out.items():
        m = before[layer].m
        assert b.m == k
        order = torch.argsort(scores[layer], descending=True, stable=True)
        n_evict, n_keep = round(0.5 * (m - k)), round(0.25 * k)
        top = set(before[layer].slots[order[:n_keep]].tolist())
        assert top == set(b.slots[kept[layer].cpu()].tolist())  # the kept mask marks exactly the top entries
        assert not set(before[layer].slots[order[m - n_evict:]].tolist()) & set(b.slots.tolist())
        assert int((b.bias > 0).any(0).sum()) >= 1  # something merged (bias = log mass > 0)


def test_fast_scores_equal_the_softmax_over_the_whole_cache(adapter):
    """The scores computed from the image's own block with cached denominators are the attention the reference
    queries give each entry in a softmax over the whole cache."""
    runner, _, own = ingest(adapter, n_images=2)
    policy = policies.make("ktv")
    policy.start(runner)
    policy.images = [ImageState(), ImageState()]
    ctx = StepContext(runner, 1, 0.0, torch.Generator().manual_seed(0), own, QueryBank.synthetic(adapter, size=16))
    policy.begin_step(ctx)
    seg = runner.cache.segment_of_image(1)
    ref = policy.reference(ctx, 1, seg)
    for layer in (0, runner.cache.num_layers - 1):
        block = runner.cache.get_block(layer, seg)
        slow = policy._scores(ctx, 1, seg, layer, block, ref)  # own queries: softmax over the visible cache
        ref.weights(runner.cache, layer)
        fast = policy._scores(ctx, 1, seg, layer, block, ref)  # own queries: cached denominators
        assert torch.allclose(fast, slow, rtol=1e-4, atol=1e-6)


def test_config_validation_and_configured_arms():
    with pytest.raises(ValueError):
        KTVConfig(evict_frac=1.5)
    cls = configured("ktv", keep_frac=0.5)
    assert cls.config.keep_frac == 0.5 and cls.config.evict_frac == 0.5
    assert cls().name == "ktv_keep_frac0.5"


def test_arms_need_reference_queries_only_when_they_use_them():
    assert policies.make("ktv").needs_bank and policies.make("ktv_no_refit").needs_bank  # scores need the bank
    assert not policies.make("merge_no_refit").needs_bank
