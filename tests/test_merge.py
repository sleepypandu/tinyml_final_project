"""Merging and eviction primitives: proportional attention, RoPE helpers, k-center / k-means, and every merge keeps
what it should (counts, masses, means)."""

import math

import torch
import torch.nn.functional as F
from helpers import ingest, two_image_runner

from ktv.compression import merge
from ktv.compression.cluster import farthest_point_seeds_batched, spherical_kmeans_batched


def farthest_point_seeds(x, k, generator):
    first = int(torch.randint(len(x), (1,), generator=generator))
    picks = [torch.tensor(first)]
    dist = 1 - x @ x[first]
    for _ in range(k - 1):
        nxt = dist.argmax()
        picks.append(nxt)
        dist = torch.minimum(dist, 1 - x @ x[nxt])
    return x[torch.stack(picks)].clone()


def test_log_count_bias_makes_merged_duplicates_exact():
    """One entry with bias log(3) attends exactly like three identical entries (proportional attention)."""
    torch.manual_seed(0)
    q, k, v = torch.randn(5, 64), torch.randn(2, 64), torch.randn(2, 64)
    dup_k, dup_v = torch.cat([k[:1], k[1:].expand(3, -1)]), torch.cat([v[:1], v[1:].expand(3, -1)])
    out_dup = (q @ dup_k.T).softmax(-1) @ dup_v
    out_merged = (q @ k.T + torch.tensor([0.0, math.log(3)])).softmax(-1) @ v
    assert torch.allclose(out_dup, out_merged, atol=1e-5)


def test_rope_inverse_round_trip(adapter, images):
    runner, _ = two_image_runner(adapter, images)
    b = runner.cache.get_block(0, runner.cache.segment_of_image(0))
    cos, sin, scaling = adapter.cos_sin(runner.positions[..., b.slots].float(), runner.device)
    assert torch.allclose(adapter.apply_rope(adapter.invert_rope(b.k, cos, sin, scaling), cos, sin), b.k, atol=1e-4)


def test_batched_farthest_seeds_match_separate_calls():
    g = torch.Generator().manual_seed(0)
    xs = [F.normalize(torch.randn(n, 16, generator=g), dim=-1) for n in (50, 50, 43)]
    batched = farthest_point_seeds_batched(xs, 12, torch.Generator().manual_seed(7))
    gen = torch.Generator().manual_seed(7)
    for x, seeds in zip(xs, batched):
        assert torch.equal(seeds, farthest_point_seeds(x, 12, gen))


def test_batched_kmeans_matches_separate_calls():
    g = torch.Generator().manual_seed(0)
    xs = [F.normalize(torch.randn(n, 16, generator=g), dim=-1) for n in (50, 50, 43)]
    seeds = farthest_point_seeds_batched(xs, 12, torch.Generator().manual_seed(7))
    for weights in (None, [torch.rand(len(x), generator=g) * 5 + 0.5 for x in xs]):
        batched = spherical_kmeans_batched(xs, 12, seeds, weights=weights)
        for i, (x, sd) in enumerate(zip(xs, seeds)):
            (assign, cent), = spherical_kmeans_batched([x], 12, [sd], None if weights is None else [weights[i]])
            assert torch.equal(batched[i][0], assign) and torch.equal(batched[i][1], cent)


def _sums(adapter, positions, block):
    """(total mass per head, mass-weighted sums of values and un-rotated keys) of a block."""
    w = block.bias.exp()
    keys = merge.unrope(adapter, positions, block)
    return w.sum(-1), (w[..., None] * block.v).sum(1), (w[..., None] * keys).sum(1)


def _blocks(runner, image=0):
    cache = runner.cache
    seg = cache.segment_of_image(image)
    return {layer: cache.get_block(layer, seg) for layer in range(cache.num_layers)}


def _check_conserved(adapter, positions, before, after):
    # merged keys and values are rounded to the cache dtype: bf16 carries ~3 significant digits
    rtol, atol = (1e-4, 1e-3) if adapter.dtype == torch.float32 else (1e-2, 0.5)
    for a, b in zip(_sums(adapter, positions, before), _sums(adapter, positions, after)):
        assert torch.allclose(a, b, rtol=rtol, atol=atol)


def test_merge_originals_keeps_counts_and_means(adapter, images):
    runner, _ = two_image_runner(adapter, images)
    blocks = _blocks(runner)
    n = blocks[0].m
    counts = {layer: n // 4 for layer in blocks}
    outs = [merge.merge_originals(adapter, runner.positions, blocks, counts, torch.Generator().manual_seed(0),
                                  runner.cache.dtype) for _ in range(2)]
    for layer in blocks:
        assert outs[0][layer].m <= n // 4
        assert bool((outs[0][layer].slots.diff() > 0).all())  # token order
        _check_conserved(adapter, runner.positions, blocks[layer], outs[0][layer])
        assert torch.equal(outs[0][layer].k, outs[1][layer].k)  # deterministic for a seed


def test_remerge_keeps_every_heads_mass(adapter, images):
    runner, _ = two_image_runner(adapter, images)
    blocks = _blocks(runner)
    n = blocks[0].m
    gen = torch.Generator().manual_seed(0)
    first = merge.merge_originals(adapter, runner.positions, blocks, {l: n // 2 for l in blocks}, gen,
                                  runner.cache.dtype)
    second = merge.remerge(adapter, runner.positions, first, {l: n // 6 for l in blocks}, gen, runner.cache.dtype)
    for layer in blocks:
        assert second[layer].m == n // 6
        assert torch.allclose(second[layer].bias.exp().sum(-1), first[layer].bias.exp().sum(-1), rtol=1e-4)


def test_pool_grid_uses_the_cells_it_is_charged_for():
    assert math.prod(merge.pool_grid(40, 12, 24)) == 24
    assert merge.pool_grid(22, 22, 48) in [(6, 8), (8, 6)]  # the most cells, then the squarest
    assert math.prod(merge.pool_grid(22, 22, 47)) == 45
    for rows, cols, k in [(40, 12, 24), (22, 22, 48), (5, 7, 3), (1, 30, 7), (30, 1, 7), (3, 3, 100)]:
        gh, gw = merge.pool_grid(rows, cols, k)
        assert 1 <= gh <= rows and 1 <= gw <= cols and gh * gw <= k


def test_pooling_conserves_mass_and_eviction_keeps_subsets(adapter):
    runner, _, _ = ingest(adapter, 1)
    blocks = _blocks(runner)
    n, dtype, pos = blocks[0].m, runner.cache.dtype, runner.positions
    k = max(2, n // 5)
    g = torch.Generator().manual_seed(0)
    for layer, b in blocks.items():
        pooled = merge.spatial_pool(adapter, pos, b, k, runner.image_grids[0], runner.image_spans[0][0], dtype)
        gh, gw = merge.pool_grid(*runner.image_grids[0], k)
        assert pooled.m == gh * gw <= k
        _check_conserved(adapter, pos, b, pooled)
        ev = merge.random_evict(b, k, g)
        assert ev.m == k and set(ev.slots.tolist()) <= set(b.slots.tolist())
        idx = torch.searchsorted(b.slots, ev.slots)
        assert torch.equal(ev.k, b.k[:, idx]) and torch.equal(ev.v, b.v[:, idx])  # kept entries unchanged
