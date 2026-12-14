"""Merging and eviction of one image's entries, as pure functions on ``Block``s (one per layer).

Keys in a Block are post-RoPE. Merging averages keys in un-rotated space (RoPE undone at each entry's own position),
then re-rotates the mean at the representative's position. A merged entry's bias is the log of the attention mass
it stands for (ToMe's proportional attention: log(count) for original tokens; per KV head, log of the summed masses
when re-merging entries that already carry a mass).

Every function returns new Blocks in ascending slot (token) order, with keys and values rounded to the cache dtype
(what the cache would hand back), and leaves its inputs alone.
"""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F

from ..cache.kvcache import Block
from .cluster import farthest_point_seeds_batched, segment_sum, spherical_kmeans_batched


def _round(x: torch.Tensor, dtype) -> torch.Tensor:
    return x.to(dtype).float()


def _sorted(block: Block) -> Block:
    order = torch.argsort(block.slots)
    o = order.to(block.k.device)
    return Block(block.k[:, o], block.v[:, o], block.bias[:, o], block.slots[order], block.grid, block.spec)


def unrope(adapter, positions: torch.Tensor, block: Block) -> torch.Tensor:
    """Keys [H, m, d] with RoPE undone (positions: the runner's logical positions, [..., T])."""
    cos, sin, scaling = adapter.cos_sin(positions[..., block.slots].float(), block.k.device)
    return adapter.invert_rope(block.k, cos, sin, scaling)


def unit_rows(keys: torch.Tensor) -> torch.Tensor:
    """[H, m, d] -> [m, H*d] unit rows (both KV heads' keys side by side)."""
    return F.normalize(keys.transpose(0, 1).reshape(keys.shape[1], -1), dim=-1)


def layers_by_count(counts: dict) -> list[tuple[int, list]]:
    """[(count, layers with that count)] in order of first appearance."""
    groups: dict[int, list] = {}
    for layer, k in counts.items():
        groups.setdefault(k, []).append(layer)
    return list(groups.items())


def kcenter_kmeans(xs: list[torch.Tensor], k: int, generator, weights=None, iters: int = 10):
    """k-center seeding then spherical k-means, batched over point sets. Returns [(assign, centroids)]."""
    seeds = farthest_point_seeds_batched(xs, k, generator)
    return spherical_kmeans_batched(xs, k, seeds, weights=weights, iters=iters)


@torch.inference_mode()
def merge_originals(adapter, positions, blocks: dict, counts: dict, generator, dtype, iters: int = 10) -> dict:
    """First compression of an image (every entry an original token, bias 0): per layer, k-center-seeded spherical
    k-means on the normalized un-rotated keys of all KV heads into ``counts[layer]`` clusters (layers batched per
    count); each cluster becomes one entry with the plain mean key (re-rotated at the position of the cluster's
    medoid, the member closest to the centroid), the plain mean value and bias log(size). Singleton clusters keep
    their entry unchanged."""
    out = {}
    for k, layers in layers_by_count(counts):
        todo = [layer for layer in layers if k < blocks[layer].m]
        if not todo:
            continue
        if k < 1:
            raise ValueError(f"cannot merge into {k} entries")
        keys = {layer: unrope(adapter, positions, blocks[layer]) for layer in todo}
        xs = [unit_rows(keys[layer]) for layer in todo]
        for layer, x, (assign, cent) in zip(todo, xs, kcenter_kmeans(xs, k, generator, iters=iters)):
            order = torch.argsort((x * cent[assign]).sum(dim=-1), descending=True).cpu()  # medoids first
            out[layer] = _merge_groups(adapter, positions, blocks[layer], keys[layer], order, assign.cpu()[order],
                                       dtype)
    return {layer: out.get(layer, blocks[layer]) for layer in blocks}


def _merge_groups(adapter, positions, block: Block, keys, members: torch.Tensor, group_id: torch.Tensor,
                  dtype) -> Block:
    """Merge entries ``members`` (positions in the block) by ``group_id`` into plain means with bias log(group size);
    each group's first listed member represents it (keeps its position). Singleton groups are left alone."""
    counts = torch.bincount(group_id)
    keep = counts[group_id] > 1
    members, group_id = members[keep], group_id[keep]
    if len(members) == 0:
        return block
    _, group_id = torch.unique(group_id, return_inverse=True)
    n_groups = int(group_id.max()) + 1
    w = torch.ones(len(members))
    sizes = torch.zeros(n_groups).index_add_(0, group_id, torch.ones(len(members)))
    w_tot = torch.zeros(n_groups).index_add_(0, group_id, w)
    first = torch.full((n_groups,), len(members)).scatter_reduce(0, group_id, torch.arange(len(members)),
                                                                 reduce="amin")
    reps = members[first]
    device = block.k.device
    md, gd = members.to(device), group_id.to(device)
    tot_d, w_d = w_tot.to(device)[:, None], w.to(device)[:, None]
    k_mean = segment_sum(keys[:, md] * w_d, gd, n_groups, 1) / tot_d
    v_mean = segment_sum(block.v[:, md] * w_d, gd, n_groups, 1) / tot_d
    cos, sin, _ = adapter.cos_sin(positions[..., block.slots[reps]].float(), device)
    singles = torch.ones(block.m, dtype=torch.bool)
    singles[members] = False
    s_idx = singles.nonzero()[:, 0]
    sd = s_idx.to(device)
    k = torch.cat([block.k[:, sd], _round(adapter.apply_rope(k_mean, cos, sin), dtype)], 1)
    v = torch.cat([block.v[:, sd], _round(v_mean, dtype)], 1)
    bias = torch.cat([block.bias[:, sd], torch.log(sizes).to(device)[None].expand(block.k.shape[0], -1)], 1)
    slots = torch.cat([block.slots[s_idx], block.slots[reps]])
    return _sorted(Block(k, v, bias, slots, block.grid, block.spec))


def merge_by_mass(adapter, positions, block: Block, keys, group: torch.Tensor, reps: torch.Tensor, n_groups: int,
                  dtype) -> Block:
    """Mass-aware merge: entry i joins group ``group[i]``; group j is represented by entry ``reps[j]`` (whose position
    it keeps). Per KV head, keys (un-rotated, ``keys``) and values are mass-weighted means (mass = exp(bias)) and the
    bias is log(total mass), so each head's total mass over the image is preserved exactly."""
    device = block.k.device
    w = block.bias.exp()  # [H, m]
    g = group.to(device)
    mass = segment_sum(w, g, n_groups, 1)  # [H, G]; fixed-order sums (deterministic on MPS)
    k_mean = segment_sum(keys * w[..., None], g, n_groups, 1)
    v_mean = segment_sum(block.v * w[..., None], g, n_groups, 1)
    reps_c = reps.cpu()
    cos, sin, _ = adapter.cos_sin(positions[..., block.slots[reps_c]].float(), device)
    k = _round(adapter.apply_rope(k_mean / mass[..., None], cos, sin), dtype)
    v = _round(v_mean / mass[..., None], dtype)
    return _sorted(Block(k, v, mass.log(), block.slots[reps_c], block.grid, block.spec))


@torch.inference_mode()
def remerge(adapter, positions, blocks: dict, counts: dict, generator, dtype, iters: int = 10) -> dict:
    """Re-compression of entries that already carry masses: one partition per layer (k-center-seeded spherical
    k-means on the normalized un-rotated keys of all KV heads, each entry weighted by its mass averaged over the
    heads), then ``merge_by_mass`` into each cluster's medoid. Layers already at or below their count are left
    alone."""
    return remerge_tracked(adapter, positions, blocks, counts, generator, dtype, iters)[0]


@torch.inference_mode()
def remerge_tracked(adapter, positions, blocks: dict, counts: dict, generator, dtype,
                    iters: int = 10) -> tuple[dict, dict]:
    """``remerge``, also returning where every input entry went: {layer: [m_in] long (CPU)}, the index of the output
    entry (in the output block's slot order) that absorbed it. Layers left alone map to themselves. Works on
    original tokens too (bias 0 = mass 1: plain means, the same medoids as ``merge_originals``).

    Batched over the layers that share an entry count: the partition of every layer is planned on the device first,
    then one host sync reads all group counts and one transfer brings all medoids and assignments to the CPU (the
    per-layer loop synced three times per layer)."""
    work = [layer for layer in blocks if blocks[layer].m > counts[layer]]
    keys = {layer: unrope(adapter, positions, blocks[layer]) for layer in work}
    xs = {layer: unit_rows(keys[layer]) for layer in work}
    out = dict(blocks)
    where = {layer: torch.arange(blocks[layer].m) for layer in blocks}
    for n_merged, layers in layers_by_count({layer: counts[layer] for layer in work}):
        if n_merged < 1:
            raise ValueError(f"cannot merge into {n_merged} entries")
        cw = [blocks[layer].bias.exp().mean(0) for layer in layers]  # each entry's mass, averaged over KV heads
        clustered = kcenter_kmeans([xs[layer] for layer in layers], n_merged, generator, weights=cw, iters=iters)
        plans = []
        for layer, (assign, cent) in zip(layers, clustered):
            x, m = xs[layer], blocks[layer].m
            device = x.device
            order = torch.argsort((x * cent[assign]).sum(-1), descending=True)  # each cluster's medoid first
            first = torch.full((n_merged,), m, device=device).scatter_reduce(
                0, assign[order], torch.arange(m, device=device), reduce="amin")
            filled = first < m
            filled_idx = torch.argsort((~filled).long(), stable=True)  # non-empty clusters first, in cluster order
            g = (torch.cumsum(filled.long(), 0) - 1)[assign]
            # empty clusters hold the sentinel m; clamp it so the gather stays in range (those rows are dropped below)
            plans.append((layer, order[first[filled_idx].clamp(max=m - 1)], filled.sum(), g))
        n_groups = torch.stack([p[2] for p in plans]).tolist()  # the one host sync
        medoids = [p[1][:n] for p, n in zip(plans, n_groups)]
        host = torch.cat([*medoids, *(p[3] for p in plans)]).cpu().split(
            [*n_groups, *(blocks[p[0]].m for p in plans)])
        for i, (layer, _, _, g) in enumerate(plans):
            medoid_cpu, g_cpu, n = host[i], host[len(plans) + i], n_groups[i]
            out[layer] = merge_by_mass(adapter, positions, blocks[layer], keys[layer], g, medoid_cpu, n, dtype)
            rank = torch.empty(n, dtype=torch.long)  # merge_by_mass sorts its output by the medoids' slots
            rank[torch.argsort(blocks[layer].slots[medoid_cpu])] = torch.arange(n)
            where[layer] = rank[g_cpu]
    return out, where


# ------------------------------------------------------------------------------------------------- baselines
def keep_entries(block: Block, keep: torch.Tensor) -> Block:
    """Eviction: keep entries ``keep`` (positions in the block) unchanged, drop the rest."""
    keep = torch.sort(keep.cpu()).values
    kd = keep.to(block.k.device)
    return Block(block.k[:, kd], block.v[:, kd], block.bias[:, kd], block.slots[keep], block.grid, block.spec)


def random_evict(block: Block, k: int, generator) -> Block:
    if k >= block.m:
        return block
    return keep_entries(block, torch.randperm(block.m, generator=generator)[:k])


def pool_grid(rows: int, cols: int, k: int) -> tuple[int, int]:
    """The gh x gw partition of a rows x cols grid with the most cells (at most k), cells as square as possible."""
    best = None
    for gh in range(1, min(rows, k) + 1):
        gw = min(cols, k // gh)
        key = (gh * gw, -abs(math.log((rows / gh) / (cols / gw))))
        if best is None or key > best[0]:
            best = (key, gh, gw)
    return best[1], best[2]


def spatial_pool(adapter, positions, block: Block, k: int, grid: tuple[int, int], start: int, dtype) -> Block:
    """Average-pool the image's token grid into about k cells (a gh x gw partition of the rows x cols grid), each
    merged by mass into its top-left member. Uses each entry's original token (slot) for its grid coordinates, so
    it also works on an already pooled image."""
    rows, cols = grid
    if k >= block.m:
        return block
    gh, gw = pool_grid(rows, cols, k)
    tok = block.slots - start
    r, c = tok // cols, tok % cols
    cell = (r * gh // rows) * gw + (c * gw // cols)
    cells, group = torch.unique(cell, return_inverse=True)
    n = len(cells)
    reps = torch.full((n,), block.m, dtype=torch.long).scatter_reduce(0, group, torch.arange(block.m), reduce="amin")
    return merge_by_mass(adapter, positions, block, unrope(adapter, positions, block), group, reps, n, dtype)


