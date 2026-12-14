"""Clustering primitives shared by the merging policies: greedy k-center seeding and spherical k-means on unit
vectors, batched over several point sets (e.g. one per layer), and a deterministic segment sum."""

from __future__ import annotations

import torch
import torch.nn.functional as F


def farthest_point_seeds_batched(xs: list[torch.Tensor], k: int, generator: torch.Generator) -> list[torch.Tensor]:
    """Greedy k-center seeding (Gonzalez) on unit vectors, for several point sets at once (e.g. one per layer): per
    set, a random first point, then repeatedly the point farthest (by cosine) from every seed so far. Covers the
    space evenly, so distinctive tokens (outliers, which questions about details tend to need) get their own seeds
    instead of being absorbed by dense regions. First points are drawn from ``generator`` in list order; the k steps
    run for all sets together, without host syncs. xs: unit rows [m_i, D]; returns seeds [k, D] per set."""
    firsts = [int(torch.randint(len(x), (1,), generator=generator)) for x in xs]
    m = max(len(x) for x in xs)
    device = xs[0].device
    pad = torch.zeros(len(xs), m, xs[0].shape[1], device=device)
    valid = torch.zeros(len(xs), m, dtype=torch.bool, device=device)
    for i, x in enumerate(xs):
        pad[i, : len(x)], valid[i, : len(x)] = x, True
    rows = torch.arange(len(xs), device=device)
    pick = torch.tensor(firsts, device=device)
    picks = [pick]
    dist = (1 - torch.einsum("bmd,bd->bm", pad, pad[rows, pick])).masked_fill(~valid, float("-inf"))
    for _ in range(k - 1):
        pick = dist.argmax(-1)
        picks.append(pick)
        dist = torch.minimum(dist, 1 - torch.einsum("bmd,bd->bm", pad, pad[rows, pick]))
    seeds = pad[rows[:, None], torch.stack(picks, 1)]  # [sets, k, D]
    return [seeds[i].clone() for i in range(len(xs))]


def segment_sum(x: torch.Tensor, index: torch.Tensor, n: int, dim: int) -> torch.Tensor:
    """Sum the slices of ``x`` along ``dim`` into ``n`` segments by ``index`` (one segment id per slice), as
    ``zeros(...).index_add_(dim, index, x)`` does up to rounding, but as a one-hot matrix product: a fixed reduction
    order, so the result is the same in every run. On MPS, index_add_ accumulates with atomics in a run-dependent
    order, and re-merging and the refit amplify those last-bit differences into different answers."""
    onehot = (torch.arange(n, device=index.device)[:, None] == index[None, :]).to(x.dtype)  # [n, m]
    moved = x.movedim(dim, 0)
    out = onehot @ moved.reshape(moved.shape[0], -1)
    return out.reshape(n, *moved.shape[1:]).movedim(0, dim)


def spherical_kmeans_batched(xs: list[torch.Tensor], k: int, seeds: list[torch.Tensor],
                             weights: list[torch.Tensor] | None = None, iters: int = 10):
    """k-means on unit vectors by cosine similarity from given seeds, optionally weighting each point (e.g. by how
    many original tokens a merged entry stands for), for several point sets at once (e.g. one per layer): every
    iteration is a few batched ops for all sets, with no host syncs. Each cluster sums its rows in a fixed order,
    and empty clusters keep their centroid. xs: unit rows [m_i, D]; seeds: [k, D] per set; weights: per-point
    weights per set. Returns, per set, (assignment [m_i], centroids [k, D])."""
    device = xs[0].device
    n_sets, m = len(xs), max(len(x) for x in xs)
    lens = [len(x) for x in xs]
    pad = torch.zeros(n_sets, m, xs[0].shape[1], device=device)
    for i, x in enumerate(xs):
        pad[i, : len(x)] = x
    weighted = [x if weights is None else x * w.to(device, x.dtype)[:, None] for x, w in
                zip(xs, weights if weights is not None else [None] * n_sets)]
    clusters = torch.arange(k, device=device)[:, None]
    centroids = torch.stack(seeds).clone()  # [sets, k, D]
    for _ in range(iters):
        assign = torch.bmm(pad, centroids.transpose(1, 2)).argmax(dim=-1)  # [sets, m] (padding rows unused)
        # each set's cluster sums as a one-hot product over its own rows: a fixed reduction order (deterministic
        # on MPS, unlike index_add_), and the same shapes a single-set call uses, so batching changes nothing
        member = [assign[i, :n][None, :] == clusters for i, n in enumerate(lens)]  # [k, m_i] per set
        sums = torch.stack([mb.to(pad.dtype) @ w for mb, w in zip(member, weighted)])
        filled = torch.stack([mb.any(-1) for mb in member])[..., None]
        centroids = torch.where(filled, F.normalize(sums, dim=-1), centroids)
    assign = torch.bmm(pad, centroids.transpose(1, 2)).argmax(dim=-1)
    return [(assign[i, : len(x)], centroids[i]) for i, x in enumerate(xs)]
