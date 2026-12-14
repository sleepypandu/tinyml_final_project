"""Which original tokens each stored entry stands for: the data behind the demo's region maps.

A policy is taken from the registry unchanged and given a read-only mixin, ``OwnerTracking``, that follows every
compression without touching what is stored. For every picture and layer it keeps ``owners``: one value per original
token, the slot of the entry now standing for it (an entry's slot is the token whose position it carries: its own
token if kept, the cluster's medoid if merged), or -1 if the token was evicted.

How each kind of change is followed:

* Selection (keep / evict / merge) of the keep + evict + merge family is read from the policy's ``on_select`` hook,
  which hands over each layer's block before compression, the kept entries, the entries sent to the merge and the
  merge's output. The merge's output does not say which cluster each member joined, so the mixin replays the merge
  on the same inputs with a copy of the policy's random generator, taken just before the compression, through the
  merge's own clustering functions (``merge.kcenter_kmeans``). The replay is accepted only if it yields exactly the
  merge's output entries (the same medoids); otherwise that layer falls back to the nearest merged entry by cosine of
  the un-rotated keys, and ``assignments["nearest"]`` counts it. The policy's own generator is never
  touched, so compression is the same with or without tracking.
* Pure eviction (e.g. ``h2o``, which has no selection hook) and whole-picture eviction are read from the
  cache after every step: a token whose entry is no longer stored becomes -1.

A registered policy that merges without the ``on_select`` hook would be followed as if it only evicted; the demo's
sides are the keep + evict + merge family and ``h2o``, for which this is exact.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch

from ..cache.kvcache import Block
from ..compression import merge
from ..policies import make
from ..policies.base import Policy


@dataclass
class _Compression:
    """What the replay of one compression's merge needs, captured as it starts."""

    runner: object  # ktv.runtime.Runner
    generator_state: torch.Tensor  # the policy's generator before the merge drew from it
    entries: list[int]  # entries per layer the picture is brought to


def remap(owner: torch.Tensor, old_slots: torch.Tensor, new_slots: torch.Tensor) -> torch.Tensor:
    """``owner`` ([n] slots, -1 evicted) after entries ``old_slots`` became ``new_slots`` (aligned; -1: evicted).
    Tokens whose entry is not among ``old_slots`` keep their value."""
    out = owner.clone()
    if len(old_slots) == 0:
        return out
    order = torch.argsort(old_slots)
    sorted_old = old_slots[order]
    live = out >= 0
    pos = torch.searchsorted(sorted_old, out[live]).clamp(max=len(sorted_old) - 1)
    found = sorted_old[pos] == out[live]
    vals = out[live]
    vals[found] = new_slots[order][pos[found]]
    out[live] = vals
    return out


class OwnerTracking:
    """Mixin for a registered policy class: records ``owners`` (module docstring) without changing compression.

    ``owners[image][layer]``: LongTensor [tokens of the picture], the slot of the entry standing for each token, -1
    where evicted (absent while the picture is uncompressed). ``assignments``: merged layers whose members were
    assigned exactly (``"exact"``) or by the nearest-key fallback (``"nearest"``)."""

    def start(self, runner) -> None:
        super().start(runner)
        self.owners: dict[int, list[torch.Tensor]] = {}
        self.assignments = {"exact": 0, "nearest": 0}
        self._compression: _Compression | None = None

    def on_step(self, ctx) -> None:
        super().on_step(ctx)
        self._drop_unstored(ctx.runner)

    def compress(self, ctx, image: int, seg: int, entries: list[int]) -> None:
        self._compression = _Compression(ctx.runner, ctx.generator.get_state(), list(entries))
        try:
            super().compress(ctx, image, seg, entries)
        finally:
            self._compression = None

    def on_select(self, image: int, before: dict, plan: dict, mids: dict, merged: dict, out: dict) -> None:
        super().on_select(image, before, plan, mids, merged, out)
        c = self._compression
        if c is None:  # selection outside a compression (not done by the demo's policies): nothing to follow
            return
        owners = self._owners_of(c.runner, image)
        members = self._merge_targets(c, plan, mids, merged) if mids else {}
        for layer, b in before.items():
            if layer not in plan:
                continue
            new = torch.full((b.m,), -1, dtype=torch.long)
            keep = plan[layer].cpu()
            new[keep] = b.slots[keep]
            if layer in members:
                new[torch.isin(b.slots, mids[layer].slots)] = members[layer]  # mids: b's entries in b's order
            owners[layer] = remap(owners[layer], b.slots, new)

    # ----- helpers

    def _owners_of(self, runner, image: int) -> list[torch.Tensor]:
        if image not in self.owners:
            s, e = runner.image_spans[image]
            self.owners[image] = [torch.arange(s, e) for _ in range(runner.cache.num_layers)]
        return self.owners[image]

    def _merge_targets(self, c: _Compression, plan: dict, mids: dict, merged: dict) -> dict[int, torch.Tensor]:
        """{layer: [mids[layer].m] slot of the merged entry each entry sent to the merge joined}: the replayed
        assignment where it reproduces the merge's output, else the nearest merged entry."""
        want = {layer: c.entries[layer] - len(plan[layer]) for layer in mids}
        replayed = _replay_merge(c, mids, want, self.config.kmeans_iters)
        targets = {}
        for layer, mid in mids.items():
            result = merged[layer]
            target = replayed.get(layer, mid.slots)  # layers already within their count are not merged
            if torch.equal(torch.unique(target), torch.unique(result.slots)):
                targets[layer] = target
                self.assignments["exact"] += 1
            else:
                targets[layer] = _nearest(c.runner, mid, result)
                self.assignments["nearest"] += 1
        return targets

    def _drop_unstored(self, runner) -> None:
        """Tokens whose entry the cache no longer holds (evicted, or the whole picture evicted) become -1."""
        cache = runner.cache
        for image, (s, e) in enumerate(runner.image_spans):
            seg = cache.segment_of_image(image)
            if image not in self.owners and all(cache.entries(layer, seg) == e - s
                                                for layer in range(cache.num_layers)):
                continue  # still whole
            owners = self._owners_of(runner, image)
            for layer in range(cache.num_layers):
                stored = cache.get_block(layer, seg).slots
                owners[layer] = torch.where(torch.isin(owners[layer], stored), owners[layer], -1)


@torch.inference_mode()
def _replay_merge(c: _Compression, blocks: dict, counts: dict, iters: int) -> dict[int, torch.Tensor]:
    """The clustering of ``merge.merge_originals`` / ``merge.remerge`` on ``blocks`` into ``counts`` entries per
    layer, from a copy of the generator as it was before the merge: {layer: [m] slot of the medoid of each entry's
    cluster} (the slot its merged entry carries). Both merges cluster the layers that need it in the same order,
    with k-center seeds drawn from the generator, then k-means weighted by each entry's mean head mass (1 for
    original tokens, where it equals the unweighted k-means), and represent a cluster by its member closest to the
    centroid."""
    r = c.runner
    generator = torch.Generator()
    generator.set_state(c.generator_state)
    work = {layer: counts[layer] for layer in blocks if counts[layer] < blocks[layer].m}
    out = {}
    for k, layers in merge.layers_by_count(work):
        xs = [merge.unit_rows(merge.unrope(r.adapter, r.positions, blocks[layer])) for layer in layers]
        weights = [blocks[layer].bias.exp().mean(0) for layer in layers]
        for layer, x, (assign, cent) in zip(layers, xs, merge.kcenter_kmeans(xs, k, generator, weights=weights,
                                                                              iters=iters)):
            order = torch.argsort((x * cent[assign]).sum(-1), descending=True)  # each cluster's medoid first
            first = torch.full((k,), x.shape[0], device=x.device).scatter_reduce(
                0, assign[order], torch.arange(x.shape[0], device=x.device), reduce="amin")
            medoid = order[first.clamp(max=x.shape[0] - 1)]  # (empty clusters are never looked up)
            out[layer] = blocks[layer].slots[medoid[assign].cpu()]
    return out


def _nearest(runner, mid: Block, result: Block) -> torch.Tensor:
    """Fallback assignment: each entry of ``mid`` to the entry of ``result`` closest by cosine of the un-rotated
    keys (both KV heads), as the merge's k-means measures it; a medoid always maps to itself."""
    x = merge.unit_rows(merge.unrope(runner.adapter, runner.positions, mid))
    y = merge.unit_rows(merge.unrope(runner.adapter, runner.positions, result))
    target = result.slots[(x @ y.T).argmax(-1).cpu()]
    is_medoid = torch.isin(mid.slots, result.slots)
    return torch.where(is_medoid, mid.slots, target)


def tracked_policy(name: str) -> Policy:
    """The registered policy ``name`` (``ktv.policies.make``) with ``OwnerTracking`` mixed in. The class
    comes from the registry, so the demo runs whatever the experiments register under that name."""
    base = type(make(name))
    cls = type(f"Tracked{base.__name__}", (OwnerTracking, base), {"__doc__": f"``{name}`` with OwnerTracking."})
    return cls()
