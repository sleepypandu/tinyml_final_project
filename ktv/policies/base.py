"""The policy interface, the policy registry, and the equal-share budget split most policies use.

A policy is called after every step of a session (``on_step``: after each image arrives, and once more before the
final questions) and must leave the images' KV memory within ``ctx.budget_bytes``, measured on the real cache. It
works in RAM only: whatever it removes or merges away is gone. Policies differ in how they shrink one image (select,
merge, evict, pool), how they store it, and whether they refit it.

Register a policy class with ``@register("name")``; ``make("name")`` builds one.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch

from ..cache import accounting
from ..compression.allocate import layer_weights, water_fill
from ..compression.bank import QueryBank
from ..compression.quant import QuantSpec

REGISTRY: dict[str, type] = {}


def register(name: str):
    """Class decorator: register a policy under ``name`` (also its ``name`` attribute, used to label result rows)."""
    def deco(cls):
        if name in REGISTRY:
            raise ValueError(f"policy {name!r} registered twice")
        cls.name = name
        REGISTRY[name] = cls
        return cls
    return deco


def make(name: str, **options) -> Policy:
    if name not in REGISTRY:
        raise ValueError(f"unknown policy {name!r}; known: {sorted(REGISTRY)}")
    return REGISTRY[name](**options)


@dataclass
class StepContext:
    runner: object  # ktv.runtime.Runner
    step: int | None  # image index just shown (None: the question phase after the last image)
    budget_bytes: float  # image KV allowed after this step (bytes)
    generator: torch.Generator  # the run's random draws (seeded per session)
    own: list  # per image: its own queries at ingest ({layer: [H_q, n, d]}) until first used, else None
    bank: QueryBank | None  # synthetic reference queries (policies with ``needs_bank``)
    cap: float | None = None  # the arm's cap (fraction of the session's 16-bit image KV)
    session_id: str = ""
    template: dict | None = None  # the latest image turn's chat-template query vectors (``needs_template_queries``)


class Policy:
    name = "base"
    needs_own_queries = False  # record each image's queries at ingest (``ctx.own``)
    needs_bank = False  # the synthetic query bank (``ctx.bank``)
    needs_template_queries = False  # the assistant chat-template queries after each image turn (``ctx.template``)

    def start(self, runner) -> None:
        """Called once per session, before the first step."""

    def on_step(self, ctx: StepContext) -> None:
        raise NotImplementedError

    def labels(self, runner) -> list[str]:
        """Per image: storage and share of entries kept, for the result rows (e.g. "k3v2i_6", "16b100")."""
        return []


def tokens_from_bytes(cache, nbytes: float) -> float:
    """Bytes -> 16-bit token equivalents averaged over layers (the unit budgets are planned in)."""
    return nbytes / (cache.num_layers * accounting.dense_entry_bits(cache.n_kv, cache.head_dim) / 8)


@dataclass
class ImageState:
    assigned: float = 1.0  # memory as a fraction of its 16-bit size (1 = whole)
    storage: object = 16  # 16 while whole, then the storage name ("evicted" once dropped)
    entries: float = 1.0  # entries kept (fraction, mean over layers)
    layer_entries: list | None = None  # entries per layer (None while whole)


class EqualShare(Policy):
    """Every image gets the same fraction of its 16-bit size within the budget (water-filling; shares only shrink,
    since what is merged away is gone), split across layers by ``layer_weights`` (the first 10/36 of the layers get a
    third of the entries of the others) with each layer's storage, metadata included, charged exactly. Subclasses
    say how one image is brought to its per-layer entry counts (``compress``)."""

    spec: QuantSpec = None  # storage of compressed images

    def __init__(self):
        self.images: list[ImageState] = []
        self.cost_fn = None  # override (tests): cost(m) per entry as a fraction of a 16-bit entry

    def start(self, runner) -> None:
        self.images = []

    def cost(self, cache):
        if self.cost_fn is not None:
            return self.cost_fn
        spec, h, d = self.spec, cache.n_kv, cache.head_dim
        return lambda m: accounting.storage_cost(m, spec, h, d)

    def on_step(self, ctx: StepContext) -> None:
        runner = ctx.runner
        cache = runner.cache
        sizes = [e - s for s, e in runner.image_spans]
        while len(self.images) < len(sizes):
            self.images.append(ImageState())
        cost = self.cost(cache)
        L = cache.num_layers
        plan = self._plan(ctx, sizes, tokens_from_bytes(cache, ctx.budget_bytes), cost, L)
        self.begin_step(ctx)
        for k, entries in plan.items():
            n, im = sizes[k], self.images[k]
            self.compress(ctx, k, cache.segment_of_image(k), entries)
            ctx.own[k] = None  # an image's own queries serve its first compression only
            im.layer_entries = entries
            im.assigned = sum(m * cost(m) for m in entries) / (L * n)
            im.storage, im.entries = self.spec.name, sum(entries) / L / n

    def _plan(self, ctx: StepContext, sizes: list[int], budget_tokens: float, cost, L: int) -> dict[int, list[int]]:
        """Entries per layer for every image to (re)compress this step. An image whose share cannot pay for one
        entry in every layer (its quantization metadata included) is evicted first, the smallest share first, and the
        budget is re-split among the others before anything is compressed."""
        while True:
            plan, poor = {}, []
            shares = water_fill(sizes, budget_tokens, [im.assigned for im in self.images])
            for k, (n, f) in enumerate(zip(sizes, shares)):
                im = self.images[k]
                if f >= 1.0 - 1e-9 or im.storage == "evicted":
                    continue
                entries = accounting.fit_layer_entries(n, L * f * n, layer_weights(L), cost, caps=im.layer_entries)
                if min(entries) == 0:
                    poor.append((f * n, k))
                    continue
                fraction = sum(m * cost(m) for m in entries) / (L * n)
                if abs(fraction - im.assigned) < 1e-9 and im.storage == self.spec.name:
                    continue  # already there
                plan[k] = entries
            if not poor:
                return plan
            self._evict(ctx, min(poor)[1])

    def _evict(self, ctx: StepContext, k: int) -> None:
        cache = ctx.runner.cache
        cache.drop(cache.segment_of_image(k))
        ctx.own[k] = None
        im = self.images[k]
        im.layer_entries, im.assigned, im.storage, im.entries = [0] * cache.num_layers, 0.0, "evicted", 0.0

    def begin_step(self, ctx: StepContext) -> None:
        """Hook after this step's evictions, before its images are compressed (e.g. to score the cache once)."""

    def compress(self, ctx: StepContext, image: int, seg: int, entries: list[int]) -> None:
        raise NotImplementedError

    def labels(self, runner) -> list[str]:
        return ["evicted" if im.storage == "evicted" else
                f"{im.storage}b{round(100 * im.entries)}" if isinstance(im.storage, int)
                else f"{im.storage}_{round(100 * im.entries)}" for im in self.images]


class PerLayer(EqualShare):
    """An equal-share policy that shrinks every layer of an image independently with ``shrink(ctx, image, seg,
    layer, block, k) -> block`` and stores the result in ``spec`` as is (no refit)."""

    def compress(self, ctx, image, seg, entries):
        from ..compression.refit import quantize_block

        cache = ctx.runner.cache
        for layer, k in enumerate(entries):
            block = cache.get_block(layer, seg)
            quantize_block(cache, layer, seg, self.shrink(ctx, image, seg, layer, block, k), self.spec)

    def shrink(self, ctx, image, seg, layer, block, k):
        raise NotImplementedError
