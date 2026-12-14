"""Exact memory of compressed image entries, and the most entries a budget allows.

Every count here is what ``ktv.cache.kvcache.KVCache`` actually stores for a compressed image in one layer
(``ktv.compression.quant.QuantSpec`` storage), with H KV heads of head_dim d:

* per entry: H*d*(key_bits + value_bits) bits of codes, a lo and a scale per value group (H*d/group*2 metadata
  numbers), one bias per KV head (H metadata numbers) and a 16-bit slot id (its token, for RoPE when re-merging);
* per image and layer: the key grid, a lo and a scale per channel (H*d*2 metadata numbers).

Budgets are in "16-bit entries": one entry of one layer at 16 bits (2*H*d*16 bits).
"""

from __future__ import annotations

import math

import torch

SLOT_BITS = 16


def _meta_bits(spec) -> int:
    return torch.finfo(spec.meta_dtype).bits


def entry_bits(spec, n_kv: int, head_dim: int) -> float:
    meta = _meta_bits(spec)
    groups = head_dim // min(spec.group, head_dim)
    return n_kv * head_dim * (spec.key_bits + spec.value_bits) + n_kv * groups * 2 * meta + n_kv * meta + SLOT_BITS


def image_bits(spec, n_kv: int, head_dim: int) -> float:
    return n_kv * head_dim * 2 * _meta_bits(spec)


def dense_entry_bits(n_kv: int, head_dim: int, bits: int = 16) -> float:
    return 2 * n_kv * head_dim * bits


def storage_cost(m: int, spec, n_kv: int, head_dim: int) -> float:
    """Memory per stored entry, as a fraction of a 16-bit entry, when an image keeps m entries in a layer."""
    return (entry_bits(spec, n_kv, head_dim) + image_bits(spec, n_kv, head_dim) / max(m, 1)) / dense_entry_bits(
        n_kv, head_dim)


def fit_entries(n: int, budget: float, cost) -> int:
    """The most entries (at most n) an image can keep in one layer within ``budget`` 16-bit entries, where
    ``cost(m)`` is the per-entry cost (a fraction of a 16-bit entry) at m entries."""
    def fits(k: int) -> bool:  # total memory k * cost(k) only grows with k, so the feasible k form a prefix
        return k * cost(k) <= budget + 1e-6

    k = min(n, math.floor(budget / cost(max(n, 32)) + 1e-6))
    while k > 0 and not fits(k):
        k -= 1
    while k < n and fits(k + 1):
        k += 1
    return k


def fit_layer_entries(n: int, budget: float, weights: list[float], cost, caps: list[int] | None = None,
                      n_min: int = 8) -> list[int]:
    """Entries per layer in proportion to ``weights`` within ``budget`` 16-bit entries summed over the layers, each
    layer charged exactly (``cost`` of its own count): the largest common scale s with entries round(s * weight),
    at least ``n_min`` (never more than a uniform split would give), at most ``caps`` (e.g. what each layer holds
    now: RAM only) and n."""
    caps = [n] * len(weights) if caps is None else [min(n, c) for c in caps]
    floor = min(n_min, fit_entries(n, budget / len(weights), cost))  # the floor always fits

    def entries(scale: float) -> list[int]:
        return [min(c, max(floor, round(scale * w))) for w, c in zip(weights, caps)]

    def total(ms: list[int]) -> float:
        return sum(m * cost(m) for m in ms)

    lo, hi = 0.0, 4.0 * n / max(min(weights), 1e-6)
    for _ in range(60):  # entries(scale) only grow with the scale, so the feasible scales form a prefix
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if total(entries(mid)) <= budget + 1e-6 else (lo, mid)
    return entries(lo)
