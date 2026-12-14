"""How a memory budget is split: across images (equal shares, by water-filling) and across layers."""

from __future__ import annotations

EARLY_DEPTH = 10 / 36  # the first 10 of Qwen2.5-VL-3B's 36 layers, which put far less of their attention on the
# image than the middle layers do
EARLY_WEIGHT = 1 / 3  # their entries relative to every other layer's


def layer_weights(num_layers: int, early_weight: float = EARLY_WEIGHT, early_depth: float = EARLY_DEPTH) -> list:
    """Relative entries per layer: ``early_weight`` in the first ``early_depth`` of the layers, else 1."""
    n_early = round(early_depth * num_layers)
    return [early_weight if layer < n_early else 1.0 for layer in range(num_layers)]


def water_fill(sizes: list[int], budget: float, ceilings: list[float]) -> list[float]:
    """Per-image fractions: the largest common level f with sum(min(ceiling_i, f) * size_i) <= budget,
    each image taking min(its ceiling, f)."""
    if sum(c * n for c, n in zip(ceilings, sizes)) <= budget:
        return list(ceilings)
    remaining, rest = budget, sum(sizes)
    for c, n in sorted(zip(ceilings, sizes)):
        level = remaining / rest  # if every image not yet capped took the same fraction
        if c >= level:
            return [min(ceiling, level) for ceiling in ceilings]
        remaining, rest = remaining - c * n, rest - n
    raise AssertionError("unreachable: the ceilings exceed the budget")
