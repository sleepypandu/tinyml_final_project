"""FLOP counting: PyTorch's dispatcher-level counter per timing stage, plus analytic formulas to cross-check.

``Counter`` wraps ``torch.utils.flop_counter.FlopCounterMode``: it counts matmuls, convolutions and SDPA (2 FLOPs per
multiply-add), not elementwise ops, so it undercounts element-heavy code (bit unpacking, softmax) and counts the
one-hot ``segment_sum`` products at their dense size. The protocol wraps each step's compression in one Counter.
"""

from __future__ import annotations

from torch.utils.flop_counter import FlopCounterMode

from . import timing


class Counter:
    def __init__(self):
        self.mode = FlopCounterMode(display=False)
        self.total = 0

    def __enter__(self):
        self.mode.__enter__()
        return self

    def __exit__(self, *exc):
        self.mode.__exit__(*exc)
        self.total = int(self.mode.get_total_flops())

    def by_stage(self) -> dict:
        return {"compress": self.total}


def decoder_flops_per_token(adapter, context) -> dict:
    """Analytic FLOPs to process one new token: projections + MLP (2 * params touched) and attention (QK^T and PV
    over the cached entries). ``context``: entries attended over, one int for every layer or a list per layer (a
    compressed cache holds different counts per layer)."""
    cfg = adapter.text_config
    h, d, L = cfg.hidden_size, adapter.head_dim, adapter.num_layers
    hq, hkv, inter = adapter.num_heads, adapter.num_kv_heads, cfg.intermediate_size
    per_layer = [context] * L if isinstance(context, int) else list(context)
    proj = 2 * (h * hq * d + 2 * h * hkv * d + hq * d * h)
    mlp = 2 * 3 * h * inter
    attn = sum(2 * 2 * hq * d * c for c in per_layer)
    lm_head = 2 * h * cfg.vocab_size
    return {"linear": L * (proj + mlp) + lm_head, "attention": attn, "total": L * (proj + mlp) + attn + lm_head}


def kv_read_bytes(cache) -> float:
    """Bytes of KV read per decoded token (every stored entry once)."""
    return cache.total_bytes()


__all__ = ["Counter", "decoder_flops_per_token", "kv_read_bytes", "timing"]
