"""The refit's dataset-free reference queries: a bank of synthetic queries built from the model's weights."""

from __future__ import annotations

from dataclasses import dataclass

import torch


@dataclass
class QueryBank:
    """Proxy question queries, un-rotated: [layers, query heads, B tokens, head_dim], with ``offsets`` [B]: each
    query's text position after the end of the cache, so the bank can be placed after any conversation
    (``rotated_after``)."""

    queries: torch.Tensor
    offsets: torch.Tensor

    @classmethod
    def synthetic(cls, adapter, size: int = 1024, seed: int = 0, max_offset: int = 256) -> QueryBank:
        """Data-free proxy queries: per layer, q_proj(g * n) with n ~ N(0, I) (isotropic RMS-normed inputs through the
        layer's own query projection and input-norm gain), un-rotated, at offsets uniform in 1..max_offset. Built from
        the weights alone, so nothing about any dataset goes in and nothing needs storing (regenerated from the
        seed)."""
        gen = torch.Generator().manual_seed(seed)
        out = []
        with torch.no_grad():
            for layer in range(adapter.num_layers):
                g, w, b = adapter.query_projection(layer)
                g, w = g.detach().float().cpu(), w.detach().float().cpu()
                q = (torch.randn(size, g.shape[0], generator=gen) * g) @ w.T
                if b is not None:
                    q = q + b.detach().float().cpu()
                out.append(q.view(size, adapter.num_heads, -1).transpose(0, 1))
        return cls(torch.stack(out).contiguous(), torch.randint(1, max_offset + 1, (size,), generator=gen))

    def rotated_after(self, adapter, position: int, device, dtype: torch.dtype | None = None) -> torch.Tensor:
        """The queries placed after text position ``position``, each at ``position + offset``: [L, H_q, B, d], in
        ``dtype`` (default: float32, as the rotation computes). Rotated one layer at a time, so float32 temporaries
        stay one layer's size."""
        cos, sin, _ = adapter.cos_sin(adapter.text_positions_after(position, self.offsets), device)
        out = torch.empty(self.queries.shape, dtype=dtype or torch.promote_types(self.queries.dtype, cos.dtype),
                          device=device)
        for layer in range(self.queries.shape[0]):
            out[layer] = adapter.apply_rope(self.queries[layer].to(device), cos, sin)
        return out
