"""Device memory in use (allocator statistics) and the cache's own footprint."""

from __future__ import annotations

import torch


def device_bytes() -> int:
    """Bytes currently allocated by tensors on the accelerator (0 on CPU)."""
    if torch.backends.mps.is_available():
        return int(torch.mps.current_allocated_memory())
    if torch.cuda.is_available():
        return int(torch.cuda.memory_allocated())
    return 0




def cache_breakdown(cache) -> dict:
    """The cache's bytes by kind: text, images (dense / compressed), and the measured tensor total."""
    text = img_dense = img_quant = 0.0
    for layer in range(cache.num_layers):
        for seg, s in enumerate(cache.segments):
            b = cache.segment_bytes(layer, seg)
            if s.kind == "text":
                text += b
            elif cache.is_quantized(layer, seg):
                img_quant += b
            else:
                img_dense += b
    return {"text": text, "image_dense": img_dense, "image_compressed": img_quant, "total": text + img_dense + img_quant,
            "tensors": cache.tensor_bytes(), "full_16bit": cache.full_bytes()}
