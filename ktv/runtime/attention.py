"""The "ktv" attention function: routes a language-model layer's attention through a ``KVCache``.

HF never manages a cache here. The runner calls the model with ``use_cache=False`` and explicit ``position_ids``
inside ``with active(cache):``; each layer's new (post-RoPE) keys and values are appended to the cache as pending
tokens and the layer attends over everything the cache holds (``KVCache.attend``). Only the language model uses
this; the vision tower keeps its own attention.
"""

from __future__ import annotations

import contextlib
from collections.abc import Iterator

from transformers import AttentionInterface

ATTN_NAME = "ktv"
_ACTIVE = None


@contextlib.contextmanager
def active(cache) -> Iterator:
    """Route "ktv" attention calls to ``cache`` for the duration of the block."""
    global _ACTIVE
    previous, _ACTIVE = _ACTIVE, cache
    try:
        yield cache
    finally:
        _ACTIVE = previous


def ktv_attention(module, query, key, value, attention_mask=None, scaling=None, dropout=0.0, **kwargs):
    """HF attention-interface function. ``attention_mask`` is ignored (HF passes None for custom names)."""
    cache = _ACTIVE
    if cache is None:
        raise RuntimeError("'ktv' attention called with no active cache; wrap the forward in `with active(cache):`")
    layer = module.layer_idx
    cache.append(layer, key, value)
    if cache.query_log is not None:
        cache.query_log.append((layer, query.detach()))
    if scaling is None:
        scaling = query.shape[-1] ** -0.5
    out = cache.attend(layer, query, scaling)
    return out.transpose(1, 2).contiguous(), None


def register() -> None:
    AttentionInterface.register(ATTN_NAME, ktv_attention)
