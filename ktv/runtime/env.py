"""Process setup shared by the scripts: the MPS memory cap and model loading from command-line options."""

from __future__ import annotations

import os


def cap_mps_memory(high: float = 0.7, low: float = 0.5) -> None:
    """Cap the MPS allocator at ``high`` x the recommended working set (0.7 of an 18 GB Mac's ~12 GiB, room for the
    ~7.5 GB bf16 3B model plus activations). Must run before MPS is first used; env vars set by the user win. The
    low watermark must not exceed the high one (its default, 1.4, would be rejected)."""
    os.environ.setdefault("PYTORCH_MPS_HIGH_WATERMARK_RATIO", str(high))
    os.environ.setdefault("PYTORCH_MPS_LOW_WATERMARK_RATIO", str(low))


def default_device() -> str:
    import torch

    if torch.cuda.is_available():
        return "cuda"
    return "mps" if torch.backends.mps.is_available() else "cpu"


def release_memory() -> None:
    import gc

    import torch

    gc.collect()
    if torch.backends.mps.is_available():
        torch.mps.empty_cache()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
