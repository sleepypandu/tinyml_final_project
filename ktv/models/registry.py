"""Model loading by name, and the adapter for a loaded model."""

from __future__ import annotations

import torch

from .base import ModelAdapter
from .qwen_vl import QwenVLAdapter

# HF model class name -> adapter class. Add a line (and an adapter) to support another family.
ADAPTERS: dict[str, type[ModelAdapter]] = {
    "Qwen2_5_VLForConditionalGeneration": QwenVLAdapter,
    "Qwen2VLForConditionalGeneration": QwenVLAdapter,
}

DEFAULT_MODEL = "Qwen/Qwen2.5-VL-3B-Instruct"


def adapter_for(model, processor) -> ModelAdapter:
    name = type(model).__name__
    if name not in ADAPTERS:
        raise ValueError(f"no adapter for {name}; known: {sorted(ADAPTERS)}")
    return ADAPTERS[name](model, processor)


def load(name: str = DEFAULT_MODEL, device: str = "cpu", dtype: torch.dtype = torch.bfloat16,
         max_image_tokens: int = 512) -> ModelAdapter:
    """Load model + processor from the Hub (or cache) and wrap them in their adapter."""
    from transformers import AutoModelForImageTextToText, AutoProcessor

    processor = AutoProcessor.from_pretrained(name)
    model = AutoModelForImageTextToText.from_pretrained(name, dtype=dtype).to(device).eval()
    adapter = adapter_for(model, processor)
    adapter.set_max_image_tokens(max_image_tokens)
    return adapter
