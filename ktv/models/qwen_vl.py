"""Qwen2-VL and Qwen2.5-VL (every size: 2B/3B/7B/32B/72B share these classes).

Both use multimodal RoPE (M-RoPE): positions are [3, T] (temporal, height, width); text tokens advance all three
axes together, image tokens get grid coordinates. ``get_rope_index`` computes them for a whole conversation.
"""

from __future__ import annotations

import torch

from .base import ModelAdapter

PATCH_PIXELS = 28  # one visual token covers 28 x 28 pixels (14 px patches, 2 x 2 merged)


class QwenVLAdapter(ModelAdapter):
    stop_token = "<|im_end|>"

    @property
    def language_model(self):
        return self.model.model.language_model

    def cos_sin(self, positions: torch.Tensor, device):
        """``positions``: [3, n] M-RoPE positions (may be fractional)."""
        rotary = self.language_model.rotary_emb
        anchor = torch.empty(0, device=device, dtype=torch.float32)  # only sets the output device and dtype
        cos, sin = rotary(anchor, positions.to(device=device, dtype=torch.float32)[:, None, :])
        return cos[0], sin[0], float(getattr(rotary, "attention_scaling", 1.0))

    def text_positions_after(self, position: int, offsets: torch.Tensor) -> torch.Tensor:
        return (position + offsets).float()[None].expand(3, -1)

    def positions(self, enc) -> torch.Tensor:
        ids = enc["input_ids"]
        mm_types = enc.get("mm_token_type_ids")
        if mm_types is None:
            mm_types = torch.zeros_like(ids)
        pos, _ = self.model.model.get_rope_index(ids, mm_types, image_grid_thw=enc.get("image_grid_thw"))
        return pos[:, 0]  # [3, T]

    def image_token_mask(self, enc) -> torch.Tensor:
        mm_types = enc.get("mm_token_type_ids")
        if mm_types is not None:
            return mm_types[0] == 1
        pad = self.processor.tokenizer.convert_tokens_to_ids("<|image_pad|>")
        return enc["input_ids"][0] == pad

    def n_images(self, enc) -> int:
        grid = enc.get("image_grid_thw")
        return 0 if grid is None else grid.shape[0]

    def new_vision_inputs(self, enc, n_seen: int) -> dict:
        grid = enc.get("image_grid_thw")
        if grid is None or grid.shape[0] <= n_seen:
            return {}
        start = int(grid[:n_seen].prod(-1).sum())  # patches of the images already encoded
        return {"pixel_values": enc["pixel_values"][start:].to(self.device),
                "image_grid_thw": grid[n_seen:].to(self.device)}

    def image_grids(self, enc) -> list[tuple[int, int]]:
        grid = enc.get("image_grid_thw")
        if grid is None:
            return []
        merge = self.processor.image_processor.merge_size
        return [(int(h) // merge, int(w) // merge) for _, h, w in grid.tolist()]

    def image_tokens(self, image) -> int:
        ip = self.processor.image_processor
        grid = ip(images=[image], return_tensors="pt")["image_grid_thw"][0]
        return int(grid.prod()) // ip.merge_size ** 2

    def set_max_image_tokens(self, n: int) -> None:
        self.processor.image_processor.size.longest_edge = n * PATCH_PIXELS * PATCH_PIXELS
