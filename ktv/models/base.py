"""Model adapters: every model-specific touch point of the KV-cache runtime and the compression code, in one place.

The rest of ``ktv`` only talks to a ``ModelAdapter``: layer/head/dimension counts, rotary embeddings (to undo and
redo RoPE on cached keys), position ids for a rendered conversation, which tokens are image tokens, the vision
inputs of newly shown images, the stop token, and the query projections the synthetic query bank is built from.

A new model family needs a subclass (see ``ktv.models.qwen_vl``) and a ``registry.register`` line.
"""

from __future__ import annotations

import torch


def rotate_half(x: torch.Tensor) -> torch.Tensor:
    """The standard RoPE helper: (x1, x2) -> (-x2, x1) over the two halves of the last dim."""
    x1, x2 = x.chunk(2, dim=-1)
    return torch.cat((-x2, x1), dim=-1)


class ModelAdapter:
    """Base class. Subclasses implement the abstract methods; the defaults cover HF decoder-only conventions."""

    #: chat-template stop token (end of an assistant turn)
    stop_token: str = "<|im_end|>"

    def __init__(self, model, processor):
        self.model = model
        self.processor = processor

    # ---- structure -------------------------------------------------------------------------------------------
    @property
    def language_model(self):
        raise NotImplementedError

    @property
    def text_config(self):
        return self.language_model.config

    @property
    def layers(self):
        return self.language_model.layers

    @property
    def num_layers(self) -> int:
        return self.text_config.num_hidden_layers

    @property
    def num_heads(self) -> int:
        return self.text_config.num_attention_heads

    @property
    def num_kv_heads(self) -> int:
        return self.text_config.num_key_value_heads

    @property
    def head_dim(self) -> int:
        cfg = self.text_config
        return getattr(cfg, "head_dim", None) or cfg.hidden_size // cfg.num_attention_heads

    @property
    def device(self) -> torch.device:
        return next(self.model.parameters()).device

    @property
    def dtype(self) -> torch.dtype:
        return next(self.model.parameters()).dtype

    def set_text_attention(self, name: str) -> None:
        """Switch only the language model's attention implementation (the vision tower keeps its own)."""
        lm = self.language_model
        lm.config._attn_implementation = name
        layer_cfg = lm.layers[0].self_attn.config
        if layer_cfg is not lm.config:  # defensive: sub-modules normally share the config object
            layer_cfg._attn_implementation = name

    # ---- rotary embeddings ----------------------------------------------------------------------------------
    def cos_sin(self, positions: torch.Tensor, device) -> tuple[torch.Tensor, torch.Tensor, float]:
        """fp32 cos and sin [n, head_dim] for positions (model-specific shape, may be fractional), plus the
        rotary module's attention scaling (1.0 for standard RoPE)."""
        raise NotImplementedError

    @staticmethod
    def apply_rope(k: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
        """Rotate keys [..., n, head_dim] with cos/sin [n, head_dim] (the formula HF models use)."""
        return k * cos + rotate_half(k) * sin

    @staticmethod
    def invert_rope(k: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, scaling: float = 1.0) -> torch.Tensor:
        """Inverse of ``apply_rope`` (cos and sin include ``scaling``, so divide by its square)."""
        return (k * cos - rotate_half(k) * sin) / scaling**2

    def text_positions_after(self, position: int, offsets: torch.Tensor) -> torch.Tensor:
        """Positions of text tokens ``offsets`` after text position ``position`` (for the synthetic query bank)."""
        raise NotImplementedError

    # ---- inputs ---------------------------------------------------------------------------------------------
    def positions(self, enc) -> torch.Tensor:
        """Position ids for a whole rendered conversation (model-specific shape, last dim = tokens)."""
        raise NotImplementedError

    def next_position(self, last: torch.Tensor) -> torch.Tensor:
        """Position of the text token after the one at ``last``."""
        return last + 1

    def image_token_mask(self, enc) -> torch.Tensor:
        """Bool [T]: which tokens of the rendered conversation are image (placeholder) tokens."""
        raise NotImplementedError

    def new_vision_inputs(self, enc, n_seen: int) -> dict:
        """Model kwargs for the images of ``enc`` after the first ``n_seen`` (already encoded)."""
        raise NotImplementedError

    def n_images(self, enc) -> int:
        raise NotImplementedError

    def image_grids(self, enc) -> list[tuple[int, int]]:
        """(rows, cols) of each image's token grid, in order (for spatial baselines)."""
        raise NotImplementedError

    def set_max_image_tokens(self, n: int) -> None:
        raise NotImplementedError

    def image_tokens(self, image) -> int:
        """How many tokens a PIL image becomes (without running the model)."""
        raise NotImplementedError

    @property
    def stop_token_id(self) -> int:
        return self.processor.tokenizer.convert_tokens_to_ids(self.stop_token)

    # ---- weights (synthetic query bank) ---------------------------------------------------------------------
    def query_projection(self, layer: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
        """(input-norm gain [hidden], q_proj weight [H_q * d, hidden], q_proj bias or None) of a layer."""
        mod = self.layers[layer]
        q = mod.self_attn.q_proj
        return mod.input_layernorm.weight, q.weight, q.bias
