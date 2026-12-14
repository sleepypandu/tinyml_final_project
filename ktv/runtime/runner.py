"""Multi-turn driver: feeds a conversation incrementally through the model, with K/V in a ``KVCache``.

Each ``feed`` re-renders the whole conversation with the chat template, checks that the already-fed tokens are
unchanged, and runs only the new suffix. Positions come from the adapter on the full conversation, so they stay
correct whatever the cache has removed: the runner keeps logical token positions; the cache holds what is left.
"""

from __future__ import annotations

import copy

import torch

from ..bench import timing
from ..cache.kvcache import KVCache
from ..models.base import ModelAdapter
from .attention import ATTN_NAME, active, register
from .conversation import Conversation


def _runs(mask: torch.Tensor) -> list[tuple[int, int]]:
    """[start, end) spans of consecutive True values in a 1-D mask."""
    edges = torch.cat([torch.tensor([False]), mask.bool().cpu(), torch.tensor([False])]).int().diff()
    starts = (edges == 1).nonzero().squeeze(1).tolist()
    ends = (edges == -1).nonzero().squeeze(1).tolist()
    return list(zip(starts, ends))


class Runner:
    """One conversation's state: logical tokens and positions, image spans, and the cache."""

    def __init__(self, adapter: ModelAdapter, packed: bool = True):
        register()
        self.adapter = adapter
        self.model, self.processor = adapter.model, adapter.processor
        self.device = adapter.device
        self.cache = KVCache(adapter.num_layers, adapter.num_kv_heads, adapter.head_dim, adapter.dtype, self.device,
                             packed=packed)
        self.ids = torch.empty(1, 0, dtype=torch.long)  # logical tokens fed so far (CPU)
        self.positions: torch.Tensor | None = None  # their positions (CPU), last dim = tokens
        self.image_spans: list[tuple[int, int]] = []  # [start, end) of each image's tokens
        self.image_grids: list[tuple[int, int]] = []  # (rows, cols) of each image's token grid
        self.n_images = 0
        self.last_pos: torch.Tensor | None = None  # position of the last fed token (model shape, on device)
        self.last_logits: torch.Tensor | None = None  # [1, vocab] logits after the last fed token

    @torch.inference_mode()
    def feed(self, conv: Conversation, add_generation_prompt: bool) -> torch.Tensor | None:
        """Run the part of ``conv`` not yet fed. Returns logits [1, n_new, vocab]."""
        a = self.adapter
        enc = conv.encode(add_generation_prompt)
        ids = enc["input_ids"]
        n_old = self.ids.shape[1]
        if not torch.equal(ids[:, :n_old], self.ids):
            raise ValueError("re-rendered conversation changed tokens that were already fed")
        if ids.shape[1] == n_old:
            return None
        pos = a.positions(enc)  # [..., T]
        extra = a.new_vision_inputs(enc, self.n_images)
        new_pos = pos[..., n_old:].unsqueeze(-2).to(self.device)  # [3, 1, n] for M-RoPE
        with timing.stage("prefill"):
            out = self._forward(input_ids=ids[:, n_old:].to(self.device), position_ids=new_pos, **extra)
        spans = _runs(a.image_token_mask(enc))
        self.cache.commit(self._segments(spans, n_old, ids.shape[1]))
        self.ids, self.positions = ids, pos
        self.image_spans = spans
        self.image_grids = a.image_grids(enc)
        self.n_images = a.n_images(enc)
        self.last_pos = new_pos[..., -1:]
        self.last_logits = out.logits[:, -1]
        return out.logits

    def _segments(self, spans, start, end):
        """(kind, start, end, image) runs covering logical tokens [start, end)."""
        out, pos = [], start
        for i, (s, e) in enumerate(spans):
            if e <= start:
                continue
            if s < start:
                raise ValueError("an image straddles two feeds")
            if s > pos:
                out.append(("text", pos, s, None))
            out.append(("image", s, e, i))
            pos = e
        if pos < end:
            out.append(("text", pos, end, None))
        return out

    def forward_suffix(self, conv: Conversation, add_generation_prompt: bool):
        """Logits [1, n_new, vocab] of the part of ``conv`` not yet fed, WITHOUT committing it to the cache, with
        autograd on (LoRA training through the compressed cache). Returns (logits, new token ids)."""
        if self.model.training and getattr(self.model, "is_gradient_checkpointing", False):
            # backward would recompute the layers after _forward has removed the cache's attention hook
            raise RuntimeError("gradient checkpointing cannot recompute attention through the KV cache; disable it")
        enc = conv.encode(add_generation_prompt)
        ids = enc["input_ids"]
        n_old = self.ids.shape[1]
        if not torch.equal(ids[:, :n_old], self.ids):
            raise ValueError("re-rendered conversation changed tokens that were already fed")
        pos = self.adapter.positions(enc)[..., n_old:].unsqueeze(-2).to(self.device)
        try:
            out = self._forward(input_ids=ids[:, n_old:].to(self.device), position_ids=pos)
        finally:
            self.cache.drop_pending()
        return out.logits, ids[0, n_old:]

    @torch.inference_mode()
    def generate(self, max_new_tokens: int, eos_ids=None) -> list[int]:
        """Greedy decoding from the last fed token. Returns new token ids (including EOS if hit): n tokens take n - 1
        forward passes (the first comes from the last feed's logits; the last is not fed). The fed ones stay pending:
        ``restore`` a checkpoint before feeding more of the conversation (teacher forcing)."""
        if eos_ids is None:
            eos_ids = self.model.generation_config.eos_token_id
        eos = set(eos_ids if isinstance(eos_ids, (list, tuple)) else [eos_ids])
        tokens: list[int] = []
        for i in range(max_new_tokens):
            tok = int(self.last_logits.argmax(-1))
            tokens.append(tok)
            if tok in eos or i == max_new_tokens - 1:
                break
            with timing.stage("decode"):
                self._feed_token(tok)
        return tokens

    def _feed_token(self, tok: int) -> None:
        pos = self.adapter.next_position(self.last_pos)
        out = self._forward(input_ids=torch.tensor([[tok]], device=self.device), position_ids=pos)
        self.ids = torch.cat([self.ids, torch.tensor([[tok]])], dim=1)
        self.positions = torch.cat([self.positions, pos[..., 0, :].cpu()], dim=-1)
        self.last_pos = pos
        self.last_logits = out.logits[:, -1]

    def _forward(self, **kwargs):
        """One forward pass through our cache; restores the model's previous attention setting after."""
        a = self.adapter
        previous = a.text_config._attn_implementation
        a.set_text_attention(ATTN_NAME)
        try:
            with active(self.cache):
                return self.model(use_cache=False, **kwargs)
        finally:
            a.set_text_attention(previous)

    def checkpoint(self):
        return (self.ids.shape[1], self.n_images, self.cache.checkpoint(), self.last_pos, self.last_logits)

    def restore(self, ckpt) -> None:
        """Undo everything since ``ckpt`` (e.g. generated tokens)."""
        n_tokens, n_images, cache_ckpt, last_pos, last_logits = ckpt
        self.ids = self.ids[:, :n_tokens]
        self.positions = self.positions[..., :n_tokens]
        self.n_images = n_images
        self.cache.restore(cache_ckpt)
        self.last_pos, self.last_logits = last_pos, last_logits

    def fork(self) -> Runner:
        """Independent copy of this conversation state (shares the model and, copy-on-write, the cache tensors)."""
        new = copy.copy(self)
        new.cache = self.cache.fork()
        new.image_spans, new.image_grids = list(self.image_spans), list(self.image_grids)
        return new

    def text_position(self) -> int:
        """Text position of the last fed token (for placing synthetic queries after the cache)."""
        return int(self.last_pos.max())
