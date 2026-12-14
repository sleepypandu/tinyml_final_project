"""The KV cache: physically compacted, with packed low-bit storage for compressed images.

Logical structure: the conversation is a list of ``Segment``s (runs of text tokens, and one segment per image), in
token order. Every layer stores each segment's entries in one of two contiguous stores:

* the dense store: uncompressed entries (text, and images not yet compressed), K and V in the model dtype, in
  logical order. Their bias is 0 and their tokens are implicit (the segment's span).
* the quantized stores: compressed segments (images, and text turns for policies that compress text), one store
  per storage format (``QuantSpec``) so that, e.g., 4-bit text and 3/2-bit images can sit side by side, and one run
  of entries per segment. Keys and values as packed integer codes (``ktv.compression.quant``, in the format's
  rotated basis), a lo/scale per value group, a bias per KV head (the log of the attention mass the entry stands
  for), and a 16-bit slot id per entry (the token whose RoPE position the entry carries, needed to re-merge it).
  Each segment also keeps its per-channel key grid.

Nothing is masked or kept "just in case": merged-away entries are gone, and ``image_bytes`` / ``total_bytes`` are
the bytes of the tensors actually held. With ``packed=False`` the quantized store keeps dequantized keys and values
instead of codes (bit-identical attention, no unpacking; bytes are then counted as if packed) - handy for debugging
and for checking that packing changes nothing.

Stores are never modified in place: every edit builds new tensors, so ``fork`` and ``checkpoint`` are shallow
copies.

Attention (``attend``) runs over the chunks of a layer without concatenating K/V: the dense store, the tokens of the
current forward ("pending", appended by the forward), and each dequantized quantized store (its logits use the query
rotated into the storage basis, and its output is rotated back). One softmax spans them all.
"""

from __future__ import annotations

import copy
from dataclasses import dataclass, field, replace

import torch

from ..compression.quant import QuantSpec, dequant_keys, dequant_values, hadamard
from . import accounting
from .packing import pack, unpack


@dataclass
class Segment:
    kind: str  # "text" | "image"
    start: int  # logical token span [start, end)
    end: int
    image: int | None = None  # image index (order of appearance)

    @property
    def n(self) -> int:
        return self.end - self.start


@dataclass
class Block:
    """One segment's entries in one layer, for compression code: keys post-RoPE and un-rotated, fp32."""

    k: torch.Tensor  # [H, m, d]
    v: torch.Tensor  # [H, m, d]
    bias: torch.Tensor  # [H, m] fp32 (log of the attention mass each entry stands for)
    slots: torch.Tensor  # [m] long: the logical token each entry's position comes from
    grid: tuple | None = None  # key grid (lo, scale) [H, 1, d] if quantized
    spec: QuantSpec | None = None

    @property
    def m(self) -> int:
        return self.k.shape[1]


@dataclass
class QuantEntries:
    """What ``set_quantized`` stores for one image in one layer (codes unpacked; the cache packs them)."""

    spec: QuantSpec
    k_codes: torch.Tensor  # uint8 [H, m, d]
    k_lo: torch.Tensor  # [H, 1, d] fp32 values of the stored metadata
    k_scale: torch.Tensor
    v_codes: torch.Tensor  # uint8 [H, m, d]
    v_lo: torch.Tensor  # [H, m, G]
    v_scale: torch.Tensor
    bias: torch.Tensor  # [H, m]
    slots: torch.Tensor  # [m]


@dataclass
class _QRun:
    """One segment's run in a quantized store."""

    seg: int
    offset: int
    m: int
    spec: QuantSpec
    k_lo: torch.Tensor  # [H, 1, d] meta dtype
    k_scale: torch.Tensor


@dataclass
class _QStore:
    """A layer's entries in one storage format (``spec``), every segment stored in it back to back."""

    spec: QuantSpec
    qk: torch.Tensor | None = None  # packed [H, T_q, d*kb/8] (or dequantized, rotated basis, if not packed)
    qv: torch.Tensor | None = None
    vlo: torch.Tensor | None = None  # [H, T_q, G] meta dtype
    vscale: torch.Tensor | None = None
    bias: torch.Tensor | None = None  # [H, T_q] meta dtype
    slots: torch.Tensor | None = None  # [T_q] int16
    runs: dict = field(default_factory=dict)  # segment -> _QRun

    def copy(self) -> _QStore:
        new = copy.copy(self)
        new.runs = dict(self.runs)
        return new

    @property
    def size(self) -> int:
        return 0 if self.qk is None else self.qk.shape[1]


@dataclass
class _Layer:
    dense_k: torch.Tensor | None = None  # [H, T_d, d] model dtype
    dense_v: torch.Tensor | None = None
    dense_runs: dict = field(default_factory=dict)  # segment -> (offset, m)
    stores: dict = field(default_factory=dict)  # spec name -> _QStore (compressed segments)
    pending_k: torch.Tensor | None = None  # [1, H, n, d] tokens of the current (uncommitted) forwards
    pending_v: torch.Tensor | None = None

    def copy(self) -> _Layer:
        new = copy.copy(self)
        new.dense_runs, new.stores = dict(self.dense_runs), dict(self.stores)  # stores are replaced, never edited
        return new

    def store_of(self, seg: int) -> _QStore | None:
        return next((st for st in self.stores.values() if seg in st.runs), None)

    @property
    def q_runs(self) -> dict:
        """segment -> _QRun over every quantized store."""
        return {seg: run for st in self.stores.values() for seg, run in st.runs.items()}


def _cat(a, b, dim):
    return b if a is None else torch.cat([a, b], dim=dim)


class KVCache:
    def __init__(self, num_layers: int, n_kv: int, head_dim: int, dtype: torch.dtype, device, packed: bool = True):
        self.num_layers, self.n_kv, self.head_dim = num_layers, n_kv, head_dim
        self.dtype, self.device, self.packed = dtype, torch.device(device), packed
        self.layers = [_Layer() for _ in range(num_layers)]
        self.segments: list[Segment] = []
        self.n_logical = 0  # committed logical tokens
        # When a list, each forward appends (layer, post-RoPE queries [1, H_q, n, d]) (own queries at ingest).
        self.query_log: list | None = None

    # ------------------------------------------------------------------------------------------------- structure
    def image_segments(self) -> list[int]:
        return [i for i, s in enumerate(self.segments) if s.kind == "image"]

    def segment_of_image(self, image: int) -> int:
        return next(i for i, s in enumerate(self.segments) if s.image == image)

    def entries(self, layer: int, seg: int) -> int:
        lay = self.layers[layer]
        if seg in lay.dense_runs:
            return lay.dense_runs[seg][1]
        st = lay.store_of(seg)
        return 0 if st is None else st.runs[seg].m

    def is_quantized(self, layer: int, seg: int) -> bool:
        return self.layers[layer].store_of(seg) is not None

    def pending_len(self) -> int:
        p = self.layers[0].pending_k
        return 0 if p is None else p.shape[2]

    # ------------------------------------------------------------------------------------------------ forward path
    def append(self, layer: int, k: torch.Tensor, v: torch.Tensor) -> None:
        """New tokens of the current forward ([1, H, n, d]); visible to attention, committed by ``commit``."""
        lay = self.layers[layer]
        lay.pending_k, lay.pending_v = _cat(lay.pending_k, k, 2), _cat(lay.pending_v, v, 2)

    def commit(self, spans: list[tuple[str, int, int, int | None]]) -> None:
        """Make the pending tokens part of the cache, as segments (kind, start, end, image) covering them in order.
        A text run right after a dense text segment that ends the dense store joins it."""
        n = self.pending_len()
        if sum(e - s for _, s, e, _ in spans) != n or (spans and spans[0][1] != self.n_logical):
            raise ValueError(f"segments {spans} do not cover the {n} pending tokens after {self.n_logical}")
        lay0 = self.layers[0]
        dense_end = 0 if lay0.dense_k is None else lay0.dense_k.shape[1]
        plan = []  # (segment index, joins an existing run)
        for kind, s, e, image in spans:
            last_i = len(self.segments) - 1
            last = self.segments[last_i] if self.segments else None
            run = lay0.dense_runs.get(last_i) if last is not None else None
            if (kind == "text" and last is not None and last.kind == "text" and last.end == s and run is not None
                    and run[0] + run[1] == dense_end):
                last.end = e
                plan.append((last_i, True))
            else:
                self.segments.append(Segment(kind, s, e, image))
                plan.append((len(self.segments) - 1, False))
            dense_end += e - s
        for lay in self.layers:
            offset = 0 if lay.dense_k is None else lay.dense_k.shape[1]
            lay.dense_k = _cat(lay.dense_k, lay.pending_k[0], 1)
            lay.dense_v = _cat(lay.dense_v, lay.pending_v[0], 1)
            lay.pending_k = lay.pending_v = None
            for (seg, joins), (_, s, e, _) in zip(plan, spans):
                if joins:
                    o, m = lay.dense_runs[seg]
                    lay.dense_runs[seg] = (o, m + e - s)
                else:
                    lay.dense_runs[seg] = (offset, e - s)
                offset += e - s
        self.n_logical += n

    def drop_pending(self) -> None:
        for lay in self.layers:
            lay.pending_k = lay.pending_v = None

    def _dequantized(self, st: _QStore):
        """(keys, values, bias) of a quantized store in its storage basis, model dtype (unpacking if packed)."""
        if st.qk is None or st.qk.shape[1] == 0:
            return None
        if not self.packed:
            return st.qk.float(), st.qv, st.bias.float()
        spec = st.spec
        d = self.head_dim
        kc = unpack(st.qk, spec.key_bits, d)
        runs = sorted(st.runs.values(), key=lambda r: r.offset)
        lo = torch.cat([r.k_lo.float().expand(-1, r.m, -1) for r in runs], 1)
        sc = torch.cat([r.k_scale.float().expand(-1, r.m, -1) for r in runs], 1)
        k = kc.float() * sc + lo  # scores are float32: keep the keys at full precision
        vc = unpack(st.qv, spec.value_bits, d)
        v = dequant_values(vc, st.vlo.float(), st.vscale.float()).to(self.dtype)
        return k, v, st.bias.float()

    def attend(self, layer: int, q: torch.Tensor, scaling: float, chunk: int = 1 << 25) -> torch.Tensor:
        """Attention of queries [1, H_q, n, d] (the last n pending tokens) over the whole layer. Returns
        [1, H_q, n, d] in the query dtype.

        Scores and softmax are computed in float32 (as fused SDPA kernels do internally: bf16 scores of magnitude
        ~50 would be off by ~0.2); the probability-weighted sums of values run in the model dtype."""
        lay = self.layers[layer]
        _, hq, n, d = q.shape
        h = self.n_kv
        g = hq // h
        qg = q[0].reshape(h, g * n, d).float()  # query head j reads KV head j // g
        # chunks: (keys, values, extra, rotation); extra: None (dense), "causal" (pending) or the per-head bias
        keys = [] if lay.dense_k is None or lay.dense_k.shape[1] == 0 else [(lay.dense_k.float(), lay.dense_v, None,
                                                                             None)]
        keys.append((lay.pending_k[0].float(), lay.pending_v[0], "causal", None))
        for st in lay.stores.values():
            quant = self._dequantized(st)
            if quant is not None:
                keys.append((quant[0], quant[1], quant[2], hadamard(d, q.device) if st.spec.rotate else None))
        if torch.is_grad_enabled():  # training through the cache (LoRA): stored tensors were made in inference mode,
            # which autograd cannot save for backward; work on ordinary copies
            keys = [(k.clone(), v.clone(), e.clone() if torch.is_tensor(e) else e, None if r is None else r.clone())
                    for k, v, e, r in keys]
        total = sum(k.shape[1] for k, _, _, _ in keys)
        rows = max(1, min(g * n, chunk // max(1, h * total)))  # bound the [h, rows, total] float32 scores
        outs = []
        for r0 in range(0, g * n, rows):
            outs.append(self._attend_rows(qg[:, r0:r0 + rows], r0, n, scaling, keys, q.dtype))
        return torch.cat(outs, 1).reshape(1, hq, n, d)

    @staticmethod
    def _attend_rows(qs, r0, n, scaling, keys, dtype):
        logits = []
        for k, _, extra, rot in keys:
            lg = ((qs @ rot if rot is not None else qs) @ k.transpose(-1, -2)) * scaling
            if isinstance(extra, str):  # pending tokens: causal within this forward
                tok = (torch.arange(r0, r0 + qs.shape[1], device=qs.device) % n)[:, None]
                cols = torch.arange(k.shape[1], device=qs.device)[None, :]
                lg = lg.masked_fill(cols > tok + (k.shape[1] - n), float("-inf"))
            elif extra is not None:  # compressed entries: per-head log-mass bias
                lg = lg + extra[:, None, :]
            logits.append(lg)
        lens = [x.shape[-1] for x in logits]
        p = torch.cat(logits, -1).softmax(-1)
        out = 0
        for part, (_, v, _, rot) in zip(p.split(lens, -1), keys):
            o = part.to(v.dtype) @ v
            out = out + (o.float() @ rot.T if rot is not None else o.float())
        return out.to(dtype)

    # ---------------------------------------------------------------------------------------- compression API
    def get_block(self, layer: int, seg: int) -> Block:
        """A segment's entries in a layer, fp32, keys un-rotated (dequantized if compressed)."""
        lay, s = self.layers[layer], self.segments[seg]
        if seg in lay.dense_runs:
            o, m = lay.dense_runs[seg]
            k, v = lay.dense_k[:, o:o + m].float(), lay.dense_v[:, o:o + m].float()
            return Block(k, v, torch.zeros(self.n_kv, m, device=k.device), torch.arange(s.start, s.end))
        st = lay.store_of(seg)
        if st is None:  # removed (an evicted image)
            z = torch.zeros(self.n_kv, 0, self.head_dim, device=self.device)
            return Block(z, z.clone(), torch.zeros(self.n_kv, 0, device=self.device), torch.zeros(0, dtype=torch.long))
        run = st.runs[seg]
        sl = slice(run.offset, run.offset + run.m)
        if self.packed:
            kc = unpack(st.qk[:, sl], run.spec.key_bits, self.head_dim)
            vc = unpack(st.qv[:, sl], run.spec.value_bits, self.head_dim)
            kr = dequant_keys(kc, run.k_lo.float(), run.k_scale.float())
            vr = dequant_values(vc, st.vlo[:, sl].float(), st.vscale[:, sl].float())
        else:
            kr, vr = st.qk[:, sl].float(), st.qv[:, sl].float()
        rot = hadamard(self.head_dim, kr.device) if run.spec.rotate else None
        k = kr @ rot.T if rot is not None else kr
        v = vr @ rot.T if rot is not None else vr
        return Block(k, v, st.bias[:, sl].float(), st.slots[sl].long().cpu(),
                     (run.k_lo.float(), run.k_scale.float()), run.spec)

    def set_quantized(self, layer: int, seg: int, q: QuantEntries) -> None:
        """Replace a segment's entries in a layer by compressed entries (removing its previous storage), in the store
        of the entries' format."""
        lay = self.layers[layer].copy()
        self._remove(lay, seg)
        spec = q.spec
        st = lay.stores.get(spec.name)
        if st is not None and st.spec != spec:
            raise ValueError(f"two storage formats named {spec.name!r}")
        st = _QStore(spec) if st is None else st.copy()
        meta = spec.meta_dtype
        if self.packed:
            kc, vc = pack(q.k_codes, spec.key_bits), pack(q.v_codes, spec.value_bits)
        else:  # dequantized, storage basis (what attention would unpack: keys fp32, values model dtype)
            kc = dequant_keys(q.k_codes, q.k_lo.to(meta).float(), q.k_scale.to(meta).float())
            vc = dequant_values(q.v_codes, q.v_lo.to(meta).float(), q.v_scale.to(meta).float()).to(self.dtype)
        offset = st.size
        if q.slots.numel() and int(q.slots.max()) >= 2**15:
            raise ValueError("slot ids are stored in 16 bits")
        st.qk, st.qv = _cat(st.qk, kc, 1), _cat(st.qv, vc, 1)
        st.vlo, st.vscale = _cat(st.vlo, q.v_lo.to(meta), 1), _cat(st.vscale, q.v_scale.to(meta), 1)
        st.bias = _cat(st.bias, q.bias.to(device=kc.device, dtype=meta), 1)
        st.slots = _cat(st.slots, q.slots.to(device=kc.device, dtype=torch.int16), 0)
        st.runs[seg] = _QRun(seg, offset, q.k_codes.shape[1], spec, q.k_lo.to(meta), q.k_scale.to(meta))
        lay.stores[spec.name] = st
        self.layers[layer] = lay

    def drop(self, seg: int, layers=None) -> None:
        """Remove a segment's entries (e.g. every image, for the no-image control)."""
        for layer in range(self.num_layers) if layers is None else layers:
            lay = self.layers[layer].copy()
            self._remove(lay, seg)
            self.layers[layer] = lay

    def _remove(self, lay: _Layer, seg: int) -> None:
        """Remove ``seg`` from ``lay`` (a fresh copy: its stores are replaced, not edited)."""
        if seg in lay.dense_runs:
            o, m = lay.dense_runs.pop(seg)
            lay.dense_k = torch.cat([lay.dense_k[:, :o], lay.dense_k[:, o + m:]], 1)
            lay.dense_v = torch.cat([lay.dense_v[:, :o], lay.dense_v[:, o + m:]], 1)
            lay.dense_runs = {s: (oo - m if oo > o else oo, mm) for s, (oo, mm) in lay.dense_runs.items()}
        st = lay.store_of(seg)
        if st is not None:
            st = st.copy()
            run = st.runs.pop(seg)
            o, m = run.offset, run.m

            def cut(t, dim):
                return torch.cat([t.narrow(dim, 0, o), t.narrow(dim, o + m, t.shape[dim] - o - m)], dim)

            st.qk, st.qv = cut(st.qk, 1), cut(st.qv, 1)
            st.vlo, st.vscale, st.bias = cut(st.vlo, 1), cut(st.vscale, 1), cut(st.bias, 1)
            st.slots = cut(st.slots, 0)
            st.runs = {s: replace(r, offset=r.offset - m) if r.offset > o else r for s, r in st.runs.items()}
            if st.runs:
                lay.stores[st.spec.name] = st
            else:
                del lay.stores[st.spec.name]

    def view(self, layer: int):
        """Every entry of a layer for scoring: (keys fp32 un-rotated [H, T, d], bias [H, T], slots [T] long,
        {segment: (offset, m)}). Dense entries first, then compressed ones (not logical order)."""
        lay = self.layers[layer]
        ks, bs, slots, runs, offset = [], [], [], {}, 0
        for seg in sorted(set(lay.dense_runs) | set(lay.q_runs)):
            b = self.get_block(layer, seg)
            ks.append(torch.stack([b.k, b.v]))
            bs.append(b.bias)
            slots.append(b.slots)
            runs[seg] = (offset, b.m)
            offset += b.m
        kv = torch.cat(ks, 2)
        return kv[0], kv[1], torch.cat(bs, 1), torch.cat(slots), runs

    # --------------------------------------------------------------------------------------------- bookkeeping
    def checkpoint(self):
        return ([lay.copy() for lay in self.layers], [copy.copy(s) for s in self.segments], self.n_logical)

    def restore(self, ckpt) -> None:
        layers, segments, n = ckpt
        self.layers = [lay.copy() for lay in layers]
        self.segments = [copy.copy(s) for s in segments]
        self.n_logical = n

    def fork(self) -> KVCache:
        new = copy.copy(self)
        new.layers = [lay.copy() for lay in self.layers]
        new.segments = [copy.copy(s) for s in self.segments]
        new.query_log = None
        return new

    def segment_bytes(self, layer: int, seg: int) -> float:
        """Bytes a segment holds in a layer (packed sizes; for ``packed=False`` the bytes it would hold)."""
        lay = self.layers[layer]
        if seg in lay.dense_runs:
            # nominal 16 bits (the model's dtype in real runs; fp32 test models are still charged 16)
            return lay.dense_runs[seg][1] * accounting.dense_entry_bits(self.n_kv, self.head_dim) / 8
        st = lay.store_of(seg)
        if st is not None:
            run = st.runs[seg]
            return (run.m * accounting.entry_bits(run.spec, self.n_kv, self.head_dim)
                    + accounting.image_bits(run.spec, self.n_kv, self.head_dim)) / 8
        return 0.0

    def image_bytes(self, images=None) -> float:
        """Bytes of image entries (``images``: those images only; default: every image)."""
        segs = self.image_segments() if images is None else [self.segment_of_image(i) for i in images]
        return sum(self.segment_bytes(layer, s) for layer in range(self.num_layers) for s in segs)

    def total_bytes(self) -> float:
        return sum(self.segment_bytes(layer, s) for layer in range(self.num_layers) for s in range(len(self.segments)))

    def full_bytes(self, images_only: bool = False) -> float:
        """Bytes of the same tokens at 16 bits with nothing removed."""
        n = sum(s.n for s in self.segments if s.kind == "image" or not images_only)
        return n * self.num_layers * accounting.dense_entry_bits(self.n_kv, self.head_dim) / 8

    def full_bytes_of(self, seg: int) -> float:
        """Bytes of one segment's tokens at 16 bits with nothing removed."""
        return self.segments[seg].n * self.num_layers * accounting.dense_entry_bits(self.n_kv, self.head_dim) / 8

    def tensor_bytes(self) -> int:
        """Bytes of every stored tensor (the measured footprint; equals ``total_bytes`` when packed)."""
        total = 0
        for lay in self.layers:
            tensors = [lay.dense_k, lay.dense_v]
            for st in lay.stores.values():
                tensors += [st.qk, st.qv, st.vlo, st.vscale, st.bias, st.slots]
                tensors += [t for r in st.runs.values() for t in (r.k_lo, r.k_scale)]
            total += sum(t.numel() * t.element_size() for t in tensors if t is not None)
        return total
