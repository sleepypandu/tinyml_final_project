"""Low-bit KV storage formats.

A ``QuantSpec`` names a format: key and value bits, the value group size, whether keys and values are rotated by an
orthonormal Hadamard matrix first (QuaRot: spreads outlier channels; attention is unchanged if the queries get the
same rotation and the output the inverse one), and the dtype of the stored metadata.

* Keys: one fixed min-max grid per channel of an image (per layer and KV head; KIVI's per-channel keys). The grid is
  set when the image is first quantized and reused afterwards, so a RAM-only re-merge never re-rounds keys that did
  not change. Metadata: lo and scale per channel per image.
* Values: per-token groups of ``group`` channels, min-max. Metadata: lo and scale per group.

``k3v2i`` (the method's storage) = 3-bit keys, 2-bit values, groups of 32, Hadamard-rotated. ``kivi2`` = KIVI-style
2-bit keys and values without rotation. ``k4v4i`` = 4-bit keys and values, rotated (old text turns in ``ktv_tv_q4``).

Quantization here returns integer codes plus metadata; ``ktv.cache.kvcache`` packs the codes into bytes.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch


@dataclass(frozen=True)
class QuantSpec:
    name: str
    key_bits: int
    value_bits: int
    group: int = 32
    rotate: bool = True
    meta_dtype: torch.dtype = torch.float16  # stored lo/scale (keys and values) and per-head biases


K3V2I = QuantSpec("k3v2i", key_bits=3, value_bits=2, group=32, rotate=True)
KIVI2 = QuantSpec("kivi2", key_bits=2, value_bits=2, group=32, rotate=False)


_HADAMARD: dict = {}


def hadamard(d: int, device) -> torch.Tensor:
    """Orthonormal Sylvester-Hadamard matrix of size d (a power of two), cached per device."""
    key = (d, str(device))
    if key not in _HADAMARD:
        h = torch.ones(1, 1)
        while h.shape[0] < d:
            h = torch.cat([torch.cat([h, h], 1), torch.cat([h, -h], 1)], 0)
        if h.shape[0] != d:
            raise ValueError(f"head_dim {d} is not a power of two")
        _HADAMARD[key] = (h / math.sqrt(d)).to(device)
    return _HADAMARD[key]


def rotate(x: torch.Tensor, spec: QuantSpec) -> torch.Tensor:
    return x @ hadamard(x.shape[-1], x.device) if spec.rotate else x


def unrotate(x: torch.Tensor, spec: QuantSpec) -> torch.Tensor:
    return x @ hadamard(x.shape[-1], x.device).T if spec.rotate else x


def _affine(lo: torch.Tensor, hi: torch.Tensor, bits: int, meta_dtype) -> tuple[torch.Tensor, torch.Tensor]:
    """(lo, scale) of a min-max grid, rounded to the stored metadata dtype (so codes are computed against exactly
    the numbers that will be stored)."""
    scale = (hi - lo).clamp(min=1e-8) / (2**bits - 1)
    return lo.to(meta_dtype).float(), scale.to(meta_dtype).float()


def _codes(x: torch.Tensor, lo: torch.Tensor, scale: torch.Tensor, bits: int) -> torch.Tensor:
    return ((x - lo) / scale).round().clamp(0, 2**bits - 1).to(torch.uint8)


def fake_quant(x: torch.Tensor, bits: int, group_size: int = 32) -> torch.Tensor:
    """Asymmetric min-max quantize-dequantize in groups of ``group_size`` along the last dim (fp32 metadata)."""
    dtype = x.dtype
    x = x.float()
    n = x.shape[-1]
    if n % group_size:
        raise ValueError(f"last dim {n} is not a multiple of the group size {group_size}")
    groups = x.reshape(*x.shape[:-1], -1, group_size)
    lo, hi = groups.amin(-1, keepdim=True), groups.amax(-1, keepdim=True)
    levels = 2**bits - 1
    scale = (hi - lo).clamp(min=1e-8) / levels
    q = ((groups - lo) / scale).round().clamp(0, levels)
    return (q * scale + lo).reshape(x.shape).to(dtype)


def key_grid(k: torch.Tensor, spec: QuantSpec) -> tuple[torch.Tensor, torch.Tensor]:
    """Per-channel grid (lo, scale) [H, 1, d] (fp32 values of the stored metadata) of keys [H, m, d] (un-rotated,
    post-RoPE, fp32), over all m entries."""
    kr = rotate(k, spec)
    return _affine(kr.amin(dim=-2, keepdim=True), kr.amax(dim=-2, keepdim=True), spec.key_bits, spec.meta_dtype)


def quantize_keys(k: torch.Tensor, grid, spec: QuantSpec) -> tuple[torch.Tensor, torch.Tensor]:
    """Keys [H, m, d] (fp32, un-rotated) on a fixed grid -> (codes uint8 [H, m, d], dequantized keys fp32,
    un-rotated)."""
    lo, scale = grid
    codes = _codes(rotate(k, spec), lo, scale, spec.key_bits)
    return codes, unrotate(dequant_keys(codes, lo, scale), spec)


def dequant_keys(codes: torch.Tensor, lo: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    """Codes -> keys in the storage (rotated) basis, fp32."""
    return codes.float() * scale + lo


def quantize_values(v: torch.Tensor, spec: QuantSpec):
    """Values [H, m, d] (fp32, un-rotated) -> (codes uint8 [H, m, d], lo [H, m, G], scale [H, m, G], dequantized
    values fp32 un-rotated), per-token groups of ``spec.group`` channels."""
    vr = rotate(v, spec)
    g = min(spec.group, v.shape[-1])
    groups = vr.reshape(*vr.shape[:-1], -1, g)
    lo, scale = _affine(groups.amin(-1, keepdim=True), groups.amax(-1, keepdim=True), spec.value_bits,
                        spec.meta_dtype)
    codes = _codes(groups, lo, scale, spec.value_bits).reshape(vr.shape)
    lo, scale = lo[..., 0], scale[..., 0]
    return codes, lo, scale, unrotate(dequant_values(codes, lo, scale), spec)


def quantize_values_gptq(v: torch.Tensor, hess: torch.Tensor, spec: QuantSpec, act_order: bool = True,
                         damp: float = 1e-2):
    """``quantize_values`` with GPTQ-style error compensation across **entries**: the values ``v`` [B, m, d] (fp32,
    un-rotated) were fit by least squares with Hessian ``hess`` [B, m, m] (one per head, shared by every channel), so
    rounding entry j's value vector moves the fit's loss by e_j^T H e_j-style terms that the entries not yet rounded
    can absorb. Entries are visited one at a time (in descending ``diag(hess)`` with ``act_order``); each is quantized
    with its own per-token groups (computed from its current, compensated values, in the rotated basis, exactly as
    ``quantize_values`` would) and its rounding error is pushed onto the remaining entries by the usual inverse-Hessian
    Cholesky row update. The rotation is linear, so the compensation runs in the rotated basis. Same storage format
    and bytes as ``quantize_values``. Returns (codes, lo, scale, dequantized values fp32 un-rotated)."""
    b, m, d = v.shape
    g = min(spec.group, d)
    vr = rotate(v.float(), spec).clone()
    h = hess.double()
    h = h + damp * h.diagonal(dim1=-2, dim2=-1).mean(-1)[:, None, None] * torch.eye(m, device=h.device,
                                                                                    dtype=h.dtype)
    if act_order:
        perm = torch.argsort(h.diagonal(dim1=-2, dim2=-1), dim=-1, descending=True)  # [B, m]
    else:
        perm = torch.arange(m, device=v.device)[None].expand(b, -1)
    inv = torch.argsort(perm, dim=-1)
    h = torch.gather(torch.gather(h, 1, perm[..., None].expand(-1, -1, m)), 2, perm[:, None, :].expand(-1, m, -1))
    vr = torch.gather(vr, 1, perm[..., None].expand(-1, -1, d))
    # The inverse Hessian's upper Cholesky factor (symmetrized). A head whose system does not factor numerically
    # falls back to plain rounding (identity factor: no error is spread). Adapted from Michael's
    # ``quantize_values_feedback`` on the latency-goal branch.
    l, info = torch.linalg.cholesky_ex(h)
    bad = info > 0
    l[bad] = torch.eye(m, dtype=l.dtype, device=l.device)
    hinv = torch.cholesky_inverse(l)
    u, info2 = torch.linalg.cholesky_ex((hinv + hinv.transpose(-1, -2)) / 2, upper=True)
    bad = bad | (info2 > 0)
    u[bad] = torch.eye(m, dtype=u.dtype, device=u.device)
    u = u.float()  # [B, m, m]
    codes = torch.empty(b, m, d, dtype=torch.uint8, device=v.device)
    los = torch.empty(b, m, d // g, device=v.device)
    scales = torch.empty_like(los)
    for j in range(m):
        row = vr[:, j].reshape(b, -1, g)  # [B, G, g]
        lo, scale = _affine(row.amin(-1, keepdim=True), row.amax(-1, keepdim=True), spec.value_bits,
                            spec.meta_dtype)
        c = _codes(row, lo, scale, spec.value_bits)
        q = (c.float() * scale + lo).reshape(b, d)
        codes[:, j], los[:, j], scales[:, j] = c.reshape(b, d), lo[..., 0], scale[..., 0]
        if j + 1 < m:
            err = (vr[:, j] - q) / u[:, j, j, None]  # [B, d]
            vr[:, j + 1:] -= u[:, j, j + 1:, None] * err[:, None, :]
    codes = torch.gather(codes, 1, inv[..., None].expand(-1, -1, d))
    los = torch.gather(los, 1, inv[..., None].expand(-1, -1, los.shape[-1]))
    scales = torch.gather(scales, 1, inv[..., None].expand(-1, -1, scales.shape[-1]))
    return codes, los, scales, unrotate(dequant_values(codes, los, scales), spec)


def dequant_values(codes: torch.Tensor, lo: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    """Codes [..., d] with per-group lo/scale [..., G] -> values in the storage basis, fp32."""
    g = codes.shape[-1] // lo.shape[-1]
    groups = codes.float().reshape(*codes.shape[:-1], -1, g)
    return (groups * scale[..., None] + lo[..., None]).reshape(codes.shape)
