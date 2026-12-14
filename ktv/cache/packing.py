"""Bit packing of low-bit integer codes into uint8 storage (the real bytes the compressed cache holds).

Codes [..., n] with values in [0, 2**bits) are packed along the last dim, little-endian within each byte: n * bits
must be a multiple of 8 (head_dim 128 at 2, 3 or 4 bits is). Pure tensor ops, so it runs on CPU, MPS and CUDA.
"""

from __future__ import annotations

import torch


def packed_size(n: int, bits: int) -> int:
    if (n * bits) % 8:
        raise ValueError(f"{n} codes of {bits} bits do not fill whole bytes")
    return n * bits // 8


def pack(codes: torch.Tensor, bits: int) -> torch.Tensor:
    """uint8 codes [..., n] -> packed uint8 [..., n * bits / 8]."""
    if bits == 8:
        return codes.to(torch.uint8).contiguous()
    n = codes.shape[-1]
    nbytes = packed_size(n, bits)
    shifts = torch.arange(bits, device=codes.device, dtype=torch.uint8)
    bitplanes = (codes.to(torch.uint8)[..., None] >> shifts) & 1  # [..., n, bits]
    bitplanes = bitplanes.reshape(*codes.shape[:-1], nbytes, 8)
    weights = (torch.ones(8, dtype=torch.uint8, device=codes.device) << torch.arange(8, device=codes.device,
                                                                                    dtype=torch.uint8))
    return (bitplanes * weights).sum(-1, dtype=torch.int32).to(torch.uint8).contiguous()


def unpack(packed: torch.Tensor, bits: int, n: int) -> torch.Tensor:
    """Inverse of ``pack``: packed uint8 [..., n * bits / 8] -> uint8 codes [..., n]."""
    if bits == 8:
        return packed
    shifts = torch.arange(8, device=packed.device, dtype=torch.uint8)
    bitplanes = ((packed[..., None] >> shifts) & 1).reshape(*packed.shape[:-1], n, bits)
    weights = (torch.ones(bits, dtype=torch.uint8, device=packed.device) << torch.arange(bits, device=packed.device,
                                                                                         dtype=torch.uint8))
    return (bitplanes * weights).sum(-1, dtype=torch.int32).to(torch.uint8)
