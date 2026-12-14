"""Value quantization: GPTQ-style rounding against the value fit's Hessian (``quant.quantize_values_gptq``)."""

import torch

from ktv.compression.quant import K3V2I, quantize_values, quantize_values_gptq


def test_gptq_values_lower_the_weighted_output_error_and_keep_the_format():
    g = torch.Generator().manual_seed(0)
    b, m, d, r = 2, 40, 128, 400
    p = torch.rand(b, r, m, generator=g) ** 4
    p = p / p.sum(-1, keepdim=True)
    v = torch.randn(b, m, d, generator=g)
    hess = p.transpose(1, 2) @ p + 1e-3 * torch.eye(m)
    c0, lo0, s0, plain = quantize_values(v, K3V2I)
    c1, lo1, s1, gq = quantize_values_gptq(v, hess, K3V2I)
    assert c1.shape == c0.shape and c1.dtype == c0.dtype and lo1.shape == lo0.shape and s1.shape == s0.shape
    assert int(c1.max()) <= 3
    err = lambda vq: float(((p @ (vq - v)) ** 2).sum())  # noqa: E731
    assert err(gq) < 0.85 * err(plain)


def test_gptq_values_are_plain_rounding_for_a_diagonal_hessian():
    """Entries that do not interact get exactly the plain codes, in either visit order."""
    g = torch.Generator().manual_seed(0)
    v = torch.randn(3, 24, 128, generator=g)
    diag = torch.diag_embed(torch.rand(3, 24, generator=g) + 0.5)
    c0, lo0, s0, _ = quantize_values(v, K3V2I)
    for order in (True, False):
        c1, lo1, s1, _ = quantize_values_gptq(v, diag, K3V2I, act_order=order)
        assert torch.equal(c0, c1) and torch.equal(lo0, lo1) and torch.equal(s0, s1)
