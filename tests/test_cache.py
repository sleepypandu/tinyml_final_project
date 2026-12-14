"""The compressed storage: bit packing, the k3v2i / kivi2 formats, packed == unpacked attention, and exact bytes."""

import pytest
import torch
from helpers import two_image_runner

from ktv.cache import accounting
from ktv.cache.kvcache import Block, KVCache
from ktv.cache.packing import pack, unpack
from ktv.compression.quant import K3V2I, KIVI2, fake_quant, key_grid, quantize_keys, quantize_values
from ktv.compression.refit import quantize_block


@pytest.mark.parametrize("bits", [2, 3, 4, 8])
def test_pack_round_trip(bits):
    g = torch.Generator().manual_seed(bits)
    codes = torch.randint(0, 2**bits, (2, 7, 128), generator=g).to(torch.uint8)
    packed = pack(codes, bits)
    assert packed.shape == (2, 7, 128 * bits // 8) and packed.dtype == torch.uint8
    assert torch.equal(unpack(packed, bits, 128), codes)


def test_fake_quant_error_shrinks_with_bits():
    torch.manual_seed(0)
    x = torch.randn(1, 2, 50, 128)
    errors = [(fake_quant(x, bits) - x).abs().mean().item() for bits in (2, 4, 8)]
    assert errors[0] > errors[1] > errors[2] > 0


def _outlier_keys(n=96, heads=2, d=128, seed=0):
    g = torch.Generator().manual_seed(seed)
    k = torch.randn(heads, n, d, generator=g)
    k[..., :4] += 20  # outlier channels shared by all tokens (the structure of real keys)
    return k, torch.randn(heads, n, d, generator=g)


def test_rotated_per_channel_keys_handle_outlier_channels():
    k, _ = _outlier_keys()
    _, deq = quantize_keys(k, key_grid(k, K3V2I), K3V2I)
    err = ((deq - k).norm() / k.norm()).item()
    plain = ((fake_quant(k, 3, 32) - k).norm() / k.norm()).item()
    assert err < 0.5 * plain


def test_key_grid_makes_requantization_idempotent():
    k, _ = _outlier_keys()
    grid = key_grid(k, K3V2I)
    codes, deq = quantize_keys(k, grid, K3V2I)
    codes2, deq2 = quantize_keys(deq, grid, K3V2I)
    assert torch.equal(codes, codes2) and torch.allclose(deq, deq2, atol=1e-5)


def test_value_quantization_roundtrip_shapes():
    _, v = _outlier_keys()
    codes, lo, scale, deq = quantize_values(v, K3V2I)
    assert codes.shape == v.shape and lo.shape == (2, 96, 4) and codes.max() <= 3
    assert ((deq - v).norm() / v.norm()) < 0.5


def _compress_first_image(runner, spec, keep):
    cache = runner.cache
    seg = cache.segment_of_image(0)
    for layer in range(cache.num_layers):
        b = cache.get_block(layer, seg)
        idx = torch.arange(0, b.m, 2)[:keep]
        sub = Block(b.k[:, idx], b.v[:, idx], b.bias[:, idx], b.slots[idx])
        quantize_block(cache, layer, seg, sub, spec)
    return seg


@pytest.mark.parametrize("spec", [K3V2I, KIVI2], ids=lambda s: s.name)
def test_packed_and_unpacked_caches_attend_identically(adapter, images, spec):
    from test_runtime import second_turn

    outs = []
    for packed in (True, False):
        runner, conv = two_image_runner(adapter, images, packed=packed)
        _compress_first_image(runner, spec, 20)
        outs.append(second_turn(runner, conv, images, with_image=False)[0].float())
    assert torch.allclose(outs[0], outs[1], atol=1e-5, rtol=1e-5)


def test_compressed_bytes_are_exact(adapter, images):
    """The bytes the cache reports for a compressed image are the bytes of the tensors it holds for it (packed
    codes, metadata, biases, slots, key grid), and the accounting formula gives the same number."""
    runner, _ = two_image_runner(adapter, images)
    cache = runner.cache
    dense_before = cache.tensor_bytes()
    img_dense = cache.image_bytes([0]) * torch.finfo(cache.dtype).bits / 16  # dense tensors are in the model dtype
    keep = 20
    seg = _compress_first_image(runner, K3V2I, keep)
    measured = cache.tensor_bytes() - (dense_before - img_dense)
    assert measured == cache.image_bytes([0])
    per_layer = keep * accounting.storage_cost(keep, K3V2I, cache.n_kv, cache.head_dim) * \
        accounting.dense_entry_bits(cache.n_kv, cache.head_dim) / 8
    assert abs(cache.image_bytes([0]) - cache.num_layers * per_layer) < 1e-6
    assert all(cache.entries(layer, seg) == keep for layer in range(cache.num_layers))


def test_get_block_returns_what_was_stored(adapter, images):
    runner, _ = two_image_runner(adapter, images)
    cache = runner.cache
    seg = cache.segment_of_image(0)
    b = cache.get_block(1, seg)
    _compress_first_image(runner, K3V2I, b.m)  # keeps entries 0, 2, 4, ...
    got = cache.get_block(1, seg)
    idx = torch.arange(0, b.m, 2)
    assert torch.equal(got.slots, b.slots[idx]) and got.grid is not None and got.spec == K3V2I
    _, k_deq = quantize_keys(b.k[:, idx], key_grid(b.k[:, idx], K3V2I), K3V2I)
    assert torch.allclose(got.k, k_deq, atol=1e-4)  # the dequantized keys, un-rotated


def test_fit_entries_is_exact():
    cost = lambda m: accounting.storage_cost(m, K3V2I, 2, 128)  # noqa: E731
    for n, budget in ((490, 15.3), (64, 2.0), (40, 400.0)):
        k = accounting.fit_entries(n, budget, cost)
        assert k <= n and k * cost(k) <= budget + 1e-6
        assert k == n or (k + 1) * cost(k + 1) > budget + 1e-6


def test_cache_rejects_uncovered_commit():
    cache = KVCache(1, 2, 128, torch.float32, "cpu")
    cache.append(0, torch.zeros(1, 2, 3, 128), torch.zeros(1, 2, 3, 128))
    with pytest.raises(ValueError):
        cache.commit([("text", 0, 2, None)])


def test_backward_through_a_rotated_store(adapter, images):
    """LoRA-style training reads a compressed cache with autograd on: attention over a Hadamard-rotated store must
    not save inference-mode tensors (the cached rotation) for backward."""
    runner, conv = two_image_runner(adapter, images)
    _compress_first_image(runner, K3V2I, 20)
    params = list(adapter.model.parameters())
    flags = [p.requires_grad for p in params]
    for p in params:
        p.requires_grad_(False)
    w = adapter.layers[0].input_layernorm.weight  # every later query depends on it
    w.requires_grad_(True)
    try:
        with torch.enable_grad():
            logits, _ = runner.forward_suffix(conv.copy().user("How many bars does it have?"), True)
            logits.float().sum().backward()
        assert w.grad is not None and bool(torch.isfinite(w.grad).all())
    finally:
        w.grad = None
        for p, f in zip(params, flags):
            p.requires_grad_(f)
