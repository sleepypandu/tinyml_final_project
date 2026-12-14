"""Attention-matching refit: the closed-form fit, one image's compression end to end, reference-query weights,
and per-layer entry counts."""

import torch
from helpers import ingest, reference

from ktv.cache import accounting
from ktv.compression import merge
from ktv.compression.quant import K3V2I
from ktv.compression.refit import (
    BankMass,
    RefQueries,
    block_share,
    fit_block,
    group_heads,
    quantize_block,
    store_compressed,
)


def block_error(k0, v0, b0, c, beta, v, q, w):
    scale = k0.shape[-1] ** -0.5
    lf = (q @ k0.transpose(-1, -2)) * scale + b0[:, None, :]
    lc = (q @ c.transpose(-1, -2)) * scale + beta[:, None, :]
    y, yc = lf.softmax(-1) @ v0, lc.softmax(-1) @ v
    rel = ((yc - y) ** 2).sum(-1) / (y ** 2).sum(-1).clamp(min=1e-12)
    dm = (lc.logsumexp(-1) - lf.logsumexp(-1)).abs()
    ws = w / w.sum().clamp(min=1e-12)
    return float((rel * ws).sum()), float((dm * ws).sum())


def _clustered(n_clusters=6, per=8, d=128, heads=2, seed=0):
    g = torch.Generator().manual_seed(seed)
    centers = torch.randn(heads, n_clusters, d, generator=g) * 0.6
    keys = centers.repeat_interleave(per, 1) + 0.25 * torch.randn(heads, n_clusters * per, d, generator=g)
    return keys, torch.randn(heads, n_clusters * per, d, generator=g), g


def test_fit_block_is_exact_on_an_uncompressed_block():
    k0, v0, g = _clustered()
    b0 = torch.zeros(k0.shape[:2])
    q = torch.randn(2, 64, 128, generator=g)
    beta, v = fit_block(k0, v0, b0, k0, b0, v0, q, torch.ones(2, 64))
    assert torch.allclose(beta, b0, atol=1e-3) and torch.allclose(v, v0, atol=1e-3)


def test_fit_block_repairs_a_merged_block():
    per = 8
    k0, v0, g = _clustered(per=per)
    b0 = torch.zeros(k0.shape[:2])
    c, vm = k0.unflatten(1, (-1, per)).mean(2), v0.unflatten(1, (-1, per)).mean(2)
    beta0 = torch.full(c.shape[:2], float(torch.log(torch.tensor(float(per)))))
    q, w = torch.randn(2, 256, 128, generator=g) * 1.5, torch.ones(2, 256)
    rel0, dm0 = block_error(k0, v0, b0, c, beta0, vm, q, w)
    beta, v = fit_block(k0, v0, b0, c, beta0, vm, q, w)
    rel1, dm1 = block_error(k0, v0, b0, c, beta, v, q, w)
    assert rel1 < rel0 and dm1 < 0.5 * dm0


def _tol(runner):
    """fp32 on CPU agrees to rounding; MPS fp32 matmuls reduce in shape-dependent order (~1e-4 relative)."""
    return dict(atol=1e-6, rtol=1e-5) if runner.device.type == "cpu" else dict(atol=1e-5, rtol=1e-3)


def _blocks(runner, seg):
    return {layer: runner.cache.get_block(layer, seg) for layer in range(runner.cache.num_layers)}


def compress_refit(runner, seg, counts, generator, ref, spec, refit=True):
    """Merge an image to ``counts`` entries per layer (k-means at its first compression, mass-aware re-merge after),
    then quantize, refit (if ``refit``) and store it."""
    cache = runner.cache
    before = _blocks(runner, seg)
    want = dict(enumerate(counts))
    first = all(b.m == cache.segments[seg].n and b.grid is None for b in before.values())
    fn = merge.merge_originals if first else merge.remerge
    blocks = fn(runner.adapter, runner.positions, before, want, generator, cache.dtype)
    weights = {layer: ref.weights(cache, layer) for layer in before} if refit else None
    store_compressed(runner, seg, before, blocks, weights, ref, spec, generator, refit=refit)


def test_compress_refit_end_to_end(adapter):
    """The refit image keeps the merge's counts, stores k3v2i, and is closer to the originals on its reference
    queries than the same merge without the refit."""
    runner, _, own = ingest(adapter)
    cache = runner.cache
    seg = cache.segment_of_image(0)
    n = cache.segments[seg].n
    assert own[0][0].shape[1] == n  # one query per image token
    k = max(2, n // 4)
    plain, fitted = runner.fork(), runner.fork()
    originals = _blocks(fitted, seg)
    ref = reference(fitted, 0, own=own[0])
    weights = {layer: ref.weights(fitted.cache, layer) for layer in originals}
    compress_refit(fitted, seg, [k] * cache.num_layers, torch.Generator().manual_seed(0), ref, K3V2I)
    compress_refit(plain, seg, [k] * cache.num_layers, torch.Generator().manual_seed(0), None, K3V2I, refit=False)
    for layer, b0 in originals.items():
        f, p = fitted.cache.get_block(layer, seg), plain.cache.get_block(layer, seg)
        assert f.m == p.m == k and torch.equal(f.slots, p.slots) and fitted.cache.is_quantized(layer, seg)
        q = ref.queries(layer, b0.k.device)
        ef = block_error(b0.k, b0.v, b0.bias, f.k, f.bias, f.v, q, weights[layer])
        ep = block_error(b0.k, b0.v, b0.bias, p.k, p.bias, p.v, q, weights[layer])
        assert ef[0] < ep[0] and ef[1] < ep[1]
    cost = accounting.storage_cost(k, K3V2I, cache.n_kv, cache.head_dim)
    assert abs(fitted.cache.image_bytes([0]) - cache.num_layers * k * cost * 2 * cache.n_kv * cache.head_dim * 2) < 1e-6


def test_compress_refit_is_deterministic_and_keeps_per_layer_counts(adapter):
    runner, _, own = ingest(adapter)
    seg = runner.cache.segment_of_image(0)
    n, L = runner.cache.segments[seg].n, runner.cache.num_layers
    counts = [max(2, n // 9)] + [max(4, n // 3)] * (L - 1)
    a, b = runner.fork(), runner.fork()
    for r in (a, b):
        compress_refit(r, seg, counts, torch.Generator().manual_seed(0), reference(r, 0, own=own[0]), K3V2I)
    for layer in range(L):
        assert a.cache.entries(layer, seg) == counts[layer]
        assert torch.equal(a.cache.get_block(layer, seg).k, b.cache.get_block(layer, seg).k)
    smaller = [counts[0]] + [max(2, n // 6)] * (L - 1)  # RAM only: layer 0 is already there
    before0 = a.cache.get_block(0, seg)
    compress_refit(a, seg, smaller, torch.Generator().manual_seed(1), reference(a, 0), K3V2I)
    assert [a.cache.entries(layer, seg) for layer in range(L)] == smaller
    assert torch.equal(a.cache.get_block(0, seg).slots, before0.slots)


def test_block_share_matches_a_dense_computation(adapter):
    runner, _, own = ingest(adapter)
    cache = runner.cache
    seg0 = cache.segment_of_image(0)
    n = cache.segments[seg0].n
    compress_refit(runner, seg0, [max(2, n // 3)] * cache.num_layers, torch.Generator().manual_seed(0),
                   reference(runner, 0, own=own[0]), K3V2I)
    s2, e2 = runner.image_spans[1]
    for layer in range(cache.num_layers):
        q = group_heads(own[1][layer].to(runner.device).float(), cache.n_kv)  # image 2's queries read image 1
        causal = (torch.arange(s2, e2) + 1).repeat(q.shape[1] // (e2 - s2))
        k, _, bias, slots, runs = cache.view(layer)
        lg = (q @ k.transpose(-1, -2)) * k.shape[-1] ** -0.5 + bias[:, None, :]
        lg = lg.masked_fill(~(slots[None, :] < causal[:, None]).to(lg.device)[None], float("-inf"))
        o, m = runs[seg0]
        dense = (lg[:, :, o:o + m].logsumexp(-1) - lg.logsumexp(-1)).exp().nan_to_num(0.0)
        assert torch.allclose(block_share(cache, layer, q, seg0, causal), dense, **_tol(runner))


def test_bank_mass_matches_block_share_through_a_step(adapter, chunk=None):
    runner, _, _ = ingest(adapter, n_images=3)
    cache = runner.cache
    from ktv.compression.bank import QueryBank

    bank_q = QueryBank.synthetic(adapter, size=12).rotated_after(adapter, runner.text_position(), runner.device)
    mass = BankMass(cache, bank_q, cache.n_kv)
    gen = torch.Generator().manual_seed(1)
    for k in range(3):
        seg = cache.segment_of_image(k)
        n = cache.segments[seg].n
        ref = RefQueries(cache.n_kv, seg, runner.image_spans[k], bank_q, mass, k)
        compress_refit(runner, seg, [max(2, n // (k + 2))] * cache.num_layers, gen, ref, K3V2I)
        mass.update(cache, k)
        for layer in range(cache.num_layers):
            q = group_heads(bank_q[layer].float(), cache.n_kv)
            everything = torch.full((q.shape[1],), cache.n_logical)
            for j in range(3):
                expect = block_share(cache, layer, q, cache.segment_of_image(j), everything)
                assert torch.allclose(mass.share(layer, j), expect, **_tol(runner))


def test_bank_mass_in_chunks(adapter, monkeypatch):
    monkeypatch.setattr(BankMass, "CHUNK", 5)
    test_bank_mass_matches_block_share_through_a_step(adapter)


def test_fit_layer_entries():
    n, L = 490, 36
    cost = lambda m: accounting.storage_cost(m, K3V2I, 2, 128)  # noqa: E731
    budget = L * 0.03125 * n

    def total(ms):
        return sum(m * cost(m) for m in ms)

    uniform = accounting.fit_entries(n, budget / L, cost)
    assert accounting.fit_layer_entries(n, budget, [1.0] * L, cost) == [uniform] * L
    weights = [1 / 3 if layer < 10 else 1.0 for layer in range(L)]
    ms = accounting.fit_layer_entries(n, budget, weights, cost)
    assert total(ms) <= budget + 1e-6 < total([m + 1 for m in ms])
    assert len(set(ms[:10])) == len(set(ms[10:])) == 1 and abs(3 * ms[0] - ms[-1]) <= 2
    caps = [min(m, 40) for m in ms]
    capped = accounting.fit_layer_entries(n, budget, weights, cost, caps=caps)
    assert all(c <= cap for c, cap in zip(capped, caps)) and total(capped) <= budget + 1e-6


def test_quantize_block_keeps_the_image_grid(adapter):
    """A RAM-only re-store of a quantized image reuses its key grid, so unchanged keys come back unchanged."""
    runner, _, _ = ingest(adapter, 1)
    cache = runner.cache
    seg = cache.segment_of_image(0)
    quantize_block(cache, 0, seg, cache.get_block(0, seg), K3V2I)
    once = cache.get_block(0, seg)
    quantize_block(cache, 0, seg, once, K3V2I)
    twice = cache.get_block(0, seg)
    assert torch.allclose(once.k, twice.k, atol=1e-5) and all(torch.equal(a, b) for a, b in zip(once.grid, twice.grid))
