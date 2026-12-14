"""The closed-form least-squares key fit (``ktv.compression.keyfit.lsq_keys``)."""

import torch

from ktv.cache.kvcache import Block
from ktv.compression.keyfit import lsq_keys


class _Ref:
    def __init__(self, q):
        self.q = q

    def queries(self, layer, device):
        return self.q.to(device)


def _setup(seed=0, h=2, n=64, d=16, group=4, rows=512):
    g = torch.Generator().manual_seed(seed)
    centers = torch.randn(h, n // group, 1, d, generator=g) * 3
    k0 = (centers + torch.randn(h, n // group, group, d, generator=g)).reshape(h, n, d)  # clusters of ``group``
    v0 = torch.randn(h, n, d, generator=g)
    before = Block(k0, v0, torch.zeros(h, n), torch.arange(n), None, None)
    m = n // group
    kc = k0.reshape(h, m, group, d).mean(2)
    now = Block(kc, v0.reshape(h, m, group, d).mean(2), torch.full((h, m), float(torch.log(torch.tensor(group)))),
                torch.arange(0, n, group), None, None)
    q = torch.randn(h, rows, d, generator=g)
    return before, now, _Ref(q), {0: torch.ones(h, rows)}, g


def _mass_err(before, keys, bias, q, assign):
    d = keys.shape[-1]
    l0 = q @ before.k.transpose(-1, -2) * d ** -0.5
    lc = q @ keys.transpose(-1, -2) * d ** -0.5 + bias[:, None, :]
    onehot = torch.nn.functional.one_hot(assign, keys.shape[1]).float()  # [H, n, m]
    target = ((l0 - l0.amax(-1, keepdim=True)).exp() @ onehot).log() + l0.amax(-1, keepdim=True)
    return float(((lc - target) ** 2).mean())


def test_lsq_keys_matches_cluster_mass_better_than_the_mean_key():
    before, now, ref, w, g = _setup()
    out = lsq_keys({0: before}, {0: now}, w, ref, g, torch.float32, rows=512, lam=1e-4)[0]
    assign = torch.arange(before.m).div(4, rounding_mode="floor")[None].expand(2, -1)
    assert _mass_err(before, out[0], out[1], ref.q, assign) < 0.8 * _mass_err(before, now.k, now.bias, ref.q, assign)
    assert torch.equal(out[2], now.v)  # values are left to the refit


def test_lsq_keys_leaves_frozen_entries_exactly():
    before, now, ref, w, g = _setup(seed=1)
    fz = torch.zeros(now.m, dtype=torch.bool)
    fz[::3] = True
    out = lsq_keys({0: before}, {0: now}, w, ref, g, torch.float32, frozen={0: fz})[0]
    assert torch.equal(out[0][:, fz], now.k[:, fz])
    assert torch.equal(out[1][:, fz], now.bias[:, fz])
    assert not torch.equal(out[0][:, ~fz], now.k[:, ~fz])


def test_lsq_keys_leaves_singletons_alone():
    """An entry that stands for a single token already is that token: nothing to fit."""
    before, _, ref, w, g = _setup(seed=2)
    now = Block(before.k.clone(), before.v.clone(), before.bias.clone(), before.slots, None, None)
    out = lsq_keys({0: before}, {0: now}, w, ref, g, torch.float32)[0]
    assert torch.equal(out[0], now.k) and torch.equal(out[1], now.bias)


