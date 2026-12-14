import torch

from ktv import policies
from ktv.cache.kvcache import Block


def test_value_norm_eviction_uses_both_heads_and_preserves_positions():
    values = torch.tensor([[[3.0, 0.0], [0.0, 2.0], [1.0, 0.0]],
                           [[0.0, 0.0], [0.0, 4.0], [0.0, 0.0]]])
    keys = torch.randn(2, 3, 2)
    block = Block(keys, values, torch.zeros(2, 3), torch.tensor([3, 7, 11]), None, None)
    policy = policies.make("value_norm")
    assert policy.shrink(None, 0, 0, 0, block, 3) is block
    kept = policy.shrink(None, 0, 0, 0, block, 2)
    assert torch.equal(kept.slots, torch.tensor([3, 7]))
    highest = policy.shrink(None, 0, 0, 0, block, 1)
    assert torch.equal(highest.slots, torch.tensor([7]))
    assert torch.equal(highest.k, keys[:, 1:2])
