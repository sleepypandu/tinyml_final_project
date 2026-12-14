from types import SimpleNamespace

import torch

from ktv import policies
from ktv.cache.kvcache import Block
from ktv.eval.protocol import _feed_image


class IdentityRope:
    def cos_sin(self, positions, device):
        return None, None, 1.0

    def apply_rope(self, keys, cos, sin):
        return keys

    def invert_rope(self, keys, cos, sin, scaling):
        return keys


def test_streammem_keeps_a_salient_entry_and_a_weighted_prototype():
    keys = torch.tensor([[[0.0, 0.0], [3.0, 0.0], [1.0, 0.0]]])
    values = torch.tensor([[[1.0, 9.0], [2.0, 0.0], [8.0, 2.0]]])
    block = Block(keys, values, torch.zeros(1, 3), torch.tensor([3, 7, 11]))
    runner = SimpleNamespace(adapter=IdentityRope(), positions=torch.arange(12))
    ctx = SimpleNamespace(runner=runner, template={0: torch.tensor([[[1.0, 0.0]]])})
    policy = policies.make("streammem")
    compressed = policy.shrink(ctx, 0, 0, 0, block, 2)
    weight = (keys[0, :, 0] / 2**0.5).softmax(dim=0)
    assert torch.equal(compressed.slots, torch.tensor([7, 11]))
    assert torch.equal(compressed.k[:, 0], keys[:, 1])
    assert torch.allclose(compressed.k[:, 1], (keys * weight[None, :, None]).sum(dim=1))
    assert torch.allclose(compressed.v[:, 1], (values * weight[None, :, None]).sum(dim=1))
    assert policy.shrink(ctx, 0, 0, 0, block, 1).slots.tolist() == [11]


def test_ingest_captures_the_template_without_changing_image_queries():
    # The six newly fed tokens include two visual tokens and a three-token template.
    suffix = [6, 7, 8]
    runner = SimpleNamespace(ids=torch.tensor([[0]]), cache=SimpleNamespace(query_log=None), image_spans=[(1, 3)],
                             processor=SimpleNamespace(tokenizer=SimpleNamespace(encode=lambda text, **kwargs: suffix)))
    query = torch.arange(6, dtype=torch.float32).reshape(1, 1, 6, 1)

    def feed(conv, add_generation_prompt):
        if add_generation_prompt:
            runner.ids = torch.tensor([[0, 2, 3, 4, *suffix]])
            runner.cache.query_log.append((0, query))

    runner.feed = feed
    conv = SimpleNamespace(user=lambda *a, **k: None, assistant=lambda *a, **k: None)
    session = SimpleNamespace(pictures=[SimpleNamespace(image=lambda: None)], picture_text=lambda t: "image")
    template = {}
    own = _feed_image(runner, conv, session, 0, True, template=template)
    assert torch.equal(own[0], query[0, :, :2].bfloat16())
    assert torch.equal(template[0], query[0, :, -3:].bfloat16())
    assert runner.cache.query_log is None
