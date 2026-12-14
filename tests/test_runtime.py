"""The runtime: incremental feeding through the KV cache matches the stock model; rollback, forks and removal behave.

    uv run pytest -s -q                       # tiny random model, CPU (default)
    KTV_REAL_MODEL=1 uv run pytest -s -q      # real 3B model, bf16 on MPS
"""

import pytest
import torch
from helpers import DEVICE, DTYPE, TOL, two_image_runner

from ktv.runtime import Conversation, Runner


def rel(a: torch.Tensor, b: torch.Tensor, ref: torch.Tensor) -> float:
    return (a - b).abs().max().item() / ref.abs().max().item()


def first_turn(runner, processor, images, generate_tokens=0):
    conv = Conversation(processor).user("What kind of chart is this?", images=[images[0]])
    chunks = [runner.feed(conv, add_generation_prompt=True)]
    if generate_tokens:
        ckpt = runner.checkpoint()
        runner.generate(generate_tokens)
        runner.restore(ckpt)
    conv.assistant("It is a bar chart.")
    chunks.append(runner.feed(conv, add_generation_prompt=False))
    return conv, chunks


def second_turn(runner, conv, images, with_image):
    if with_image:
        conv.user("How does this chart differ from the previous one?", images=[images[1]])
    else:
        conv.user("How many bars does it have?")
    return runner.feed(conv, add_generation_prompt=True)


def stock_forward(adapter, conv):
    adapter.set_text_attention("sdpa")
    enc = conv.encode(add_generation_prompt=True).to(DEVICE)
    with torch.inference_mode():
        return adapter.model(**enc).logits[0], enc


def _check_against_stock(adapter, images, image_in_turn2):
    runner = Runner(adapter)
    conv, chunks = first_turn(runner, adapter.processor, images)
    chunks.append(second_turn(runner, conv, images, image_in_turn2))
    ours = torch.cat([c[0] for c in chunks]).float()
    ref, enc = stock_forward(adapter, conv)
    ref = ref.float()
    assert ours.shape == ref.shape
    err = rel(ours, ref, ref)
    agree = (ours.argmax(-1) == ref.argmax(-1)).float().mean().item()
    print(f"\nincremental vs stock: rel err {err:.1e}, argmax agreement {agree:.4f}")
    assert agree >= TOL["agree"] and err <= TOL["vs_stock"]
    if DTYPE != torch.float32:
        return
    ours_gen = runner.generate(16)
    adapter.set_text_attention("sdpa")
    with torch.inference_mode():
        ref_gen = adapter.model.generate(**enc, max_new_tokens=16, do_sample=False)[0, enc["input_ids"].shape[1]:]
    assert ours_gen == ref_gen.tolist()


def test_incremental_matches_stock_image_in_turn_1(adapter, images):
    _check_against_stock(adapter, images, image_in_turn2=False)


def test_incremental_matches_stock_images_in_turns_1_and_2(adapter, images):
    _check_against_stock(adapter, images, image_in_turn2=True)


def test_segments_cover_the_conversation(adapter, images):
    runner, _ = two_image_runner(adapter, images)
    cache = runner.cache
    kinds = [s.kind for s in cache.segments]
    assert kinds == ["text", "image", "text", "image", "text"]  # text turns joined, one segment per image
    assert [(s.start, s.end) for s in cache.segments if s.kind == "image"] == runner.image_spans
    assert cache.segments[-1].end == runner.ids.shape[1] == cache.n_logical
    for layer in range(cache.num_layers):
        assert sum(cache.entries(layer, s) for s in range(len(cache.segments))) == runner.ids.shape[1]


def test_dropping_an_image_removes_it(adapter, images):
    """Removing an image's entries (the no-image control) frees exactly its bytes and changes the next turn."""
    logits = {}
    for mode in ("keep", "drop"):
        runner, conv = two_image_runner(adapter, images)
        cache = runner.cache
        if mode == "drop":
            seg = cache.segment_of_image(0)
            before, img = cache.total_bytes(), cache.image_bytes([0])
            cache.drop(seg)
            assert cache.total_bytes() == before - img and cache.entries(0, seg) == 0
        logits[mode] = second_turn(runner, conv, images, with_image=False)[0].float()
    assert rel(logits["drop"], logits["keep"], logits["keep"]) >= TOL["mask_effect"]


def test_restore_after_generation_is_exact(adapter, images):
    """Teacher forcing: generate, roll back, then feed the reference answer == never generating."""
    outs = []
    for generate_tokens in (0, 8):
        runner = Runner(adapter)
        conv, _ = first_turn(runner, adapter.processor, images, generate_tokens=generate_tokens)
        outs.append(second_turn(runner, conv, images, with_image=False)[0].float())
    assert rel(outs[0], outs[1], outs[0]) <= 1e-6


def test_fork_is_independent(adapter, images):
    runner, conv = two_image_runner(adapter, images)
    total = runner.cache.total_bytes()
    child = runner.fork()
    child.cache.drop(child.cache.segment_of_image(1))
    second_turn(child, conv.copy(), images, with_image=False)
    assert runner.cache.total_bytes() == total and runner.cache.entries(0, 3) > 0


def test_generate_feeds_all_but_the_last_token(adapter, images, monkeypatch):
    """n generated tokens take n - 1 forwards: the first comes from the prefill, the last is never fed."""
    runner, conv = two_image_runner(adapter, images)
    conv.user("How many bars does it have?")
    runner.feed(conv, add_generation_prompt=True)
    fed, feed_token = [], runner._feed_token
    monkeypatch.setattr(runner, "_feed_token", lambda tok: (fed.append(tok), feed_token(tok)))
    tokens = runner.generate(5, eos_ids=[])
    assert len(tokens) == 5 and fed == tokens[:4]


def test_forward_suffix_refuses_gradient_checkpointing(adapter, images):
    runner, conv = two_image_runner(adapter, images)
    model = adapter.model
    model.gradient_checkpointing_enable()
    model.train()
    try:
        with pytest.raises(RuntimeError, match="checkpointing"):
            runner.forward_suffix(conv.copy().user("How many bars does it have?"), True)
    finally:
        model.gradient_checkpointing_disable()
        model.eval()
