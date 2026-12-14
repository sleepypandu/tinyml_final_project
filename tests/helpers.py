"""Shared test configuration.

Default: a tiny randomly initialized Qwen2.5-VL on CPU (fp32, 4 threads), so tests are fast and never
touch the GPU. ``KTV_REAL_MODEL=1`` switches to the real 3B model in bf16 on MPS (~7 GB), with GPU
memory capped so an oversized run fails instead of pushing the Mac into swap.
"""

import os

# Cap GPU memory at a fraction of the recommended working set (0.7: ~9 GiB on an 18 GB Mac, room for the 3B model in
# bf16 plus a session). Must be set before MPS is first used; the low watermark must not exceed the high one.
os.environ.setdefault("PYTORCH_MPS_HIGH_WATERMARK_RATIO", "0.7")
os.environ.setdefault("PYTORCH_MPS_LOW_WATERMARK_RATIO", "0.5")

import torch  # noqa: E402
from transformers import AutoConfig  # noqa: E402

MODEL = "Qwen/Qwen2.5-VL-3B-Instruct"
REAL = os.environ.get("KTV_REAL_MODEL") == "1"
if REAL:
    DEVICE = os.environ.get("KTV_TEST_DEVICE", "mps" if torch.backends.mps.is_available() else "cpu")
    DTYPE = getattr(torch, os.environ.get("KTV_TEST_DTYPE", "bfloat16"))
    MAX_IMAGE_TOKENS = 256
else:
    DEVICE, DTYPE, MAX_IMAGE_TOKENS = "cpu", torch.float32, 64
    torch.set_num_threads(4)  # leave cores free for everything else

# Errors are relative to max |logit|. fp32 paths should agree to rounding error; bf16 is looser.
TOL = {
    torch.float32: {"vs_stock": 1e-4, "agree": 1.0, "mask_vs_remove": 1e-5, "mask_effect": 1e-3},
    # bf16 on MPS: incremental prefill vs one stock forward agrees on ~94% of argmaxes (the original simulator scored
    # 0.9396 on the same test too); greedy generations may then differ, so they are compared in fp32 only.
    torch.bfloat16: {"vs_stock": float("inf"), "agree": 0.93, "mask_vs_remove": 5e-2, "mask_effect": 5e-2},
}[DTYPE]


def tiny_config():
    """The real Qwen2.5-VL config (same special tokens, M-RoPE sections, patching), shrunk to 2 layers.

    About 80M parameters, almost all in the 152k-token embedding table.
    """
    cfg = AutoConfig.from_pretrained(MODEL)
    text, vision = cfg.text_config, cfg.vision_config
    # Keep head_dim = 128 so the M-RoPE sections [16, 24, 24] still fit; 4 query heads share 2 KV heads.
    text.hidden_size, text.intermediate_size = 512, 1024
    text.num_hidden_layers, text.num_attention_heads, text.num_key_value_heads = 2, 4, 2
    if getattr(text, "layer_types", None):
        text.layer_types = text.layer_types[:2]
    vision.depth, vision.hidden_size, vision.num_heads, vision.intermediate_size = 2, 128, 2, 256
    vision.out_hidden_size, vision.fullatt_block_indexes = 512, [1]
    return cfg


def two_image_runner(adapter, images, packed=True):
    """A runner after two picture turns (each "Here is a picture." / "Got it.")."""
    from ktv.runtime import Conversation, Runner

    runner = Runner(adapter, packed=packed)
    conv = Conversation(adapter.processor, add_vision_id=False)
    for k in range(2):
        conv.user("Here is a picture.", images=[images[k]])
        runner.feed(conv, add_generation_prompt=True)
        conv.assistant("Got it.")
        runner.feed(conv, add_generation_prompt=False)
    return runner, conv


def ingest(adapter, n_images=2, packed=True):
    """A runner after ``n_images`` ChartQA pictures, with each image's own queries."""
    from ktv.eval.datasets.chartqa_textvqa import build_sessions
    from ktv.eval.protocol import _feed_image
    from ktv.runtime import Conversation, Runner

    session = build_sessions(1, n_images, seed=0)[0]
    runner = Runner(adapter, packed=packed)
    conv = Conversation(adapter.processor, add_vision_id=False)
    own = [_feed_image(runner, conv, session, t, True) for t in range(n_images)]
    return runner, conv, own


def reference(runner, image, own=None, bank_size=32):
    """The method's reference queries for one compression (as ktv_equal builds them)."""
    from ktv.compression.bank import QueryBank
    from ktv.compression.refit import BankMass, RefQueries

    a, cache = runner.adapter, runner.cache
    bank_q = QueryBank.synthetic(a, size=bank_size).rotated_after(a, runner.text_position(), runner.device)
    seg = cache.segment_of_image(image)
    return RefQueries(cache.n_kv, seg, runner.image_spans[image], bank_q, BankMass(cache, bank_q, cache.n_kv), image,
                      own=own)
