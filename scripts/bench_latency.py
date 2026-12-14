"""Latency, memory and FLOPs of the real compressed cache on one fixed session, against stock HF (DynamicCache) and
our runtime with nothing compressed.

    uv run python -I scripts/bench_latency.py --n-images 8 --policies ktv,attention_matching --pixels
    uv run python -I scripts/bench_latency.py --n-images 2,4,8 --caps 0.0625      # scaling with images

For every config, pictures are fed one per turn and the policy compresses after each (one timed pass, per stage);
then one question is asked. TTFT = the question's prefill forward; TPOT = time per decoding forward (``--decode``
tokens, EOS ignored, so ``--decode`` - 1 forwards). Both are the median of ``--repeats`` runs after a warmup, and
both time model forwards only (device-synchronized), for stock HF and for our runtime alike: the conversation's
re-encoding by the processor and cache copies are outside the timed region. Memory: the cache's measured tensor
bytes, plus the allocator's bytes in use. One JSON line per config.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from ktv.runtime.env import cap_mps_memory, default_device, release_memory  # noqa: E402

cap_mps_memory()

import argparse  # noqa: E402
import contextlib  # noqa: E402
import json  # noqa: E402
import statistics  # noqa: E402
import time  # noqa: E402

import torch  # noqa: E402

from ktv import models, policies  # noqa: E402
from ktv.bench import flops, memory, timing  # noqa: E402
from ktv.compression.bank import QueryBank  # noqa: E402
from ktv.eval.datasets.chartqa_textvqa import build_sessions  # noqa: E402
from ktv.eval.protocol import _feed_image, token_bytes  # noqa: E402
from ktv.eval.session import question_text  # noqa: E402
from ktv.policies.base import StepContext  # noqa: E402
from ktv.runtime import Conversation, Runner  # noqa: E402


def median_seconds(fn, repeats):
    """``fn()`` returns the seconds it measured; the median of ``repeats`` runs after one warmup run."""
    fn()
    return statistics.median(fn() for _ in range(repeats))


def bench_ours(adapter, session, policy, cap, bank, args):
    runner = Runner(adapter)
    conv = Conversation(adapter.processor, add_vision_id=False)
    n = len(session.pictures)
    total = sum(adapter.image_tokens(p.image()) for p in session.pictures)
    gen = torch.Generator().manual_seed(0)
    own = [None] * n
    rec = timing.Recorder()
    compress_flops = 0
    steps = []
    if policy is not None:
        policy.start(runner)
    template = None
    with rec:
        for t in [*range(n), None]:
            if t is not None:
                template = {} if policy is not None and policy.needs_template_queries else None
                own[t] = _feed_image(runner, conv, session, t, policy is not None and policy.needs_own_queries,
                                     template=template)
            if policy is None:
                continue
            budget = cap * total * token_bytes(runner.cache)
            before = dict(rec.seconds)
            counter = flops.Counter() if args.flops else None
            with timing.stage("compress"), (counter or contextlib.nullcontext()):
                policy.on_step(StepContext(runner, t, budget, gen, own, bank, template=template))
            compress_flops += counter.total if counter else 0
            steps.append({"step": n if t is None else t, "image_bytes": runner.cache.image_bytes(),
                          "tensor_bytes": runner.cache.tensor_bytes(), "budget": budget,
                          "seconds": {k: v - before.get(k, 0) for k, v in rec.seconds.items()
                                      if k.startswith("compress") and v - before.get(k, 0) > 0}})
    stage_seconds = {k: v for k, v in rec.seconds.items()}
    conv.user(question_text(session.questions[0]))
    ckpt = runner.checkpoint()

    def prefill():
        runner.restore(ckpt)
        with timing.Recorder() as r:
            runner.feed(conv, add_generation_prompt=True)
        return r.seconds["prefill"]

    ttft = median_seconds(prefill, args.repeats)
    after_q = runner.checkpoint()

    def decode():
        runner.restore(after_q)
        with timing.Recorder() as r:
            runner.generate(args.decode, eos_ids=[])
        return r.seconds["decode"] / (args.decode - 1)

    tpot = median_seconds(decode, args.repeats)
    cache = runner.cache
    runner.restore(after_q)
    per_layer = [sum(cache.entries(layer, s) for s in range(len(cache.segments))) for layer in range(cache.num_layers)]
    return {"ttft": ttft, "tpot": tpot, "cache_tensor_bytes": cache.tensor_bytes(), "cache_bytes": cache.total_bytes(),
            "image_bytes": cache.image_bytes(), "full_16bit_bytes": cache.full_bytes(),
            "breakdown": memory.cache_breakdown(cache), "device_bytes": memory.device_bytes(),
            "ingest_seconds": stage_seconds, "compress_flops": compress_flops, "steps": steps,
            "context_entries": statistics.mean(per_layer), "context_entries_per_layer": per_layer,
            "decode_flops_per_token": flops.decoder_flops_per_token(adapter, per_layer)["total"]}


@torch.inference_mode()
def bench_stock(adapter, session, args):
    """Stock HF: the whole conversation up to the question prefilled once into a DynamicCache (outside the timing),
    then the question's prefill forward (TTFT) and decoding forwards (TPOT) with ``past_key_values``, each on a copy
    of the cache made before its timer starts."""
    from transformers import DynamicCache

    model = adapter.model
    adapter.set_text_attention("sdpa")
    conv = Conversation(adapter.processor, add_vision_id=False)
    for t in range(len(session.pictures)):
        conv.user(session.picture_text(t), images=[session.pictures[t].image()])
        conv.assistant("Got it.")
    ctx = conv.encode(add_generation_prompt=False).to(adapter.device)
    conv.user(question_text(session.questions[0]))
    full = conv.encode(add_generation_prompt=True).to(adapter.device)
    n_ctx, n_full = ctx["input_ids"].shape[1], full["input_ids"].shape[1]
    base = DynamicCache()
    model(**ctx, past_key_values=base, use_cache=True, logits_to_keep=1)  # full logits would be ~1 GB
    kv_bytes = sum(t.numel() * t.element_size() for layer in base.layers for t in (layer.keys, layer.values))
    question_ids = full["input_ids"][:, n_ctx:]
    question_pos = torch.arange(n_ctx, n_full, device=adapter.device)

    def question(cache):
        with timing.stage("prefill"):  # the same logits as our runtime computes (every new token's)
            return model(input_ids=question_ids, past_key_values=cache, use_cache=True, cache_position=question_pos)

    def prefill():
        cache = _copy_cache(base)
        with timing.Recorder() as r:
            question(cache)
        return r.seconds["prefill"]

    ttft = median_seconds(prefill, args.repeats)
    after = _copy_cache(base)
    first = question(after).logits[:, -1:].argmax(-1)

    def decode():
        c, tok = _copy_cache(after), first
        with timing.Recorder() as r:
            for i in range(args.decode - 1):  # as our generate: n tokens, n - 1 forwards
                with timing.stage("decode"):
                    o = model(input_ids=tok, past_key_values=c, use_cache=True,
                              cache_position=torch.tensor([n_full + i], device=adapter.device))
                tok = o.logits[:, -1:].argmax(-1)
        return r.seconds["decode"] / (args.decode - 1)

    tpot = median_seconds(decode, args.repeats)
    return {"ttft": ttft, "tpot": tpot, "cache_tensor_bytes": kv_bytes, "device_bytes": memory.device_bytes(),
            "context_entries": n_ctx, "decode_flops_per_token": flops.decoder_flops_per_token(adapter, n_full)["total"]}


@torch.inference_mode()
def bench_pixels(adapter, session, args, quality: int = 90):
    """Relaxed reference: keep each picture as a WebP (quality ``quality``) of exactly the pixels the processor feeds
    (resized to its grid), and at question time decode them and prefill the whole conversation again with stock HF
    (every token after the first image depends on the images, so all of it is recomputed). TTFT = WebP decode +
    that prefill, including the question; TPOT is then stock HF's. Memory: the WebP bytes (text KV not counted)."""
    import io

    from PIL import Image
    from transformers import DynamicCache

    model = adapter.model
    adapter.set_text_attention("sdpa")
    proc = adapter.processor
    blobs = []
    for p in session.pictures:
        img = p.image().convert("RGB")
        grid = proc.image_processor(images=[img], return_tensors="pt")["image_grid_thw"][0]
        patch = proc.image_processor.patch_size
        size = (int(grid[2]) * patch, int(grid[1]) * patch)
        buf = io.BytesIO()
        img.resize(size, Image.BICUBIC).save(buf, format="WEBP", quality=quality)
        blobs.append(buf.getvalue())

    def sync():
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        elif torch.backends.mps.is_available():
            torch.mps.synchronize()

    def ttft_once():
        sync()
        t0 = time.perf_counter()
        images = [Image.open(io.BytesIO(b)).convert("RGB") for b in blobs]
        conv = Conversation(proc, add_vision_id=False)
        for t, im in enumerate(images):
            conv.user(session.picture_text(t), images=[im])
            conv.assistant("Got it.")
        conv.user(question_text(session.questions[0]))
        full = conv.encode(add_generation_prompt=True).to(adapter.device)
        model(**full, past_key_values=DynamicCache(), use_cache=True, logits_to_keep=1)
        sync()
        return time.perf_counter() - t0

    ttft = median_seconds(ttft_once, args.repeats)
    return {"ttft": ttft, "tpot": float("nan"), "cache_tensor_bytes": sum(len(b) for b in blobs),
            "pixel_bytes": sum(len(b) for b in blobs), "webp_quality": quality, "device_bytes": memory.device_bytes(),
            "note": "TTFT includes WebP decode, preprocessing and the full re-prefill; TPOT = stock_hf's"}


def _copy_cache(cache):
    import copy

    return copy.deepcopy(cache)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--n-images", default="8", help="comma-separated session sizes")
    ap.add_argument("--policies", default="ktv,attention_matching")
    ap.add_argument("--caps", default="0.03125,0.0625")
    ap.add_argument("--repeats", type=int, default=5)
    ap.add_argument("--decode", type=int, default=32, help="tokens decoded per TPOT run (at least 2)")
    ap.add_argument("--flops", action="store_true")
    ap.add_argument("--no-stock", action="store_true")
    ap.add_argument("--pixels", action="store_true", help="also the stored-WebP re-ingest reference (relaxed)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--model", default=models.DEFAULT_MODEL)
    ap.add_argument("--max-image-tokens", type=int, default=512)
    ap.add_argument("--device", default=default_device())
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    if args.decode < 2:
        ap.error("--decode must be at least 2")
    out = Path(args.out or f"results/bench-{time.strftime('%Y%m%d-%H%M%S')}.jsonl")
    out.parent.mkdir(parents=True, exist_ok=True)
    sizes = [int(x) for x in args.n_images.split(",")]
    sessions = {n: build_sessions(1, n, args.seed, split="test")[0] for n in sizes}
    adapter = models.load(args.model, args.device, torch.bfloat16, args.max_image_tokens)
    bank = QueryBank.synthetic(adapter, size=1024, seed=0, max_offset=256)
    with out.open("a") as f:
        for n, session in sessions.items():
            configs = [("stock_hf", None, None)] * (not args.no_stock) + [("pixels_webp90", None, None)] * args.pixels
            configs += [("ours_full", None, None)]
            caps = [float(x) for x in args.caps.split(",")]
            configs += [(p, p, c) for p in args.policies.split(",") if p
                        for c in (caps[:1] if getattr(policies.make(p), "uncapped", False) else caps)]
            for label, pname, cap in configs:
                if label == "stock_hf":
                    row = bench_stock(adapter, session, args)
                elif label == "pixels_webp90":
                    row = bench_pixels(adapter, session, args)
                else:
                    row = bench_ours(adapter, session, policies.make(pname) if pname else None, cap, bank, args)
                row = {"config": label if cap is None else f"{label}@{100 * cap:g}", "n_images": n, **row}
                f.write(json.dumps(row) + "\n")
                f.flush()
                comp = sum(v for k, v in row.get("ingest_seconds", {}).items() if k == "compress")
                print(f"{n} images  {row['config']:<24} cache {row['cache_tensor_bytes'] / 2**20:8.1f} MiB  "
                      f"TTFT {1e3 * row['ttft']:7.1f} ms  TPOT {1e3 * row['tpot']:6.1f} ms  compress {comp:6.2f} s")
                release_memory()


if __name__ == "__main__":
    main()
