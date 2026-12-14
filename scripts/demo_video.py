"""Render a video of KTV compressing one real session: every picture's tokens as the compressed cache stands for them
after every step, the memory against the cap, and each question's answer from the full cache, Attention Matching
and KTV.

First record the session on the real packed runtime (KTV, Attention Matching and the controls, through the same
protocol as the experiments; KTV additionally writes which entry stands for each token, read-only):

    uv run python -I scripts/demo_video.py record --out results/demo/session --trace results/demo/trace

then render it (PIL frames; MP4 with the ``video`` extra installed, else an animated GIF):

    uv run --extra video python -I scripts/demo_video.py render --rows results/demo/session \
        --trace results/demo/trace --out results/demo/ktv_demo.mp4 [--layer 20]

The defaults pick the first session of the held-out cohort (``--n-sessions 37 --fresh-after 75 --session 0``) at a
3.125 % cap. In every picture, each token cell (Qwen's 28-pixel merged patches) is drawn by what the cache keeps of
it at the shown layer:
- shown plainly with a yellow outline: an entry standing for this token alone (unmerged; its key is still 3-bit
  and its bias and value are refit);
- tinted, one colour per entry: **merged**, the same colour is one entry (exact k-means membership,
  ``ktv.demo.tracking``);
- darkened: **evicted**, nothing stands for it.
"""

from __future__ import annotations

import argparse
import colorsys
import io
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

W, H = 1600, 904
TILE = 176
FONT_DIR = Path("/usr/share/fonts/truetype/dejavu")
TOKEN_BYTES = 36 * 2 * 2 * 128 * 2  # one token's K and V over 36 layers, 2 KV heads, head dim 128, 16 bits
ARMS = {"full": "Full cache", "attention_matching": "Attention Matching", "ktv": "KTV (ours)"}
TRACE_LAYERS = (4, 20, 32)
OLD_NAMES = {"ktv_kme_demo": "ktv", "ktv_h2o_refit_fs": "attention_matching"}  # recordings made before the rename
STEPS_TEXT = [
    "1  score every entry by the attention it gets from question-blind reference queries",
    "2  keep the top 25 % of the share unmerged, evict half of the rest of the reduction",
    "3  k-means-merge the rest (mean key and value, bias = log of the merged mass); 3-bit keys on the image's grid",
    "4  closed-form refit of every entry's bias and value to match the previous cache; 2-bit values",
]


def font(size, bold=False):
    from PIL import ImageFont
    name = "DejaVuSans-Bold.ttf" if bold else "DejaVuSans.ttf"
    try:
        return ImageFont.truetype(str(FONT_DIR / name), size)
    except OSError:
        return ImageFont.load_default()


def colour(j: int) -> tuple:
    r, g, b = colorsys.hsv_to_rgb((j * 0.6180339887) % 1.0, 0.75, 1.0)
    return int(r * 255), int(g * 255), int(b * 255)


def tile(picture_bytes: bytes, grid, rec, layer: int):
    """The picture resized to the token grid's aspect, each token cell drawn by its fate."""
    from PIL import Image, ImageDraw
    img = Image.open(io.BytesIO(picture_bytes)).convert("RGB")
    rows, cols = grid
    scale = TILE / max(rows, cols)
    w, h = max(1, round(cols * scale)), max(1, round(rows * scale))
    img = img.resize((w, h))
    if rec is None:
        return img, None
    owner, kind = rec["owner"], rec["kind"]
    over = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    d = ImageDraw.Draw(over)
    n_kept = n_merged = n_evicted = 0
    for t, o in enumerate(owner[:rows * cols]):
        r, c = divmod(t, cols)
        box = (int(c * scale), int(r * scale), int((c + 1) * scale) - 1, int((r + 1) * scale) - 1)
        if o < 0:
            d.rectangle(box, fill=(0, 0, 0, 190))
            n_evicted += 1
        elif kind[o] == "kept":
            d.rectangle(box, outline=(255, 230, 0, 255))
            n_kept += 1
        else:
            d.rectangle(box, fill=colour(o) + (85,))
            n_merged += 1
    img = Image.alpha_composite(img.convert("RGBA"), over).convert("RGB")
    stats = {"tokens": len(owner), "entries": len(kind), "kept": sum(k == "kept" for k in kind),
             "merged_entries": sum(k == "merged" for k in kind), "evicted_tokens": n_evicted}
    return img, stats


def wrap(text, width):
    import textwrap
    return textwrap.wrap(text, width) or [""]


def frame(session, step, trace, steps, rows_by_step, layer, cap, title_note=""):
    from PIL import Image, ImageDraw
    im = Image.new("RGB", (W, H), (18, 20, 26))
    d = ImageDraw.Draw(im)
    d.text((30, 18), "KTV: question-blind compression of a streaming image chat's KV cache", font=font(30, True),
           fill=(240, 240, 240))
    d.text((30, 58), f"Qwen2.5-VL-3B · real packed cache · cap {cap * 100:g} % of the session's 16-bit image KV · "
           f"layer {layer} shown{title_note}", font=font(18), fill=(170, 175, 190))
    n = len(session.pictures)
    shown = step
    x0, y0 = 30, 100
    for i in range(n):
        x = x0 + i * (TILE + 18)
        d.rectangle((x - 2, y0 - 2, x + TILE + 2, y0 + TILE + 2), outline=(60, 64, 76))
        d.text((x, y0 + TILE + 8), f"picture {i + 1}", font=font(15, True), fill=(220, 220, 220))
        if i >= shown:
            d.text((x + TILE // 2 - 30, y0 + TILE // 2 - 10), "not yet", font=font(16), fill=(90, 95, 110))
            continue
        rec = None
        if trace is not None:
            rec = trace["layers"].get(str(layer), {}).get(str(i))
        grid = trace["grids"][i] if trace is not None else (16, 16)
        t, stats = tile(session.pictures[i].image_bytes, grid, rec, layer)
        im.paste(t, (x + (TILE - t.width) // 2, y0 + (TILE - t.height) // 2))
        if stats is None:
            d.text((x, y0 + TILE + 28), "uncompressed (16-bit)", font=font(13), fill=(150, 200, 150))
        else:
            d.text((x, y0 + TILE + 28), f"{stats['tokens']} tokens → {stats['entries']} entries", font=font(13),
                   fill=(200, 200, 210))
            d.text((x, y0 + TILE + 46), f"{stats['kept']} unmerged · {stats['merged_entries']} merged", font=font(13),
                   fill=(200, 200, 210))
            d.text((x, y0 + TILE + 64), f"{stats['evicted_tokens']} tokens evicted", font=font(13),
                   fill=(150, 150, 160))
    # memory bar
    st = steps.get(step - 1)
    yb = y0 + TILE + 100
    if trace is not None:
        tokens = sum(r * c for r, c in trace["grids"][:shown])
    else:
        tokens = None
    if st is not None:
        used, budget = st["image_bytes"], st["budget_bytes"]
        full = tokens * TOKEN_BYTES if tokens else None
        d.text((30, yb), "image KV memory", font=font(18, True), fill=(230, 230, 230))
        bw = 900
        d.rectangle((260, yb, 260 + bw, yb + 24), outline=(90, 95, 110))
        frac = min(1.0, used / budget) if budget else 0
        d.rectangle((260, yb, 260 + int(bw * frac), yb + 24), fill=(80, 170, 255))
        d.text((1180, yb + 2), f"{used / 2**20:.2f} / {budget / 2**20:.2f} MiB cap", font=font(16),
               fill=(220, 220, 220))
        if full:
            d.text((260, yb + 30), f"uncompressed, these {shown} pictures would take {full / 2**20:.1f} MiB "
                   f"({full / max(used, 1):.0f}× more)", font=font(15), fill=(160, 165, 180))
    # legend and method
    yl = yb + 70
    d.rectangle((30, yl + 3, 46, yl + 19), outline=(255, 230, 0), width=2)
    d.text((54, yl), "unmerged", font=font(15), fill=(220, 220, 220))
    d.rectangle((190, yl + 3, 206, yl + 19), fill=colour(3))
    d.text((214, yl), "merged (same colour = one entry)", font=font(15), fill=(220, 220, 220))
    d.rectangle((500, yl + 3, 516, yl + 19), fill=(40, 40, 40), outline=(90, 90, 90))
    d.text((524, yl), "evicted", font=font(15), fill=(220, 220, 220))
    if trace is not None and trace.get("assignment") != "exact":  # traces recorded before exact tracking
        d.text((640, yl), "(merged tokens are drawn at their nearest merged key: an approximation of the k-means "
               "assignment)", font=font(13), fill=(130, 135, 150))
    for j, line in enumerate(STEPS_TEXT):
        d.text((30, yl + 34 + j * 22), line, font=font(15), fill=(175, 180, 195))
    # questions asked at this step
    yq = yl + 140
    d.text((30, yq), "Questions asked now (about pictures already compressed)", font=font(18, True),
           fill=(230, 230, 230))
    qs = rows_by_step.get(step, [])
    yy = yq + 32
    for q in qs[:2]:
        head = f"About picture {q['picture']}: {q['question']}"
        for line in wrap(head, 120)[:2]:
            d.text((30, yy), line, font=font(16, True), fill=(235, 225, 160))
            yy += 22
        d.text((30, yy), f"reference: {q['answer']}", font=font(15), fill=(160, 165, 180))
        yy += 22
        for arm, label in ARMS.items():
            r = q["arms"].get(arm)
            if r is None:
                continue
            ok = r["score"] >= 0.5
            mark, colr = ("✓", (110, 220, 120)) if ok else ("✗", (240, 110, 110))
            d.text((50, yy), f"{label:<20}", font=font(15), fill=(210, 210, 215))
            d.text((260, yy), f"{mark}  {r['pred'][:80]}", font=font(15), fill=colr)
            d.text((1100, yy), f"answer NLL {r['nll']:.2f}", font=font(14), fill=(150, 155, 170))
            yy += 21
        yy += 10
    if not qs:
        d.text((30, yy), "(none at this step)", font=font(15), fill=(120, 125, 140))
    tally = {arm: [0, 0] for arm in ARMS}
    for s_ in range(1, step + 1):
        for q in rows_by_step.get(s_, []):
            for arm, r in q["arms"].items():
                tally[arm][0] += r["score"] >= 0.5
                tally[arm][1] += 1
    if tally["full"][1]:
        line = "   ·   ".join(f"{ARMS[a]} {c}/{n}" for a, (c, n) in tally.items() if n)
        d.text((30, H - 40), f"correct so far: {line}", font=font(16, True), fill=(200, 205, 220))
    return im


def card(lines):
    """A text card: [(text, size, bold, colour)]."""
    from PIL import Image, ImageDraw
    im = Image.new("RGB", (W, H), (18, 20, 26))
    d = ImageDraw.Draw(im)
    y = 120
    for text, size, bold, col in lines:
        for line in wrap(text, int(1500 / (size * 0.55))):
            d.text((80, y), line, font=font(size, bold), fill=col)
            y += int(size * 1.45)
        y += int(size * 0.5)
    return im


INTRO = [
    ("KTV: keeping pictures in a chat's memory under a hard cap", 40, True, (240, 240, 240)),
    ("A user shares 8 pictures one at a time and asks about each one three pictures later (or at the end). The model's KV cache for "
     "the pictures must stay under 3.125 % of its 16-bit size after every turn, and nothing removed can be brought "
     "back.", 22, False, (200, 205, 220)),
    ("KTV compresses each picture before any question about it exists (question-blind): it keeps the most-attended "
     "tokens unmerged, evicts the least-attended ones, merges the rest, and then solves every entry's bias and "
     "value in closed form, so that attention to the picture matches what it was before compression.",
     22, False, (200, 205, 220)),
    ("Real packed cache: 3-bit keys, 2-bit values, bytes measured on the GPU. Qwen2.5-VL-3B on a held-out "
     "ChartQA + TextVQA session.", 20, False, (160, 165, 180)),
]


def arm_name(policy: str) -> str:
    name, at, level = policy.partition("@")
    return OLD_NAMES.get(name, name) + at + level


def load_session(args):
    import importlib.util
    spec = importlib.util.spec_from_file_location("evaluate", ROOT / "scripts" / "evaluate.py")
    ev = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(ev)
    ns = argparse.Namespace(suite="chartqa_textvqa", n_sessions=args.n_sessions, n_images=8, seed=0, split="test",
                            interleave=3, fresh_after=args.fresh_after)
    return ev.build_sessions(ns)[args.session]


def record(args):
    """Run the session (full, no_image, Attention Matching, and KTV with the trace) and write rows and trace."""
    import dataclasses

    import torch

    from ktv import models
    from ktv.compression.bank import QueryBank
    from ktv.demo.tracking import tracked_policy
    from ktv.eval.protocol import Arm, run_session
    from ktv.policies import make
    from ktv.runtime.env import default_device

    trace_root = Path(args.trace)

    class TracedKTV(type(tracked_policy("ktv"))):
        """KTV with owner tracking, writing ``<trace>/<session>/stepNN.json`` after every step."""

        def on_step(self, ctx) -> None:
            super().on_step(ctx)
            r = ctx.runner
            cache = r.cache
            layers = {}
            for layer in TRACE_LAYERS:
                per_image = {}
                for image, owners in self.owners.items():
                    stored = cache.get_block(layer, cache.segment_of_image(image)).slots
                    own = owners[layer]
                    index = torch.where(own >= 0, torch.searchsorted(stored, own.clamp(min=0)), -1)
                    size = torch.bincount(index[index >= 0], minlength=len(stored))
                    per_image[str(image)] = {"owner": index.tolist(),
                                             "kind": ["kept" if n == 1 else "merged" for n in size.tolist()]}
                layers[str(layer)] = per_image
            d = trace_root / (ctx.session_id or "session")
            d.mkdir(parents=True, exist_ok=True)
            rec = {"step": len(r.image_spans), "grids": [list(g) for g in r.image_grids], "layers": layers,
                   "assignment": "exact" if self.assignments["nearest"] == 0 else "partly nearest-key"}
            (d / f"step{rec['step']:02d}.json").write_text(json.dumps(rec))

    session = load_session(args)
    adapter = models.load(models.DEFAULT_MODEL, args.device or default_device(), torch.bfloat16, 512)
    bank = QueryBank.synthetic(adapter, size=1024, seed=0, max_offset=256)
    arms = [Arm(make("attention_matching"), args.cap), Arm(TracedKTV(), args.cap)]
    rows, steps = run_session(adapter, session, arms, bank, 16, timed=True)
    stem = Path(args.out)
    stem.parent.mkdir(parents=True, exist_ok=True)
    Path(f"{stem}.jsonl").write_text("".join(json.dumps(dataclasses.asdict(r)) + "\n" for r in rows))
    Path(f"{stem}.steps.jsonl").write_text("".join(json.dumps(dataclasses.asdict(s)) + "\n" for s in steps))
    print(f"wrote {stem}.jsonl, {stem}.steps.jsonl and the trace in {trace_root / session.session_id}")


def render(args):
    if args.extra_path:
        sys.path.append(args.extra_path)
    session = load_session(args)
    sid = session.session_id
    cap_tag = f"@{args.cap * 100:g}"
    rows = [json.loads(line) for line in open(f"{args.rows}.jsonl")]
    rows = [r for r in rows if r["session_id"] == sid]
    steps = {}
    for line in open(f"{args.rows}.steps.jsonl"):
        r = json.loads(line)
        if r["session_id"] == sid and arm_name(r["policy"]) == f"ktv{cap_tag}":
            steps[r["step"]] = r
    qtext = {q.item_id: q for q in session.questions}
    by_step = {}
    for r in rows:
        r["policy"] = arm_name(r["policy"])
        arm = r["policy"].split("@")[0]
        if arm not in ARMS or (("@" in r["policy"]) and not r["policy"].endswith(cap_tag)):
            continue
        step = r["asked_after"]
        q = by_step.setdefault(step, {}).setdefault(r["item_id"], {
            "picture": r["picture"], "question": qtext[r["item_id"]].text,
            "answer": qtext[r["item_id"]].reference, "arms": {}})
        q["arms"][arm] = r
    rows_by_step = {s: list(v.values()) for s, v in by_step.items()}
    tdir = Path(args.trace) / sid
    frames = [card(INTRO)]
    outro = Path(args.rows).with_name("outro.json")
    for step in range(1, len(session.pictures) + 1):
        f = tdir / f"step{step:02d}.json"
        trace = json.loads(f.read_text()) if f.exists() else None
        frames.append(frame(session, step, trace, steps, rows_by_step, args.layer, args.cap))
    if outro.exists():
        frames.append(card([(t, sz, b, tuple(c)) for t, sz, b, c in json.loads(outro.read_text())]))
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    for i, im in enumerate(frames):
        im.save(out.with_name(f"{out.stem}_frame{i}.png"))
    try:
        import imageio.v2 as imageio
        import numpy as np
        fps = 10
        with imageio.get_writer(str(out), fps=fps, codec="libx264", quality=8, macro_block_size=8) as w:
            frames_np = [np.asarray(im) for im in frames]
            for a in frames_np:
                for _ in range(int(args.seconds * fps * (2.2 if a is frames_np[0] or a is frames_np[-1] else 1))):
                    w.append_data(a)
        print("wrote", out)
    except ImportError:
        gif = out.with_suffix(".gif")
        frames[0].save(gif, save_all=True, append_images=frames[1:], duration=int(args.seconds * 1000), loop=0)
        print("wrote", gif)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="command", required=True)
    rec = sub.add_parser("record", help="run the session and write rows and trace")
    ren = sub.add_parser("render", help="render the video from a recording")
    for p in (rec, ren):
        p.add_argument("--trace", required=True, help="trace directory")
        p.add_argument("--n-sessions", type=int, default=37)
        p.add_argument("--fresh-after", type=int, default=75)
        p.add_argument("--session", type=int, default=0)
        p.add_argument("--cap", type=float, default=0.03125)
    rec.add_argument("--out", required=True, help="output stem for the rows (.jsonl, .steps.jsonl)")
    rec.add_argument("--device", default=None)
    ren.add_argument("--rows", required=True, help="stem of the recorded rows")
    ren.add_argument("--layer", type=int, default=20, choices=TRACE_LAYERS)
    ren.add_argument("--seconds", type=float, default=3.5, help="per step")
    ren.add_argument("--out", required=True)
    ren.add_argument("--extra-path", default=None, help="a directory with imageio / imageio_ffmpeg (appended)")
    args = ap.parse_args()
    (record if args.command == "record" else render)(args)


if __name__ == "__main__":
    main()
