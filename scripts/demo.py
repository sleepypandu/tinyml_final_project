"""Live demo: chat about pictures with an uncompressed cache, the KTV-compressed one and (optionally) the Attention
Matching and H2O baselines in the same storage, side by side, under a picture-memory cap that can be moved during the
conversation. The sessions are ktv/demo/session.py, on the experiments' runtime and registered policies.

    ./demo.sh          # the real model, bf16 on the GPU (installs and downloads on the first run)
    ./demo.sh --tiny   # a tiny random model on the CPU (the interface only)

Opens a local page (http://127.0.0.1:7860). Each shared picture is compressed in RAM as it arrives, with progress
shown as each cache finishes; questions typed meanwhile wait their turn. The cap is a share of what the pictures held
take uncompressed (1/32 to 1/1). The sample gallery (demo_samples/ next to this script) is the eight pictures of one
dev session (ChartQA validation charts and TextVQA validation photos); their questions come with reference answers,
so the answer table can also say which caches got them right. See docs/DEMO.md.
"""

import os

# Cap the GPU memory PyTorch may take, as a share of the Mac's recommended working set (about 2/3 of its RAM). Must be
# set before MPS is first used. The experiments' 0.4 leaves a 16 GB Mac about 4.3 GB, less than the 7.5 GB model;
# 1.0 gives it about 10.7 GB. Set the variables yourself to override.
os.environ.setdefault("PYTORCH_MPS_HIGH_WATERMARK_RATIO", "1.0")
os.environ.setdefault("PYTORCH_MPS_LOW_WATERMARK_RATIO", "0.8")
os.environ.setdefault("GRADIO_ANALYTICS_ENABLED", "False")  # no calls home (and nothing waits on the network)

import argparse  # noqa: E402
import functools  # noqa: E402
import html  # noqa: E402
import json  # noqa: E402
import logging  # noqa: E402
import platform  # noqa: E402
import socket  # noqa: E402
import subprocess  # noqa: E402
import sys  # noqa: E402
import tempfile  # noqa: E402
import time  # noqa: E402
import uuid  # noqa: E402
from pathlib import Path  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # repo root, so `ktv` imports under python -I

import gradio as gr  # noqa: E402
import torch  # noqa: E402
from PIL import Image  # noqa: E402
from transformers import AutoConfig, AutoProcessor, Qwen2_5_VLForConditionalGeneration  # noqa: E402

from ktv.compression.bank import QueryBank  # noqa: E402
from ktv.demo import (  # noqa: E402
    SIDES,
    UNCOMPRESSED,
    DemoError,
    DemoSession,
    answers_agree,
    check_cap,
    fraction_label,
    release_memory,
    warm_up,
)
from ktv.eval.metrics import score_answer  # noqa: E402
from ktv.models import adapter_for  # noqa: E402
from ktv.models.base import ModelAdapter  # noqa: E402

MODEL = "Qwen/Qwen2.5-VL-3B-Instruct"
MAX_IMAGE_TOKENS = 512  # as in the experiments
CAP_CHOICES = ("1/32", "1/16", "1/8", "1/4", "1/2", "1/1")  # the cap's stops: shares of the pictures' 16-bit memory
DEFAULT_CAP = "1/32"  # the experiments' main cap
DEFAULT_PORT = 7860  # gradio's usual; the next free one is used if another app holds it
BASELINES = [name for name in SIDES if name != "KTV"]
SLOTS = [UNCOMPRESSED, *SIDES]  # the region maps, left to right
SAMPLES = Path(__file__).resolve().parent / "demo_samples"
log = logging.getLogger("ktv.demo")

CSS = """
.ktv-head h2 {margin: 0 0 2px}
.ktv-head p {margin: 0; opacity: .8}
.ktv-notice p {margin: 0; font-size: 13px}
.ktv-mem {display:flex; flex-direction:column; gap:5px; font-size:13px}
.ktv-row {display:grid; grid-template-columns: minmax(5.5em, max-content) minmax(40px, 1fr) max-content;
          align-items:center; gap:8px}
.ktv-name {opacity:.8; white-space:nowrap}
.ktv-val {font-variant-numeric: tabular-nums; text-align:right; white-space:nowrap}
.ktv-bar {height:10px; border-radius:5px; background:rgba(127,127,127,.18); overflow:hidden}
.ktv-fill {height:100%; background:#2a78d6}
.ktv-fill.ktv-over {background:#d64545}
.ktv-muted {opacity:.7; font-size:12px}
.ktv-times {font-size:12px; opacity:.85; line-height:1.45}
.ktv-table {border-collapse:collapse; font-size:12px; width:100%; font-variant-numeric: tabular-nums}
.ktv-table th, .ktv-table td {padding:2px 6px; text-align:right; white-space:nowrap}
.ktv-table th:nth-child(-n+2), .ktv-table td:nth-child(-n+2) {text-align:left}
.ktv-table th.ktv-group {text-align:center; border-bottom:1px solid rgba(127,127,127,.35)}
.ktv-table .ktv-sub th {text-align:right; font-weight:500; opacity:.8}
.ktv-table .ktv-first {border-left:1px solid rgba(127,127,127,.35)}
.ktv-gallery label.float {position:static !important; margin:0 0 6px}
.ktv-gallery .grid-wrap {min-height:0 !important; max-height:none !important; height:auto !important;
                         overflow:visible !important; padding:0 !important}
.ktv-gallery .grid-container {grid-template-columns:repeat(4, minmax(0, 1fr)) !important;
                              grid-template-rows:none !important; grid-auto-rows:auto !important;
                              padding-top:0 !important; gap:6px !important}
.ktv-gallery .gallery-item {height:auto !important}
.ktv-gallery .thumbnail-item {width:100% !important; height:auto !important; aspect-ratio:1 / 1}
.ktv-map {height:clamp(120px, calc((100vh - 490px) / 2), 250px) !important}
.ktv-map label.float {font-size:12px !important}
.ktv-chat img {max-height:150px !important; width:auto !important; object-fit:contain}
.ktv-chat table {font-size:14px}
.ktv-chat th, .ktv-chat td:first-child, .ktv-chat td:nth-last-child(-n+2) {white-space:nowrap}
.ktv-chat td:nth-last-child(-n+2) {font-variant-numeric:tabular-nums; text-align:right}
.ktv-seg > .wrap:not([data-testid]) {display:grid !important; grid-auto-flow:column; grid-auto-columns:1fr;
                gap:0 !important; border:1px solid var(--border-color-primary); border-radius:var(--radius-lg);
                overflow:hidden}
.ktv-seg .wrap label {margin:0 !important; border:0 !important; border-radius:0 !important; box-shadow:none !important;
                      justify-content:center; padding:6px 2px !important; min-width:0; cursor:pointer;
                      font-variant-numeric:tabular-nums; white-space:nowrap}
.ktv-seg .wrap label + label {border-left:1px solid var(--border-color-primary) !important}
.ktv-seg .wrap label input {position:absolute; opacity:0; width:1px; height:1px; margin:0; pointer-events:none}
.ktv-seg .wrap label span {margin:0 !important}
.ktv-seg .wrap label.selected {background:var(--button-primary-background-fill) !important;
                               color:var(--button-primary-text-color) !important; font-weight:600}
.ktv-seg .wrap label:has(input:focus-visible) {outline:2px solid var(--color-accent); outline-offset:-2px}
"""


def cached(load_fn, *args, **kwargs):
    """``load_fn`` from the local Hugging Face cache, going online only if something is missing (so a demo
    without a network starts at once)."""
    try:
        return load_fn(*args, local_files_only=True, **kwargs)
    except OSError:
        return load_fn(*args, **kwargs)


def ram_gb() -> float | None:
    """This machine's RAM in GB, or None if it cannot tell."""
    try:
        if platform.system() == "Darwin":
            return int(subprocess.run(["sysctl", "-n", "hw.memsize"], capture_output=True, text=True).stdout) / 2**30
        with open("/proc/meminfo") as f:
            return int(f.readline().split()[1]) / 2**20
    except (OSError, ValueError):
        return None


def check_memory(device: str) -> None:
    """Stop early, with advice, on a Mac too small for the model; warn on a tight one."""
    gb = ram_gb()
    if device != "mps" or gb is None:
        return
    if gb < 15:
        sys.exit(f"This Mac has {gb:.0f} GB of RAM. The model alone takes 7.5 GB, so the demo needs 16 GB. Run it on "
                 "a GPU machine and view it here instead (docs/DEMO.md, 'Other machines'), or try --tiny.")
    if gb < 20:
        log.info("%.0f GB of RAM: enough, but close other heavy apps (browser tabs, IDEs) before starting.", gb)


def load(tiny: bool, device: str) -> ModelAdapter:
    """The model and processor in their adapter: the real model in bf16 on ``device`` with the experiments' 512
    tokens per picture, or (``tiny``) the real config shrunk to 2 layers with random weights, on the CPU."""
    processor = cached(AutoProcessor.from_pretrained, MODEL)
    if not tiny:
        model = cached(Qwen2_5_VLForConditionalGeneration.from_pretrained, MODEL, dtype=torch.bfloat16)
        adapter = adapter_for(model.to(device).eval(), processor)
        adapter.set_max_image_tokens(MAX_IMAGE_TOKENS)
        return adapter
    cfg = cached(AutoConfig.from_pretrained, MODEL)  # the real config shrunk to 2 layers (tests/helpers.tiny_config)
    text, vision = cfg.text_config, cfg.vision_config
    text.hidden_size, text.intermediate_size = 512, 1024
    text.num_hidden_layers, text.num_attention_heads, text.num_key_value_heads = 2, 4, 2
    if getattr(text, "layer_types", None):
        text.layer_types = text.layer_types[:2]
    vision.depth, vision.hidden_size, vision.num_heads, vision.intermediate_size = 2, 128, 2, 256
    vision.out_hidden_size, vision.fullatt_block_indexes = 512, [1]
    torch.manual_seed(0)
    adapter = adapter_for(Qwen2_5_VLForConditionalGeneration(cfg).eval(), processor)
    adapter.set_max_image_tokens(64)
    return adapter


def load_samples(folder: Path = SAMPLES) -> list[dict]:
    """The sample gallery (demo_samples/samples.json), or none if it is missing or unreadable."""
    try:
        meta = json.loads((folder / "samples.json").read_text())
        rows = [dict(row, path=str(folder / row["file"]), index=i) for i, row in enumerate(meta["items"])]
        return [row for row in rows if Path(row["path"]).is_file()]
    except (OSError, ValueError, KeyError, TypeError) as exc:
        log.warning("no sample gallery (%s)", exc)
        return []


def fmt_bytes(x: float) -> str:
    for unit, size in (("GB", 1e9), ("MB", 1e6), ("KB", 1e3)):
        if x >= size:
            v = x / size
            return f"{v:.2f} {unit}" if v < 10 else f"{v:.1f} {unit}"
    return f"{x:.0f} B"


def norm(text: str) -> str:
    return " ".join(str(text).lower().split())


def match_sample(question: str, samples: list[dict]) -> dict | None:
    q = norm(question)
    return next((row for row in samples if q in (norm(row["prompt"]), norm(row["question"]))), None)


def md_cell(text: str, limit: int = 160) -> str:
    text = " ".join(text.split())
    text = text if len(text) <= limit else text[: limit - 1] + "…"
    return html.escape(text).replace("|", "&#124;") or "<em>(empty)</em>"


# ----- panels


def memory_html(session: DemoSession | None) -> str:
    """The memory panel: each cache's picture memory, measured on its packed cache, against the cap."""
    if session is None or not session.pictures:
        return "<div class='ktv-muted'>Share a picture to start.</div>"
    names = list(session.sides)
    first = session.memory(names[0])
    rows = [f"<div class='ktv-row'><span class='ktv-name'>{UNCOMPRESSED}</span><span class='ktv-muted' "
            f"style='white-space:nowrap'>"
            f"{first.images_16bit / first.cap:.0f}× the cap</span><span class='ktv-val'>"
            f"{fmt_bytes(first.images_16bit)}</span></div>"]
    for name in names:
        m = session.memory(name)
        over = m.images > m.cap * (1 + 1e-6)
        fill = 100 * m.images / m.cap if m.cap else 0.0
        share = fraction_label(m.images / m.images_16bit if m.images_16bit else 0.0)
        rows.append(f"<div class='ktv-row' title='{share} of the pictures at 16-bit'>"
                    f"<span class='ktv-name'>{html.escape(name)}</span><div class='ktv-bar'>"
                    f"<div class='ktv-fill{' ktv-over' if over else ''}' style='width:{min(100.0, fill):.1f}%'>"
                    f"</div></div><span class='ktv-val'>{fmt_bytes(m.images)} · {share}</span></div>")
    pending = " Compressing…" if session.pending else ""
    return (f"<div class='ktv-mem'><div><b>Picture memory</b> · cap {fraction_label(session.cap)} of uncompressed "
            f"= {fmt_bytes(first.cap)} · {len(session.pictures)} picture{'s' if len(session.pictures) != 1 else ''}"
            f"{pending}</div>"
            + "".join(rows)
            + f"<div class='ktv-muted'>Measured on each packed cache. Bars: share of the cap used. Text (16-bit, "
              f"outside the cap): {fmt_bytes(first.text)} per cache.</div></div>")


def times_html(session: DemoSession | None) -> str:
    """The last compression and answer time of each cache."""
    if session is None or not session.pictures:
        return ""
    parts = ["<div class='ktv-times'><b>Last compression in RAM:</b> "
             + " · ".join(f"{html.escape(n)} {s.last_compress_s:.1f} s" for n, s in session.sides.items())]
    if session.last_answers:
        parts.append("<br><b>Last answers:</b> "
                     + " · ".join(f"{html.escape(n)} {a.seconds:.1f} s" for n, a in session.last_answers.items()))
    return "".join(parts) + "</div>"


def table_rows(session: DemoSession | None) -> list[list]:
    """Per picture: number, origin, its memory share under each cache, and the share of its tokens each cache keeps
    ("…" for a picture shared but not compressed yet)."""
    if session is None or not session.pictures:
        return []
    names = list(session.sides)
    mem = {name: session.memory(name) for name in names}

    def share(name: str, values: list[float], i: int) -> str:
        return "…" if session.sides[name].new_picture == i else fraction_label(values[i])

    rows = []
    for i in range(len(session.pictures)):
        meta = session.meta[i] or {}
        label = f"sample {meta['index'] + 1}" if "index" in meta else "upload"
        rows.append([str(i + 1), label, *[share(n, mem[n].shares, i) for n in names],
                     *[share(n, mem[n].entries, i) for n in names]])
    return rows


SHORT_NAMES = {"KTV": "KTV", "Attention Matching": "AM", "H2O": "H2O"}


def table_html(session: DemoSession | None) -> str:
    """The per-picture table, compact: each cache's memory of each picture and the entries it keeps."""
    if session is None or not session.pictures:
        return "<div class='ktv-muted'>No pictures yet.</div>"
    names = list(session.sides)
    k = len(names)
    short = [html.escape(SHORT_NAMES.get(n, n)) for n in names]
    head = (f"<tr><th rowspan='2'>#</th><th rowspan='2'>from</th><th colspan='{k}' class='ktv-group'>memory</th>"
            f"<th colspan='{k}' class='ktv-group'>entries kept</th></tr><tr class='ktv-sub'>"
            + "".join(f"<th{' class=ktv-first' if j == 0 else ''}>{n}</th>" for _ in range(2) for j, n in enumerate(short))
            + "</tr>")

    def cells(row: list) -> str:
        return "".join(f"<td{' class=ktv-first' if j in (2, 2 + k) else ''}>{html.escape(c)}</td>"
                       for j, c in enumerate(row))

    body = "".join(f"<tr>{cells(row)}</tr>" for row in table_rows(session))
    return (f"<table class='ktv-table'>{head}{body}</table><div class='ktv-muted'>Memory: the picture's share of its "
            "16-bit size in each cache. Entries: the share of its tokens kept, averaged over layers.</div>")


def cache_memory(session: DemoSession) -> dict[str, str]:
    """Each cache's picture memory, formatted, with its share of the pictures at 16-bit (the uncompressed cache:
    the pictures at 16-bit)."""
    first = session.memory(next(iter(session.sides)))
    out = {UNCOMPRESSED: f"{fmt_bytes(first.images_16bit)} · 1/1"}
    for name in session.sides:
        m = session.memory(name)
        share = fraction_label(m.images / m.images_16bit) if m.images_16bit else "0"
        out[name] = f"{fmt_bytes(m.images)} · {share}"
    return out


def answer_markdown(answers: dict, mems: dict[str, str], sample: dict | None, short: bool, cut: bool) -> str:
    """The answer table: every cache's answer as it arrives, whether it says what the uncompressed cache says,
    (sample questions, short answers) whether it is right, its picture memory and how long it took to answer."""
    order = list(mems)
    full = answers.get(UNCOMPRESSED)
    scored = sample is not None and short
    head = "| Cache | Answer | Same? |" + (" Correct? |" if scored else "") + " Memory | Time |"
    rule = "|:--|:--|:-:|" + (":-:|" if scored else "") + "--:|--:|"
    lines = [head, rule]
    for name in order:
        who = f"**{name}**"
        a = answers.get(name)
        if a is None:
            lines.append(f"| {who} | … | |" + (" |" if scored else "") + f" {mems[name]} | … |")
            continue
        same = "—" if name == UNCOMPRESSED else (
            "…" if full is None else ("✓" if answers_agree(a.text, full.text, short) else ("✗" if short else "≠")))
        cell = f"| {who} | {md_cell(a.text, 160 if short else 600)} | {same} |"
        if scored:
            s = score_answer(sample["source"], a.text, sample["answers"])
            cell += " ✓ |" if s >= 0.999 else " ✗ |" if s <= 0 else f" {s:.2f} |"
        cell += f" {mems[name]} | {a.seconds:.1f} s |"
        lines.append(cell)
    notes = ["Same?: says what the uncompressed cache says."
             + (" Correct?: the benchmark's score against the reference." if scored else "")
             + " Memory: the pictures as each cache stores them, and their share of the 16-bit size (the text,"
               " never compressed, is the same in every cache)."
             + " Time: from the question to the last answer token."]
    if sample is not None:
        ref = md_cell(sample["reference"])
        notes.append(f"Reference answer: **{ref}** (sample {sample['index'] + 1}; "
                     + ("ChartQA relaxed accuracy)" if sample["source"] == "chartqa" else "VQA accuracy)"))
        if not short:
            notes.append("Turn on short answers to score them as the benchmark does.")
    if cut:
        notes.append("The question was cut to its first 1,000 characters.")
    if not short:
        notes.append("≠: the words differ (long answers can say the same thing in other words).")
    return "\n".join(lines) + ("\n\n" + " ".join(notes) if notes else "")


# ----- the app


def cap_text(session: DemoSession) -> str:
    """The cap in force, for the chat: its share and what that comes to now."""
    return f"{fraction_label(session.cap)} = {fmt_bytes(session.cap * sum(session.sizes()) * session.bytes_per_token)}"


def build(adapter: ModelAdapter, bank: QueryBank, default_cap: str, max_new_tokens: int, samples: list[dict],
          notice: str = "") -> gr.Blocks:
    """The page: one conversation at a time (``DemoSession``), every handler on one GPU queue."""
    pictures_dir = Path(tempfile.mkdtemp(prefix="ktv-demo-"))
    sample_prompts = {row["index"]: row for row in samples}
    live: dict[str, DemoSession] = {}  # browser tab -> its conversation; at most one at a time

    def drop(key: str | None) -> None:
        old = live.pop(key, None)
        if old is not None:
            old.close()
            log.info("freed a conversation's caches (%d pictures)", len(old.meta))

    def new_session(cap, compare, request: gr.Request | None) -> DemoSession:
        """A new conversation. Any other one is closed first: a reloaded page keeps its old state on the server for
        a while, and two sets of caches (plus the allocator's cached blocks) do not fit next to the model."""
        for key in list(live):
            drop(key)
        sides = ("KTV", *[name for name in BASELINES if name in (compare or [])])
        session = DemoSession(adapter, bank, cap, sides=sides, max_new_tokens=max_new_tokens)
        live[getattr(request, "session_hash", None) or "local"] = session
        return session

    def save(picture: Image.Image) -> str:
        path = pictures_dir / f"{uuid.uuid4().hex}.png"
        picture.save(path)
        return str(path)

    def suggestions(session: DemoSession | None):
        rows = [] if session is None else [m for m in session.meta if m and m.get("index") in sample_prompts]
        choices = [(f"{m['index'] + 1}: {m['question']}", m["prompt"]) for m in rows]
        return gr.update(choices=choices, value=None,
                         label="Questions about the shared samples" if choices else "Questions (share a sample first)")

    def maps(session: DemoSession | None, which, layer, style):
        """The picture selector and one region map per cache (hidden where the session has no such cache)."""
        if session is None or not session.pictures:
            return (gr.update(choices=[], value=None),
                    *[gr.update(value=None, label=slot, visible=slot in (UNCOMPRESSED, "KTV")) for slot in SLOTS])
        n = len(session.pictures)
        try:
            k = min(max(int(which), 0), n - 1)
        except (TypeError, ValueError):  # nothing chosen (or a value that is not a picture): the newest
            k = n - 1
        try:
            layer_i = int(layer) - 1
        except (TypeError, ValueError):
            layer_i = None
        choices = []
        for i in range(n):
            meta = session.meta[i] or {}
            other = "index" in meta and meta["index"] != i  # name the sample when its number differs
            choices.append((f"{i + 1}" + (f" (sample {meta['index'] + 1})" if other else ""), i))
        out = [gr.update(choices=choices, value=k)]
        for slot in SLOTS:
            if slot != UNCOMPRESSED and slot not in session.sides:
                out.append(gr.update(value=None, visible=False))
                continue
            if slot != UNCOMPRESSED and session.sides[slot].pending:
                out.append(gr.update(label=f"{slot}: compressing…", visible=True))
                continue
            try:
                img = session.region_map(k, slot, layer_i, style="mosaic" if style == "Mosaic" else "regions")
                kept, total = session.entries(k, slot, layer_i)
                label = (f"{slot}: {total} tokens" if slot == UNCOMPRESSED
                         else f"{SHORT_NAMES.get(slot, slot)}: {kept} entries")
                out.append(gr.update(value=img, label=label, visible=True))
            except DemoError as exc:
                out.append(gr.update(value=None, label=f"{slot}: {exc}", visible=True))
        return tuple(out)

    def panels(session, which=None, layer=None, style="Regions"):
        """memory, times, per-picture table, picture selector, region maps, suggested questions"""
        return (memory_html(session), times_html(session), table_html(session),
                *maps(session, which, layer, style), suggestions(session))

    n_panel = 4 + len(SLOTS) + 1

    def guarded(fn):
        """Run a handler (a generator); a DemoError becomes a warning and anything else is logged and reported,
        leaving every output as it was."""
        @functools.wraps(fn)
        def wrapper(*args):
            try:
                yield from fn(*args)
            except DemoError as exc:
                gr.Warning(str(exc))
                yield tuple(gr.skip() for _ in range(wrapper.n_out))
            except Exception as exc:  # noqa: BLE001  (shown to the user, logged in full)
                log.exception("demo handler %s failed", fn.__name__)
                release_memory()
                oom = "out of memory" in str(exc).lower()
                gr.Warning("Out of memory. Click New conversation, and untick the baselines under Compare with."
                           if oom else f"Something went wrong ({type(exc).__name__}: {exc}). If it happens again, "
                           "start a new conversation.")
                yield tuple(gr.skip() for _ in range(wrapper.n_out))
        return wrapper

    def share_steps(session, image, meta, chat, cap, layer, style):
        """Share one picture: show it, then each cache's compression as it finishes."""
        session.set_cap(cap, compress=False)
        t0 = time.perf_counter()
        picture = session.feed_picture(image, meta)
        k = len(session.pictures)
        label = f" (sample {meta['index'] + 1})" if meta else ""
        chat = chat + [{"role": "user", "content": {"path": save(picture)}},
                       {"role": "assistant", "content": f"Got picture {k}{label}. Compressing in RAM…"}]
        yield session, chat, memory_html(session), times_html(session), *[gr.skip()] * (n_panel - 2)
        done = []
        for name, secs in session.compress_iter():
            done.append(f"{name} {secs:.1f} s")
            chat = chat[:-1] + [{"role": "assistant", "content": f"Got picture {k}{label}. Compressing in RAM: "
                                                                 + " · ".join(done) + " …"}]
            yield session, chat, memory_html(session), times_html(session), *[gr.skip()] * (n_panel - 2)
        held = f"{k} picture{'s' if k > 1 else ''}"
        chat = chat[:-1] + [{"role": "assistant", "content": f"Got picture {k}{label}: all {held} now within the "
                             f"cap, {cap_text(session)} ({time.perf_counter() - t0:.1f} s; " + " · ".join(done) + ")."}]
        yield session, chat, *panels(session, k - 1, layer, style)

    @guarded
    def on_share(image, cap, compare, session, chat, layer, style, request: gr.Request):
        if image is None:
            raise DemoError("Choose a picture first, or click a sample.")
        session = session or new_session(cap, compare, request)
        for out in share_steps(session, image, None, chat, cap, layer, style):
            yield *out, gr.update(value=None)
    on_share.n_out = 2 + n_panel + 1

    @guarded
    def on_sample(cap, compare, session, chat, layer, style, evt: gr.SelectData, request: gr.Request):
        row = samples[int(evt.index)]
        session = session or new_session(cap, compare, request)
        if any(m and m.get("index") == row["index"] for m in session.meta):
            raise DemoError(f"Sample {row['index'] + 1} is already shared.")
        with Image.open(row["path"]) as img:
            img.load()
            yield from share_steps(session, img.copy(), row, chat, cap, layer, style)
    on_sample.n_out = 2 + n_panel

    @guarded
    def on_all_samples(cap, compare, session, chat, layer, style, request: gr.Request):
        session = session or new_session(cap, compare, request)
        todo = [row for row in samples if not any(m and m.get("index") == row["index"] for m in session.meta)]
        if not todo:
            raise DemoError("Every sample is already shared." if samples else "No sample pictures found.")
        room = session.max_pictures - len(session.pictures)
        if room <= 0:
            raise DemoError(f"This demo holds at most {session.max_pictures} pictures. Start a new conversation.")
        for row in todo[:room]:
            with Image.open(row["path"]) as img:
                img.load()
                picture = img.copy()
            for out in share_steps(session, picture, row, chat, cap, layer, style):
                chat = out[1]
                yield out
    on_all_samples.n_out = 2 + n_panel

    @guarded
    def on_ask(question, short, cap, session, chat, which, layer, style):
        if session is None or not session.pictures:
            raise DemoError("Share a picture first.")
        prompt, cut = session.prompt_for(question, short)  # checks the question before anything changes
        session.set_cap(cap, compress=False)
        sample = match_sample(question, samples)
        shown = md_cell(question if not cut else question[:1000], 1000)
        chat = chat + [{"role": "user", "content": shown}]
        answers, mems = {}, cache_memory(session)
        chat_now = chat + [{"role": "assistant", "content": answer_markdown(answers, mems, sample, short, cut)}]
        yield session, chat_now, "", *[gr.skip()] * n_panel
        for name, answer in session.ask_iter(question, short):
            if not answers:  # any squeeze the cap owed has happened by now
                mems = cache_memory(session)
            answers[name] = answer
            chat_now = chat + [{"role": "assistant", "content": answer_markdown(answers, mems, sample, short, cut)}]
            yield session, chat_now, gr.skip(), *[gr.skip()] * n_panel
        yield session, chat_now, gr.skip(), *panels(session, which, layer, style)
    on_ask.n_out = 3 + n_panel

    @guarded
    def on_cap(cap, session, chat, which, layer, style):
        if session is None or not session.pictures:
            yield gr.skip(), session, chat, *panels(session)
            return
        old = session.cap
        try:
            session.set_cap(cap, compress=False)
        except DemoError as exc:  # refused: the control goes back to the cap in force
            gr.Warning(str(exc))
            yield fraction_label(old), *[gr.skip()] * (on_cap.n_out - 1)
            return
        if not session.pending:
            yield gr.skip(), session, chat, *panels(session, which, layer, style)
            return
        before = {name: session.memory(name).images for name in session.sides}
        done = []
        for name, secs in session.compress_iter():
            done.append(f"{name} {secs:.1f} s")
            yield gr.skip(), session, chat, memory_html(session), times_html(session), *[gr.skip()] * (n_panel - 2)
        n = len(session.pictures)
        held = f"the {n} pictures held" if n > 1 else "the picture held"
        if session.cap > old:
            what = f"{held} keep what they have (RAM only: nothing grows back); new pictures get the larger share."
        elif any(session.memory(name).images != b for name, b in before.items()):
            what = f"{held} were squeezed in RAM ({' · '.join(done)})."
        else:
            what = f"{held} already fit within it (nothing to squeeze)."
        chat = chat + [{"role": "assistant", "content": f"Cap moved from {fraction_label(old)} to "
                        f"{cap_text(session)}: {what}"}]
        yield gr.skip(), session, chat, *panels(session, which, layer, style)
    on_cap.n_out = 3 + n_panel

    @guarded
    def on_view(which, layer, style, session):
        yield maps(session, which, layer, style)
    on_view.n_out = 1 + len(SLOTS)

    def on_reset(session, request: gr.Request):
        drop(getattr(request, "session_hash", None) or "local")
        if session is not None:
            session.close()
        return None, [], None, "", *panels(None)

    def on_unload(request: gr.Request):  # the tab was closed or reloaded
        drop(getattr(request, "session_hash", None) or "local")

    def on_suggest(prompt):
        return gr.update(value=prompt) if prompt else gr.skip()

    gpu = {"concurrency_id": "gpu", "concurrency_limit": 1}
    with gr.Blocks(title="KTV demo", analytics_enabled=False) as app:
        session = gr.State(None, delete_callback=lambda s: s is not None and s.close())
        with gr.Row(equal_height=False):
            with gr.Column(scale=6):
                gr.Markdown("## KTV: chat about pictures under a memory cap\n"
                            "Every question is answered by the uncompressed cache and by each compressed one. The "
                            "compressed caches hold all pictures within the cap, in RAM only, before any question is "
                            "known.", elem_classes=["ktv-head"])
            with gr.Column(scale=0, min_width=210):
                reset = gr.Button("New conversation")
        if notice:
            gr.Markdown(f"**{notice}**", elem_classes=["ktv-notice"])
        with gr.Row(equal_height=False):
            with gr.Column(scale=1, min_width=250):
                picture = gr.Image(type="pil", image_mode=None, label="Your picture", sources=["upload", "clipboard"],
                                   height=120)
                share = gr.Button("Share picture", variant="primary")
                if samples:
                    gallery = gr.Gallery([(row["path"], f"{row['index'] + 1}") for row in samples],
                                         label="Samples: click to share", columns=4, allow_preview=False,
                                         object_fit="cover", buttons=[], elem_classes=["ktv-gallery"])
                    all_samples = gr.Button("Share all samples in order", size="md")
                cap = gr.Radio(list(CAP_CHOICES), value=default_cap, label="Picture memory cap",
                               info="Share of the uncompressed picture memory. Lowering it squeezes the pictures "
                                    "held; raising it applies to pictures shared afterwards (nothing grows back).",
                               elem_classes=["ktv-seg"])
                short = gr.Checkbox(True, label="Short answers (as in the benchmark)")
                with gr.Accordion("Compare with", open=False):
                    compare = gr.CheckboxGroup(BASELINES, value=BASELINES, show_label=False,
                                               info="Attention Matching: keep the most-attended entries, then the "
                                                    "same refit as KTV. H2O: keep the most-attended entries, no fit. "
                                                    "Same cap and storage. From the next new conversation.")
            with gr.Column(scale=2, min_width=360):
                chat = gr.Chatbot(show_label=False, height="60vh", min_height=300, max_height=720, buttons=[],
                                  group_consecutive_messages=False, elem_classes=["ktv-chat"])
                with gr.Row(equal_height=True):
                    question = gr.Textbox(show_label=False, placeholder="Ask about any picture you shared",
                                          max_lines=3, scale=5, container=False)
                    ask = gr.Button("Ask", variant="primary", scale=1, min_width=90)
                suggest = gr.Dropdown(choices=[], label="Questions (share a sample first)", interactive=True,
                                      allow_custom_value=True)
            with gr.Column(scale=2, min_width=340):
                memory = gr.HTML(memory_html(None))
                n_layers = adapter.num_layers
                with gr.Row(equal_height=True):
                    which = gr.Dropdown(choices=[], label="Picture", type="value", interactive=True, scale=1,
                                        min_width=120, allow_custom_value=True)
                    layer = gr.Slider(1, n_layers, value=n_layers * 2 // 3 + 1, step=1, label="Layer", scale=1,
                                      min_width=120)
                    style = gr.Radio(["Regions", "Mosaic"], value="Regions", label="Map style", scale=1,
                                     min_width=130, elem_classes=["ktv-seg"])
                map_images = []
                for pair in (SLOTS[:2], SLOTS[2:]):
                    with gr.Row(equal_height=True):
                        map_images += [gr.Image(label=slot, interactive=False, height=200, min_width=150,
                                                visible=slot in (UNCOMPRESSED, "KTV"), buttons=["fullscreen"],
                                                elem_classes=["ktv-map"])
                                       for slot in pair]
                gr.Markdown("Each region is one stored entry: the picture's 28-pixel patches it stands for. "
                            "Darkened patches were evicted.", elem_classes=["ktv-muted"])
                times = gr.HTML("")
        with gr.Accordion("Per-picture details", open=False):
            table = gr.HTML(table_html(None))
        with gr.Accordion("About this demo", open=False):
            gr.Markdown(
                "**KTV** compresses each picture's keys and values in the model's cache when the picture arrives, "
                "before any question is known. Per layer, it scores every entry by the attention it receives from "
                "question-blind reference queries (the picture's own queries and a bank of synthetic queries drawn "
                "from the model's weights), evicts the least-attended half of what must go, keeps the most-attended "
                "quarter of its share unmerged, and merges the rest by k-means on the keys. Keys are stored at 3 "
                "bits; a closed-form refit then re-solves every entry's attention weight and value so that attention "
                "over the entries matches attention over the picture for the reference queries; values are stored "
                "at 2 bits. Early layers keep fewer entries. It is the policy `ktv` of the experiments, "
                "run through the same code.\n\n"
                "**Attention Matching** keeps the most-attended entries (evicting the rest) and applies the same "
                "refit; **H2O** keeps the most-attended entries with no fit. Both use the same storage and shares.\n\n"
                "**The cap** is a share of what the pictures held take uncompressed (16-bit): 1/32 is the main cap "
                "of the experiments, 1/1 keeps everything. It covers the pictures; the conversation's text stays at "
                "16-bit in every cache. Memory is measured on the stored tensors of each packed cache: key and value "
                "codes, value scales, each entry's per-head weight and position, and each picture's key grid. All "
                "pictures get equal shares, and a picture's share only ever shrinks (RAM only: what was merged or "
                "evicted is gone): each new picture is compressed once, from its full cache, when it arrives; "
                "lowering the cap squeezes every picture held again; raising it only helps pictures yet to come.\n\n"
                "**The maps** show, for one layer, which of a picture's tokens (28-pixel patches) each stored entry "
                "stands for. Regions: the picture with each entry tinted its own color. Mosaic: each entry painted "
                "the average color of its tokens. A single-patch region is an entry kept unmerged; it is still "
                "stored at 3/2 bits with a refit weight and value (KTV, Attention Matching), not as the original "
                "token.\n\n"
                "**Compared with the experiments.** The experiments know a session's eight pictures in advance and "
                "fix the budget at the cap times all of them, so early pictures start larger and are squeezed again "
                "as later ones arrive. A live chat cannot know what comes next, so here the budget grows with the "
                "pictures held and each new picture is compressed once, to the cap. Each cache also keeps its own "
                "answers in its history, where the experiments feed the reference answers.")

        panel = [memory, times, table, which, *map_images, suggest]
        view_inputs = [which, layer, style]
        share.click(on_share, [picture, cap, compare, session, chat, layer, style],
                    [session, chat, *panel, picture], show_progress="minimal", **gpu)
        if samples:
            gallery.select(on_sample, [cap, compare, session, chat, layer, style], [session, chat, *panel],
                           show_progress="minimal", **gpu)
            all_samples.click(on_all_samples, [cap, compare, session, chat, layer, style], [session, chat, *panel],
                              show_progress="minimal", **gpu)
        for trigger in (ask.click, question.submit):
            trigger(on_ask, [question, short, cap, session, chat, *view_inputs], [session, chat, question, *panel],
                    show_progress="minimal", **gpu)
        cap.input(on_cap, [cap, session, chat, *view_inputs], [cap, session, chat, *panel],
                  trigger_mode="always_last", show_progress="minimal", **gpu)
        for control in (which.input, layer.release, style.input):
            control(on_view, [*view_inputs, session], [which, *map_images], trigger_mode="always_last",
                    show_progress="hidden", **gpu)
        reset.click(on_reset, [session], [session, chat, picture, question, *panel], **gpu)
        chat.clear(on_reset, [session], [session, chat, picture, question, *panel], **gpu)  # its trash icon
        app.unload(on_unload)
        suggest.input(on_suggest, [suggest], [question], show_progress="hidden")
    app.pictures_dir = pictures_dir  # the shared pictures shown in the chat (launch(allowed_paths=...))
    return app


def port_free(host: str, port: int) -> bool:
    """Whether ``port`` can be bound on ``host`` (checked before the model loads, not after)."""
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        try:
            sock.bind((host, port))
        except OSError:
            return False
    return True


def pick_port(host: str, port: int | None) -> int:
    """``port`` if given (exits clearly if it is taken), else the first free one from DEFAULT_PORT."""
    if port is not None:
        if not port_free(host, port):
            sys.exit(f"Port {port} is in use. Pick another with --port, e.g. ./demo.sh --port {port + 1}")
        return port
    for candidate in range(DEFAULT_PORT, DEFAULT_PORT + 50):
        if port_free(host, candidate):
            if candidate != DEFAULT_PORT:
                log.info("port %d is in use (another app holds it): using %d instead", DEFAULT_PORT, candidate)
            return candidate
    sys.exit(f"No free port in {DEFAULT_PORT}-{DEFAULT_PORT + 49}. Pick one with --port.")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tiny", action="store_true", help="a tiny random model on the CPU (answers are noise)")
    ap.add_argument("--cap", choices=CAP_CHOICES, default=DEFAULT_CAP,
                    help=f"the starting cap, a share of the pictures' 16-bit memory (default {DEFAULT_CAP})")
    ap.add_argument("--max-new-tokens", type=int, default=32, help="longest answer, in tokens (greedy decoding)")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else
                    "mps" if torch.backends.mps.is_available() else "cpu")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=None,
                    help=f"default: {DEFAULT_PORT}, or the next free port if another app holds it")
    ap.add_argument("--no-warmup", action="store_true", help="skip the warm-up run at startup")
    ap.add_argument("--no-browser", action="store_true", help="do not open the page in a browser when ready")
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    port = pick_port(args.host, args.port)  # before the model loads: a taken port should not cost the warm-up
    if not args.tiny:
        check_memory(args.device)
    log.info("building the tiny random model on the CPU" if args.tiny else
             f"loading {MODEL} on {args.device} (the first run downloads it: ~7.5 GB, progress bars below)")
    adapter = load(args.tiny, "cpu" if args.tiny else args.device)
    bank = QueryBank.synthetic(adapter, size=64 if args.tiny else 1024, seed=0, max_offset=256)
    max_new = min(args.max_new_tokens, 8) if args.tiny else args.max_new_tokens
    if not args.no_warmup:
        log.info("warming up (two drawn charts; about a minute on a Mac)")
        secs = warm_up(adapter, bank, check_cap(DEFAULT_CAP), max_new_tokens=4)
        log.info("warm-up done in %.1f s", secs)
    notice = ("Tiny random model on the CPU: its answers are noise. This mode only exercises the interface (memory, "
              "cap, kept entries); run without --tiny for the real model.") if args.tiny else ""
    app = build(adapter, bank, args.cap, max_new, load_samples(), notice)
    log.info("ready: opening http://%s:%d", args.host, port)
    app.queue(default_concurrency_limit=1).launch(server_name=args.host, server_port=port, css=CSS,
                                                  theme=gr.themes.Soft(), allowed_paths=[str(app.pictures_dir)],
                                                  show_error=True, inbrowser=not args.no_browser)


if __name__ == "__main__":
    main()
