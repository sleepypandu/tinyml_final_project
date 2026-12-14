"""Run one session under every arm (policy x cap), with the uncompressed and no-image references.

Protocol. Pictures arrive one per turn ("Here is a picture." / "Got it."). The session's ``plan`` says which
questions are asked after each step (step t < n: right after picture t; step n: after the last). Questions are
answered greedily (scored), the cache is rolled back, and the reference answer is fed (teacher forcing), so every
policy sees the same text history.

* ``full``: the uncompressed cache. Its snapshot after every picture is every arm's starting point (an arm starts
  at the first step where its cap binds; earlier questions reuse the ``full`` answers).
* ``no_image``: at each question step, the same history with every image removed from the cache.
* arms: after every step the arm's policy brings the image KV within ``cap`` x (the session's images at 16-bit),
  measured on the cache; then that step's questions are asked.

Besides the answer's score, every question records the teacher-forced NLL of the reference answer and the KL from
the uncompressed cache along it (``kl``: mean per token of KL(full || this cache), from ``full``'s top-``TEACHER_TOPK``
log-probabilities plus one bucket for the rest of the vocabulary: a lower bound on the exact KL, tight when the
top-k hold nearly all of ``full``'s mass). ``max_new_tokens=0`` skips generation (NLL and KL only).
"""

from __future__ import annotations

import contextlib
import dataclasses
import zlib
from dataclasses import dataclass

import torch

from ..bench import memory, timing
from ..cache import accounting
from ..compression.refit import image_queries
from ..policies.base import Policy, StepContext
from ..runtime import Conversation, Runner
from ..runtime.env import release_memory
from .metrics import score_answer
from .session import Session, question_text

TEACHER_TOPK = 64


@dataclass
class Arm:
    policy: Policy
    cap: float  # fraction of the session's images' 16-bit KV

    @property
    def name(self) -> str:
        return f"{self.policy.name}@{100 * self.cap:g}"


@dataclass
class QuestionResult:
    session_id: str
    policy: str
    source: str
    item_id: str
    picture: int  # 1-based index of the (first) image asked about
    images_after: int  # images in the session after it (0 = the last one)
    ask_index: int  # position in the question order
    pred: str
    score: float  # the dataset's metric (ChartQA relaxed accuracy, VQA accuracy; -1 without generation)
    nll: float  # mean NLL (nats/token) of the reference answer
    kv_bytes: float  # bytes the cache holds when the question is asked
    full_kv_bytes: float  # the same tokens at 16-bit with nothing removed
    image_bytes: float = 0.0  # of which image entries
    cap_peak: float = -1.0  # max image memory / cap over all steps of the session (-1: full and no_image)
    config: str = ""  # storage and % of entries kept per image when asked (e.g. "k3v2i_3")
    asked_after: int = -1  # images shown when the question was asked
    ttft: float = -1.0  # seconds from question to first answer token (prefill), when timing
    tpot: float = -1.0  # seconds per further answer token, when timing
    kl: float = -1.0  # mean per-token KL(full || this cache) along the reference answer (0 for full; -1: not scored)
    answer_tokens: int = 0  # reference answer tokens scored by nll and kl
    budget_frac: float = -1.0  # the arm's cap (fraction of the session's 16-bit image KV; -1: references)


@dataclass
class StepRecord:
    """One step of one arm: memory and time (``steps.jsonl``)."""

    session_id: str
    policy: str
    step: int  # pictures shown (n + 1: question phase marker is n)
    budget_bytes: float
    image_bytes: float
    kv_bytes: float
    tensor_bytes: int  # bytes of every tensor the cache holds (measured)
    full_kv_bytes: float
    device_bytes: int  # allocator: memory in use on the device after the step
    seconds: dict  # stage -> seconds within this step (compress.merge / compress.quantize_refit.refit / ...)
    flops: dict  # stage -> FLOPs (when counting)


def token_bytes(cache) -> float:
    """Bytes of one token's K/V over all layers at 16 bits."""
    return cache.num_layers * accounting.dense_entry_bits(cache.n_kv, cache.head_dim) / 8


def _feed_image(runner: Runner, conv: Conversation, session: Session, t: int, log_queries: bool, *,
                template: dict | None = None):
    """One picture turn. Return image queries when requested and fill ``template`` with the trailing chat probes."""
    conv.user(session.picture_text(t), images=[session.pictures[t].image()])
    first = runner.ids.shape[1]
    if log_queries or template is not None:
        runner.cache.query_log = []
    try:
        with timing.stage("image"):
            runner.feed(conv, add_generation_prompt=True)
        own = image_queries(runner.cache.query_log, runner.image_spans[t], first) if log_queries else None
        if template is not None:
            tokens = runner.processor.tokenizer.encode("<|im_end|>\n<|im_start|>assistant\n", add_special_tokens=False)
            end = runner.ids.shape[1]
            start = end - len(tokens)
            if not tokens or start < first or runner.ids[0, start:end].tolist() != tokens:
                raise ValueError("StreamMem probes require the Qwen assistant chat-template suffix")
            template.update(image_queries(runner.cache.query_log, (start, end), first))
    finally:
        runner.cache.query_log = None
    conv.assistant("Got it.")
    runner.feed(conv, add_generation_prompt=False)
    return own


def _answer_logits(prev_logits, chunk_logits, targets, stop_id: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Logits [n, vocab] predicting each answer token, and the n targets, through the first stop token (skips the
    template's trailing newline)."""
    n = len(targets)
    hits = (targets == stop_id).nonzero()
    if len(hits):
        n = int(hits[0]) + 1
    return torch.cat([prev_logits, chunk_logits[0, : n - 1]], dim=0), targets[:n]


def _answer_nll(prev_logits, chunk_logits, targets, stop_id: int) -> float:
    """Mean NLL of ``targets`` through the first stop token (skips the template's trailing newline)."""
    return score_reference(*_answer_logits(prev_logits, chunk_logits, targets, stop_id))[0]


def score_reference(logits: torch.Tensor, targets: torch.Tensor, teacher=None, record: bool = False,
                    rows_per_chunk: int = 128):
    """(mean NLL, mean KL or -1, top-k teacher or None) of a teacher-forced answer, in row chunks so a long answer
    (MMDU: hundreds of tokens) never holds a float32 [n, vocab] log-softmax at once. ``record``: return this cache's
    top-k as the teacher (KL 0); else with ``teacher`` given, the KL against it."""
    n = len(targets)
    nll, kl, vals, idx = 0.0, 0.0, [], []
    targets = targets.to(logits.device)
    for a in range(0, n, rows_per_chunk):
        logp = torch.log_softmax(logits[a: a + rows_per_chunk].float(), dim=-1)
        rows = torch.arange(len(logp), device=logp.device)
        nll += float(-logp[rows, targets[a: a + rows_per_chunk]].sum())
        if record:
            v, i = teacher_topk(logp)
            vals.append(v)
            idx.append(i)
        elif teacher is not None:
            kl += kl_from_teacher((teacher[0][a: a + rows_per_chunk], teacher[1][a: a + rows_per_chunk]), logp) * len(logp)
        del logp
    if record:
        return nll / n, 0.0, (torch.cat(vals), torch.cat(idx))
    return nll / n, (kl / n if teacher is not None else -1.0), None


def teacher_topk(logp: torch.Tensor, k: int = TEACHER_TOPK) -> tuple[torch.Tensor, torch.Tensor]:
    """The uncompressed cache's top-``k`` log-probabilities and token ids per answer position (kept on the CPU)."""
    vals, idx = logp.topk(min(k, logp.shape[-1]), dim=-1)
    return vals.cpu(), idx.cpu()


def kl_from_teacher(teacher: tuple[torch.Tensor, torch.Tensor], logp: torch.Tensor) -> float:
    """Mean over positions of KL(teacher || logp) on the teacher's top-k tokens plus one bucket for every other token.
    By the data-processing inequality this is at most the exact KL; it is exact when the teacher's tail is empty."""
    vals, idx = teacher
    n = min(len(vals), len(logp))
    p = vals[:n].to(logp.device).float()
    q = logp[:n].gather(-1, idx[:n].to(logp.device))
    p_tail = (1 - p.exp().sum(-1)).clamp_min(1e-12)
    q_tail = (1 - q.exp().sum(-1)).clamp_min(1e-12)
    kl = (p.exp() * (p - q)).sum(-1) + p_tail * (p_tail.log() - q_tail.log())
    return float(kl.clamp_min(0).mean())


def ask_questions(runner: Runner, conv: Conversation, session: Session, policy: str, max_new_tokens: int,
                  questions: list[int], ask_offset: int, asked_after: int,
                  rec: timing.Recorder | None = None, teacher: dict | None = None,
                  record_teacher: bool = False) -> list[QuestionResult]:
    """Ask ``questions`` (indices into ``session.questions``) in order: greedy answer (scored), roll back, feed the
    reference. ``teacher`` ({question index: top-k log-probs}): with ``record_teacher`` (the uncompressed cache) each
    reference's top-k is stored there; otherwise each question with an entry gets its KL against it."""
    tokenizer = runner.processor.tokenizer
    stop_id = runner.adapter.stop_token_id
    cache = runner.cache
    kv, full, img = cache.total_bytes(), cache.full_bytes(), cache.image_bytes()
    n_images = len(session.pictures)
    results = []
    for i, qi in enumerate(questions):
        q = session.questions[qi]
        conv.user(question_text(q))
        t0 = dict(rec.seconds) if rec else None
        runner.feed(conv, add_generation_prompt=True)
        tokens, ttft, tpot = [], -1.0, -1.0
        if max_new_tokens > 0:
            ckpt = runner.checkpoint()
            tokens = runner.generate(max_new_tokens)
            if rec:
                ttft = rec.seconds.get("prefill", 0) - t0.get("prefill", 0)
                dt = rec.seconds.get("decode", 0) - t0.get("decode", 0)
                tpot = dt / max(1, len(tokens) - 1) if len(tokens) > 1 else -1.0
            runner.restore(ckpt)
        pred = tokenizer.decode(tokens, skip_special_tokens=True).strip()
        prev_logits, n_before = runner.last_logits, runner.ids.shape[1]
        conv.assistant(q.reference)
        chunk = runner.feed(conv, add_generation_prompt=False)
        logits, targets = _answer_logits(prev_logits, chunk, runner.ids[0, n_before:], stop_id)
        record = teacher is not None and record_teacher
        nll, kl, top = score_reference(logits, targets, None if teacher is None else teacher.get(qi), record)
        if record:
            teacher[qi] = top
        del logits, chunk
        s = score_answer(q.source, pred, q.answers) if max_new_tokens > 0 else -1.0
        k = q.about[0] if q.about else -1
        results.append(QuestionResult(session.session_id, policy, q.source, q.item_id, k + 1, n_images - 1 - k,
                                      ask_offset + i, pred, s, nll, kv, full, img, asked_after=asked_after,
                                      ttft=ttft, tpot=tpot, kl=kl,
                                      answer_tokens=len(targets)))
    return results


def _ask_masked(runner, conv, session, questions, max_new_tokens, ask_offset, asked_after, rec=None, teacher=None):
    """The no-image control at one step: the same history with every image entry removed."""
    r, c = runner.fork(), conv.copy()
    for seg in r.cache.image_segments():
        r.cache.drop(seg)
    return ask_questions(r, c, session, "no_image", max_new_tokens, questions, ask_offset, asked_after, rec, teacher)


def _first_binding_step(cap: float, sizes: list[int], total: float) -> int:
    """The first picture after which the cap is smaller than the images shown so far."""
    return next((t for t in range(len(sizes)) if cap * total < sum(sizes[: t + 1])), len(sizes) - 1)


def run_session(adapter, session: Session, arms: list[Arm], bank=None, max_new_tokens: int = 16,
                packed: bool = True, timed: bool = False, count_flops: bool = False):
    """Every arm on one session, plus ``full`` and ``no_image``. Returns (question rows, step records)."""
    rec = timing.Recorder() if timed else None
    with rec if rec else contextlib.nullcontext():
        return _run(adapter, session, arms, bank, max_new_tokens, packed, rec, count_flops)


def _run(adapter, session, arms, bank, max_new_tokens, packed, rec, count_flops):
    n_images = len(session.pictures)
    plan = session.plan
    log_own = any(arm.policy.needs_own_queries for arm in arms)
    templates = [{} for _ in range(n_images)] if any(arm.policy.needs_template_queries for arm in arms) else None
    runner = Runner(adapter, packed=packed)
    conv = Conversation(adapter.processor, add_vision_id=False)
    own, prefixes, results, full_by_step, asked, teacher = [], [], [], {}, 0, {}
    for t in range(n_images):
        own.append(_feed_image(runner, conv, session, t, log_own, template=templates[t] if templates else None))
        prefixes.append((runner.fork(), conv.copy()))
        before = (runner.fork(), conv.copy()) if plan[t] else None
        full_by_step[t] = ask_questions(runner, conv, session, "full", max_new_tokens, plan[t], asked, t + 1, rec,
                                        teacher, record_teacher=True)
        if before is not None:
            results += _ask_masked(*before, session, plan[t], max_new_tokens, asked, t + 1, teacher=teacher)
        results += full_by_step[t]
        asked += len(plan[t])
    sizes = [e - s for s, e in runner.image_spans]
    before = (runner.fork(), conv.copy())
    last = ask_questions(runner, conv, session, "full", max_new_tokens, plan[n_images], asked, n_images, rec,
                         teacher, record_teacher=True)
    if plan[n_images]:
        results += _ask_masked(*before, session, plan[n_images], max_new_tokens, asked, n_images, teacher=teacher)
    results += last
    full_by_step[n_images] = last
    del before, runner
    steps = []
    total = sum(sizes)
    # keep only the snapshots some arm starts from (each one holds its own dense K/V)
    starts = {_first_binding_step(arm.cap, sizes, total) for arm in arms if arm.cap < 1}
    prefixes = [p if t in starts else None for t, p in enumerate(prefixes)]
    release_memory()
    for arm in arms:
        if arm.cap >= 1:  # the cap holds every image at 16-bit: nothing to compress
            results += [dataclasses.replace(r, policy=arm.name, config="uncompressed", cap_peak=0.0,
                                            budget_frac=arm.cap) for t in range(n_images + 1) for r in full_by_step[t]]
            continue
        rows, st = run_arm(adapter, session, arm, prefixes, sizes, total, bank, plan, full_by_step, own,
                           max_new_tokens, rec, count_flops, teacher, templates)
        results += rows
        steps += st
        release_memory()
    return results, steps


def run_arm(adapter, session, arm: Arm, prefixes, sizes, total, bank, plan, full_by_step, own, max_new_tokens,
            rec=None, count_flops=False, teacher=None, templates=None):
    """Follow one arm through the session (see the module docstring). It starts from ``full``'s snapshot after the
    first picture where its cap binds; earlier questions reuse ``full``'s answers."""
    from ..bench import flops as flop_count

    n_images = len(sizes)
    policy = arm.policy
    own = list(own)  # this arm's copy: entries are dropped once used
    start = _first_binding_step(arm.cap, sizes, total)
    runner, conv = prefixes[start][0].fork(), prefixes[start][1].copy()
    gen = torch.Generator().manual_seed(zlib.crc32(session.session_id.encode()))
    policy.start(runner)
    cap_peak, results, asked, steps = 0.0, [], 0, []
    for t in range(start):  # before the first binding step the cache is uncompressed: same answers as "full"
        for r in full_by_step[t]:
            results.append(dataclasses.replace(r, policy=arm.name, config="uncompressed"))
        asked += len(plan[t])
    template = templates[start] if policy.needs_template_queries else None
    for t in [*range(start, n_images), None]:
        before_s = dict(rec.seconds) if rec else {}
        if t is not None and t > start:
            template = {} if policy.needs_template_queries else None
            own[t] = _feed_image(runner, conv, session, t, policy.needs_own_queries, template=template)
        budget = arm.cap * total * token_bytes(runner.cache)
        ctx = StepContext(runner, t, budget, gen, own, bank, cap=arm.cap, session_id=session.session_id,
                          template=template)
        counter = flop_count.Counter() if count_flops else None
        with timing.stage("compress"), (counter if counter else contextlib.nullcontext()):
            policy.on_step(ctx)
        cache = runner.cache
        cap_peak = max(cap_peak, cache.image_bytes() / budget)
        step = n_images if t is None else t
        seconds = {k: v - before_s.get(k, 0.0) for k, v in rec.seconds.items()} if rec else {}
        steps.append(StepRecord(session.session_id, arm.name, step, budget, cache.image_bytes(), cache.total_bytes(),
                                cache.tensor_bytes(), cache.full_bytes(), memory.device_bytes(),
                                {k: v for k, v in seconds.items() if v}, counter.by_stage() if counter else {}))
        res = ask_questions(runner, conv, session, arm.name, max_new_tokens, plan[step], asked,
                            min(step + 1, n_images), rec, teacher)
        config = " ".join(policy.labels(runner))
        for r in res:
            r.config = config
        results += res
        asked += len(plan[step])
    for r in results:
        r.cap_peak = cap_peak
        r.budget_frac = arm.cap
    return results, steps
