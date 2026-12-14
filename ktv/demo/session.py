"""Interactive sessions for the demo (``scripts/demo.py``): pictures arrive one at a time, an uncompressed cache and
one or more compressed ones hear the same conversation, and every question is answered by all of them.

Every compressed side runs the experiments' code path unchanged: a ``ktv.runtime.Runner`` over a packed
``KVCache``, a policy from the registry (``ktv.policies.make``, here with the read-only owner tracking of
``ktv.demo.tracking``) called through ``Policy.on_step`` with a ``StepContext``, the synthetic ``QueryBank`` and each
picture's own queries recorded at ingest, as ``ktv.eval.protocol.run_arm`` drives an arm. What differs from the
protocol is only what a live chat forces:

* **The budget.** The protocol knows a session's pictures in advance and fixes the image budget at ``cap`` x all of
  them. Here the next picture is unknown, so after each step the budget is, per picture held, the smaller of what it
  holds now and ``cap`` x its 16-bit size (``DemoSession.budget_bytes``). Under the policies' equal shares
  (water-filling, shares only shrink) a new picture is then compressed once, to ``cap``, and the pictures held keep
  theirs; lowering the cap squeezes every picture above it; raising it cannot regrow anything (only the compressed
  cache is kept: RAM only) and applies to pictures shared afterwards.
* **The history.** Each cache keeps its own answers (no teacher forcing), as a real chat would.

Memory is read from the cache: ``KVCache.tensor_bytes`` (the bytes of every tensor held, codes packed) for the
total, and the 16-bit text part subtracted for the pictures, as the experiments measure the cap.

Every input is checked before anything changes (``ktv.demo.inputs``). If a call fails part-way the session refuses
further calls (``broken``), since its caches may no longer hold the same conversation.
"""

from __future__ import annotations

import gc
import time
from collections.abc import Iterator
from dataclasses import dataclass, field

import torch
from PIL import Image

from ..cache import accounting
from ..compression.bank import QueryBank
from ..compression.refit import image_queries
from ..eval.session import ANSWER_SUFFIX
from ..policies.base import Policy, StepContext
from ..runtime import Conversation, Runner
from .inputs import (
    DemoError,
    check_cap,
    clean_question,
    clean_text,
    fraction_label,
    prepare_image,
    special_strings,
    synthetic_chart,
)
from .regions import region_map
from .tracking import tracked_policy

# The compressed caches a session can hold, by the name shown, with the registered policy each runs: the final
# method and the two baselines of docs/FINAL_METHOD.md, all in the same k3v2i storage and equal shares.
SIDES = {"KTV": "ktv", "Attention Matching": "attention_matching", "H2O": "h2o"}
UNCOMPRESSED = "Uncompressed"
MAX_PICTURES = 12  # the uncompressed cache holds every picture at 16-bit, so memory and answer time grow with each
CLOSED = "closed"  # DemoSession.broken once close() has freed its caches
PICTURE_REPLY = "Got it."  # the assistant's turn after each picture, as in the experiments


def release_memory() -> None:
    """Collect dropped caches and hand the allocator's cached blocks back to the device."""
    gc.collect()
    if torch.backends.mps.is_available():
        torch.mps.empty_cache()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def picture_text(t: int) -> str:
    """The user's words with picture ``t`` (0-based), as in the experiments' sessions."""
    return "Here is a picture." if t == 0 else "Here is another picture."


@dataclass
class Answer:
    text: str
    seconds: float  # from the question to the last answer token
    tokens: int


@dataclass
class Memory:
    """Bytes one cache holds, measured when asked."""

    cap: float  # the picture-memory cap
    images: float  # the pictures as stored (measured)
    images_16bit: float  # the same pictures uncompressed
    text: float  # the conversation's text (never compressed)
    shares: list[float] = field(default_factory=list)  # per picture: memory as a share of its 16-bit size
    entries: list[float] = field(default_factory=list)  # per picture: entries kept, as a share of its tokens


@dataclass
class _Cache:
    """One cache hearing the conversation."""

    runner: Runner
    conv: Conversation
    policy: Policy | None = None  # None: the uncompressed cache
    generator: torch.Generator | None = None
    own: list = field(default_factory=list)  # per picture: its own queries until its first compression, then None
    pending: bool = False  # holds pictures not yet within the current cap
    new_picture: int | None = None  # a picture shared since the last compression (the policy's step)
    last_compress_s: float = 0.0


class DemoSession:
    """One conversation, uncompressed and compressed by each of ``sides`` (names of ``SIDES``).

    ``adapter``: the model (``ktv.models.adapter_for``); ``bank``: the synthetic reference queries
    (``QueryBank.synthetic``); ``cap``: the picture-memory cap of every compressed side, as a fraction of what the
    pictures held take at 16-bit (``check_cap``). Not thread-safe: the app runs one call at a time."""

    def __init__(self, adapter, bank: QueryBank, cap, sides: tuple[str, ...] = ("KTV",), max_new_tokens: int = 32,
                 seed: int = 0, max_pictures: int = MAX_PICTURES):
        unknown = [name for name in sides if name not in SIDES]
        if unknown:
            raise ValueError(f"unknown caches {unknown}; choose from {list(SIDES)}")
        self.adapter, self.bank = adapter, bank
        self.processor = adapter.processor
        self.cap, self.max_new_tokens, self.max_pictures = check_cap(cap), max_new_tokens, max_pictures
        self.special = special_strings(self.processor.tokenizer)
        self.full = self._new_cache()
        self.sides: dict[str, _Cache] = {}
        for name in dict.fromkeys(sides):
            side = self._new_cache(tracked_policy(SIDES[name]), torch.Generator().manual_seed(seed))
            side.policy.start(side.runner)
            self.sides[name] = side
        self.pictures: list[Image.Image] = []
        self.meta: list = []  # per picture, whatever the caller attached (the app: its sample item, if any)
        self.broken: str | None = None
        self.last_answers: dict[str, Answer] = {}  # the last question's answers so far, by cache
        self._owed: tuple[str, list[str]] | None = None  # a question some caches have not heard (generator closed)
        self.num_layers = adapter.num_layers

    def _new_cache(self, policy: Policy | None = None, generator: torch.Generator | None = None) -> _Cache:
        return _Cache(Runner(self.adapter, packed=True), Conversation(self.processor, add_vision_id=False), policy,
                      generator)

    def close(self) -> None:
        """Drop every cache and hand the memory back to the device. The object then only says it is closed: the
        app's state can outlive the page (a reload keeps the old tab's state for a while), so caches are freed here,
        not whenever the object happens to be collected."""
        if self.broken == CLOSED:
            return
        self.broken = CLOSED
        self.full = None
        self.sides, self.pictures, self.meta, self.last_answers, self._owed = {}, [], [], {}, None
        release_memory()

    # ----- checks and bookkeeping

    def _check(self) -> None:
        if self.broken == CLOSED:
            raise DemoError("This conversation was closed to free memory (the page was reloaded or opened "
                            "elsewhere). Start a new conversation.")
        if self.broken:
            raise DemoError(f"This conversation stopped after an error ({self.broken}). Start a new conversation.")

    def _caches(self) -> list[tuple[str, _Cache]]:
        return [(UNCOMPRESSED, self.full), *self.sides.items()]

    def _settle(self) -> None:
        """Finish what a closed generator left: a question some caches have not answered, then any compression."""
        if self._owed is not None:
            prompt, names = self._owed
            self._owed = None
            for name, cache in self._caches():
                if name in names:
                    self._guard(self._answer, cache, prompt)
        for _ in self.compress_iter():
            pass

    def _guard(self, fn, *args):
        """``fn(*args)``; on failure the session is marked broken (its caches may disagree) and the error re-raised."""
        try:
            return fn(*args)
        except Exception as exc:
            self.broken = f"{type(exc).__name__}: {exc}"
            raise

    @property
    def pending(self) -> bool:
        return any(side.pending for side in self.sides.values())

    def sizes(self) -> list[int]:
        """Tokens of each picture held."""
        return [e - s for s, e in self.full.runner.image_spans]

    @property
    def bytes_per_token(self) -> float:
        """One token's keys and values at 16-bit, over every layer."""
        a = self.adapter
        return a.num_layers * accounting.dense_entry_bits(a.num_kv_heads, a.head_dim) / 8

    def picture_tokens(self, picture: Image.Image) -> int:
        """The tokens the model makes of a (prepared) picture."""
        return self.adapter.image_tokens(picture)

    def min_cap(self, sizes: list[int] | None = None) -> float:
        """The smallest cap at which pictures of ``sizes`` tokens (default: those held) keep one entry in every
        layer. Below it the equal-share policies evict a picture outright, which the demo refuses instead. The
        smallest picture decides (every picture gets at least the cap, or keeps the share it had)."""
        sizes = self.sizes() if sizes is None else list(sizes)
        if not sizes or not self.sides:
            return 0.0
        one = max(side.policy.cost(side.runner.cache)(1) for side in self.sides.values())  # one entry, metadata incl.
        return one / min(sizes) * (1 + 1e-6)

    def _check_room(self, cap: float, sizes: list[int], what: str) -> None:
        need = self.min_cap(sizes)
        if cap < need:
            raise DemoError(f"{what}: at a cap of {fraction_label(cap)}, a picture of {min(sizes)} tokens would have "
                            f"no room for even one entry in some layer. It needs a cap of at least "
                            f"{fraction_label(need, at_least=True)}.")

    # ----- pictures and the cap

    def feed_picture(self, image, meta=None) -> Image.Image:
        """Share a picture with every cache (checked and prepared first, ``prepare_image``), without compressing;
        ``compress_iter`` or ``compress`` then brings the compressed sides within the cap. Returns the picture as
        the model sees it."""
        self._check()
        self._settle()
        if len(self.pictures) >= self.max_pictures:
            raise DemoError(f"This demo holds at most {self.max_pictures} pictures. Start a new conversation for more.")
        picture = prepare_image(image)
        self._check_room(self.cap, [*self.sizes(), self.picture_tokens(picture)], "Pick a larger cap to share this "
                         "picture")
        t = len(self.pictures)
        self._guard(self._feed_all, picture, t)
        self.pictures.append(picture)
        self.meta.append(meta)
        return picture

    def _feed_all(self, picture: Image.Image, t: int) -> None:
        _feed_picture(self.full, picture, t, record_queries=False)
        for side in self.sides.values():
            side.own.append(_feed_picture(side, picture, t, record_queries=side.policy.needs_own_queries))
            side.pending, side.new_picture = True, t

    def budget_bytes(self, side: _Cache) -> float:
        """``side``'s picture budget: per picture, the smaller of what it holds now and the cap (a picture not yet
        compressed holds all of itself). See the module docstring for why this is not the protocol's fixed
        budget."""
        cache = side.runner.cache
        return sum(min(cache.image_bytes([k]), self.cap * n * self.bytes_per_token)
                   for k, n in enumerate(self.sizes()))

    def compress_iter(self) -> Iterator[tuple[str, float]]:
        """Bring each compressed side within the cap, yielding (side, seconds) as each finishes."""
        self._check()
        for name, side in self.sides.items():
            if not side.pending:
                continue
            t0 = time.perf_counter()
            self._guard(self._compress, side)
            side.pending = False
            side.last_compress_s = time.perf_counter() - t0
            yield name, side.last_compress_s

    def compress(self) -> dict[str, float]:
        return dict(self.compress_iter())

    def _compress(self, side: _Cache) -> None:
        ctx = StepContext(side.runner, side.new_picture, self.budget_bytes(side), side.generator, side.own, self.bank,
                          cap=self.cap)
        side.policy.on_step(ctx)
        side.new_picture = None

    def add_picture(self, image, meta=None) -> Image.Image:
        """Share a picture with every cache, then bring each compressed side within the cap."""
        picture = self.feed_picture(image, meta)
        self.compress()
        return picture

    def set_cap(self, cap, compress: bool = True) -> None:
        """A new cap (``check_cap``). A lower one squeezes the pictures held (RAM only: nothing grows back); a higher
        one applies to pictures shared afterwards. With ``compress=False`` the squeeze waits for ``compress_iter``,
        ``compress`` or the next call that needs it."""
        self._check()
        cap = check_cap(cap)
        self._settle()
        if self.pictures:
            self._check_room(cap, self.sizes(), "Cap not changed")
        if cap != self.cap:
            self.cap = cap
            for side in self.sides.values():
                side.pending = bool(self.pictures)
        if compress:
            self.compress()

    # ----- questions

    @torch.inference_mode()
    def _answer(self, cache: _Cache, prompt: str) -> Answer:
        """Greedy answer from one cache. The generated tokens are rolled back and the answer fed again as the chat
        template renders it: the model's own tokenization of its answer need not be the canonical one, and the
        runner only extends a conversation whose fed tokens are unchanged."""
        runner, conv = cache.runner, cache.conv
        t0 = time.perf_counter()
        conv.user(prompt)
        runner.feed(conv, add_generation_prompt=True)
        ckpt = runner.checkpoint()
        tokens = runner.generate(self.max_new_tokens)
        text = clean_text(self.processor.tokenizer.decode(tokens, skip_special_tokens=True), self.special)
        seconds = time.perf_counter() - t0
        runner.restore(ckpt)
        conv.assistant(text)
        runner.feed(conv, add_generation_prompt=False)
        return Answer(text, seconds, len(tokens))

    def prompt_for(self, question, short: bool = True) -> tuple[str, bool]:
        """What the caches hear for ``question`` (``clean_question``; short answers: the benchmark's
        ``ANSWER_SUFFIX``), and whether the question was cut."""
        text, cut = clean_question(question, self.special)
        return text + (ANSWER_SUFFIX if short else ""), cut

    def ask_iter(self, question, short: bool = True) -> Iterator[tuple[str, Answer]]:
        """Every cache answers ``question``, the uncompressed one first, yielding (cache, answer) as each finishes.
        If the generator is closed early, the other caches answer before the session's next step, so every history
        keeps the same turns."""
        self._check()
        if not self.pictures:
            raise DemoError("Share a picture first.")
        prompt, _ = self.prompt_for(question, short)
        self._settle()
        caches = self._caches()
        self.last_answers = {}
        done = 0
        try:
            for name, cache in caches:
                answer = self._guard(self._answer, cache, prompt)
                done += 1
                self.last_answers[name] = answer
                yield name, answer
        except GeneratorExit:
            if done < len(caches):
                self._owed = (prompt, [name for name, _ in caches[done:]])
            raise

    def ask(self, question, short: bool = True) -> dict[str, Answer]:
        return dict(self.ask_iter(question, short))

    # ----- what is held

    def memory(self, side: str = "KTV") -> Memory:
        """What ``side`` holds now, measured on its cache."""
        cache = self.sides[side].runner.cache
        sizes = self.sizes()
        if not sizes:
            return Memory(0.0, 0.0, 0.0, 0.0)
        images_16bit = sum(sizes) * self.bytes_per_token
        text_charged = cache.total_bytes() - cache.image_bytes()  # text is dense, charged at 16 bits
        dense = next((lay.dense_k for lay in cache.layers if lay.dense_k is not None), None)
        stored = cache.dtype if dense is None else dense.dtype  # ... and stored as the dense keys are (the tiny
        text = text_charged * torch.finfo(stored).bits / 16  # model's first parameter is fp32, its cache bf16)
        segs = [cache.segment_of_image(k) for k in range(len(sizes))]
        shares = [cache.image_bytes([k]) / (n * self.bytes_per_token) for k, n in enumerate(sizes)]
        entries = [sum(cache.entries(layer, seg) for layer in range(cache.num_layers)) / (cache.num_layers * n)
                   for seg, n in zip(segs, sizes)]
        return Memory(self.cap * images_16bit, cache.tensor_bytes() - text, images_16bit, text, shares, entries)

    def _picture_index(self, picture) -> int:
        try:
            k = int(picture)
        except (TypeError, ValueError) as exc:
            raise DemoError(f"No picture {picture!r}.") from exc
        if not 0 <= k < len(self.pictures):
            raise DemoError(f"No picture {k + 1}: {len(self.pictures)} shared.")
        return k

    def layer_index(self, layer) -> int:
        """``layer`` (0-based) clamped to the model's layers; None: two thirds of the way up."""
        if layer is None:
            return self.num_layers * 2 // 3
        try:
            layer = int(layer)
        except (TypeError, ValueError) as exc:
            raise DemoError(f"No layer {layer!r}.") from exc
        return min(max(layer, 0), self.num_layers - 1)

    def owners(self, picture, side: str | None, layer=None) -> torch.Tensor:
        """[tokens] the slot of the entry standing for each token of ``picture`` in ``layer`` of ``side`` (None: the
        uncompressed cache), -1 where evicted."""
        k, layer = self._picture_index(picture), self.layer_index(layer)
        if side is None or side == UNCOMPRESSED:
            return torch.arange(*self.full.runner.image_spans[k])
        cache = self.sides[side]
        if cache.pending:
            self._settle()
        tracked = cache.policy.owners.get(k)
        return torch.arange(*cache.runner.image_spans[k]) if tracked is None else tracked[layer]

    def entries(self, picture, side: str | None, layer=None) -> tuple[int, int]:
        """(entries ``side`` holds of ``picture`` in ``layer``, the picture's tokens)."""
        owner = self.owners(picture, side, layer)
        return int(torch.unique(owner[owner >= 0]).numel()), len(owner)

    def region_map(self, picture, side: str | None = None, layer=None, style: str = "regions",
                   width: int = 448) -> Image.Image:
        """What ``side`` (None: the uncompressed cache) holds of ``picture`` in ``layer`` (default: two thirds of the
        way up), drawn by ``ktv.demo.regions.region_map``."""
        k = self._picture_index(picture)
        owner = self.owners(k, side, layer)
        plain = side is None or side == UNCOMPRESSED
        return region_map(self.pictures[k], self.full.runner.image_grids[k], owner, style, width, plain=plain)


def _feed_picture(cache: _Cache, picture: Image.Image, t: int, record_queries: bool) -> dict | None:
    """One picture turn ("Here is a picture." / "Got it."), as ``ktv.eval.protocol`` feeds it. Returns the picture's
    own queries at ingest ({layer: [H_q, n, d]}) when ``record_queries``."""
    runner, conv = cache.runner, cache.conv
    conv.user(picture_text(t), images=[picture])
    first = runner.ids.shape[1]
    if record_queries:
        runner.cache.query_log = []
    try:
        runner.feed(conv, add_generation_prompt=True)
        own = image_queries(runner.cache.query_log, runner.image_spans[t], first) if record_queries else None
    finally:
        runner.cache.query_log = None
    conv.assistant(PICTURE_REPLY)
    runner.feed(conv, add_generation_prompt=False)
    return own


def warm_up(adapter, bank: QueryBank, cap=1 / 32, sides: tuple[str, ...] = tuple(SIDES),
            max_new_tokens: int = 8) -> float:
    """Run every step of a session once (two drawn charts compressed at twice ``cap``, squeezed to ``cap``, then one
    short question), so the first real picture does not pay for kernel compilation. Returns the seconds taken."""
    t0 = time.perf_counter()
    cap = check_cap(cap)
    session = DemoSession(adapter, bank, min(1.0, 2 * cap), sides=sides, max_new_tokens=max_new_tokens)
    for i in range(2):
        session.add_picture(synthetic_chart(i))
    session.set_cap(cap)  # the re-compression of what is held, as when the cap is lowered
    session.ask("Which bar is the tallest?")
    session.close()
    return time.perf_counter() - t0
