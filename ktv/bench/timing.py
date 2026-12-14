"""Wall-clock timing of named stages, with device synchronization.

Code marks stages with ``with timing.stage("name"):``. Nothing is recorded (and nothing synchronizes) unless a
``Recorder`` is active (``with Recorder() as rec:``). Nested stages are recorded under dotted names
("compress.refine"). Each stage synchronizes the device on entry and exit so GPU work is attributed to the stage
that launched it.
"""

from __future__ import annotations

import contextlib
import time
from collections import defaultdict

import torch

_ACTIVE: Recorder | None = None


def synchronize() -> None:
    if torch.backends.mps.is_available():
        torch.mps.synchronize()
    if torch.cuda.is_available():
        torch.cuda.synchronize()


class Recorder:
    def __init__(self, sync: bool = True):
        self.sync = sync
        self.seconds: dict[str, float] = defaultdict(float)
        self.calls: dict[str, int] = defaultdict(int)
        self._stack: list[str] = []
        self._previous = None

    def __enter__(self) -> Recorder:
        global _ACTIVE
        self._previous, _ACTIVE = _ACTIVE, self
        return self

    def __exit__(self, *exc) -> None:
        global _ACTIVE
        _ACTIVE = self._previous

    def reset(self) -> None:
        self.seconds.clear()
        self.calls.clear()


@contextlib.contextmanager
def stage(name: str):
    rec = _ACTIVE
    if rec is None:
        yield
        return
    full = ".".join([*rec._stack, name])
    rec._stack.append(name)
    if rec.sync:
        synchronize()
    t0 = time.perf_counter()
    try:
        yield
    finally:
        if rec.sync:
            synchronize()
        rec.seconds[full] += time.perf_counter() - t0
        rec.calls[full] += 1
        rec._stack.pop()
