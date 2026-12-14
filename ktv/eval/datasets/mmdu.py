"""MMDU (Liu et al., NeurIPS 2024 Datasets & Benchmarks): the ``mmdu`` suite.

110 multi-turn, multi-image dialogues (1,645 questions; 2-20 images, about 15 turns each), the benchmark that recent
multimodal KV-cache papers report multi-turn results on. Images arrive across the dialogue: a user turn introduces
new pictures as "Image4: <ImageHere>." and later turns ask about them by label ("... in Image3"). Answers are long
free-form assistant turns.

How a dialogue becomes a ``Session`` (the shared online protocol, question-blind):

* Every picture is its own turn, "This is Image{k}." (k counts on across the dialogue, as MMDU's labels do), answered
  "Got it.", so the cache can be compressed before the question that introduced it is seen.
* Each user turn's question is then asked with its image placeholders removed, exactly as written otherwise (no
  short-answer suffix). Questions go at the step after the last picture their turn introduced, in dialogue order;
  turns after the last picture's turn go to the final step (after one more compression).
* History is teacher-forced: after scoring, the dialogue's own assistant turn is fed, so every arm sees the same text.
* ``about``: the pictures the question names ("Image3"), else the ones its turn introduced, else none.

Scoring is judge-free. MMDU's own scorer is a GPT-4o judge against the reference turn; here the primary measures are
the teacher-forced NLL of the reference turn and the KL from the uncompressed cache along it (``protocol``), and the
generated answer gets ROUGE-L F1 against the reference (``metrics.rouge_l``), plus agreement with ``full``'s
generation in ``scripts/analyze.py``. Generations are kept in the result rows, so the GPT-4o judge can be run later.

Splits (``splits/mmdu.json``, by dialogue id): the benchmark's 110 dialogues are assigned by a salted hash of
their id, yielding 14 validation and 96 test dialogues. Tune on validation and report test.

Data (``data/mmdu``): ``benchmark.json`` and ``mmdu_pics.zip`` from the Hugging Face dataset ``laolao77/MMDU``
(the zip may also be extracted to ``data/mmdu/mmdu_pics/``)::

    uv run hf download --repo-type dataset laolao77/MMDU benchmark.json mmdu_pics.zip --local-dir data/mmdu
"""

from __future__ import annotations

import functools
import json
import random
import re
import zipfile
from pathlib import Path

from ..session import Picture, Question, Session
from ..splits import allowed_keys, assign

ROOT = Path("data/mmdu")
PLACEHOLDER = "<ImageHere>"
_LABELLED = re.compile(r"\s*(?:Image\s*\d+\s*:\s*)?<ImageHere>\s*[.,;:]?")
_MENTION = re.compile(r"\bImage\s*(\d+)\b", re.IGNORECASE)


@functools.lru_cache(maxsize=None)
def records(root: str | None = None) -> tuple:
    path = Path(root or ROOT) / "benchmark.json"
    if not path.exists():
        raise FileNotFoundError(f"{path} missing: download laolao77/MMDU's benchmark.json and mmdu_pics.zip into "
                                f"{path.parent} (see ktv/eval/datasets/mmdu.py)")
    data = json.loads(path.read_text())
    return tuple(data if isinstance(data, list) else data["data"])


def dialogue_id(rec: dict) -> str:
    return str(rec["id"])


def make_splits(ids=range(110), val_fraction: float = 0.15, seed: int = 0) -> dict[str, list[str]]:
    """val / test by dialogue id (MMDU has no training dialogues; ``splits.assign`` hashes each id)."""
    return assign([str(i) for i in ids], (0.0, val_fraction, 1 - val_fraction), seed)


class _Images:
    """Reads ``/mmdu_pics/<name>`` from ``mmdu_pics/`` or from ``mmdu_pics.zip`` (any folder inside it)."""

    def __init__(self, root: Path):
        self.dir = root / "mmdu_pics"
        self.zip_path = root / "mmdu_pics.zip"
        self._zip, self._names = None, None

    def read(self, path: str) -> bytes:
        name = Path(path).name
        if (self.dir / name).exists():
            return (self.dir / name).read_bytes()
        if self._zip is None:
            if not self.zip_path.exists():
                raise FileNotFoundError(f"{self.dir} or {self.zip_path} missing (see ktv/eval/datasets/mmdu.py)")
            self._zip = zipfile.ZipFile(self.zip_path)
            self._names = {Path(n).name: n for n in self._zip.namelist() if not n.endswith("/")}
        if name not in self._names:
            raise FileNotFoundError(f"{name} not in {self.zip_path}")
        return self._zip.read(self._names[name])


def _turns(rec: dict) -> list[tuple[str, str]]:
    """(user text, assistant text) pairs, in order."""
    conv = rec["conversations"]
    out, user = [], None
    for m in conv:
        role = m.get("from", m.get("role"))
        if role in ("user", "human"):
            user = m["value"]
        elif role in ("assistant", "gpt") and user is not None:
            out.append((user, m["value"]))
            user = None
    return out


def clean_question(text: str) -> str:
    """The question with its image placeholders (and their "ImageN:" labels) removed."""
    return " ".join(_LABELLED.sub(" ", text).split())


def to_session(rec: dict, max_images: int | None = None, images: _Images | None = None) -> Session | None:
    """A dialogue as a session; with ``max_images``, it stops before the first turn that would exceed it (None if
    that leaves no question)."""
    images = images or _Images(ROOT)
    paths = list(rec["image"])
    did = dialogue_id(rec)
    shown, questions, steps = 0, [], []
    for i, (user, reply) in enumerate(_turns(rec)):
        new = user.count(PLACEHOLDER)
        if max_images is not None and shown + new > max_images:
            break
        if shown + new > len(paths):
            raise ValueError(f"MMDU dialogue {did}: turn {i} shows more pictures than the record lists")
        first, shown = shown, shown + new
        text = clean_question(user)
        named = [int(k) - 1 for k in _MENTION.findall(text)]
        about = list(dict.fromkeys(k for k in named if 0 <= k < shown)) or list(range(first, shown))
        questions.append(Question("mmdu", f"mmdu-{did}-{i:02d}", text, [reply], about, prompt=text))
        steps.append((max(shown - 1, 0), new))
    if not questions or shown == 0:
        return None
    pictures = [Picture(f"mmdu-{did}-{k}", images.read(paths[k])) for k in range(shown)]
    plan = {t: [] for t in range(shown + 1)}
    for qi, (step, new) in enumerate(steps):
        # turns after the last picture's own turn go to the final step (one more compression before them)
        plan[shown if step == shown - 1 and not new else step].append(qi)
    return Session(f"mmdu-{did}", pictures, questions, plan, turn_text="label")


def build_sessions(n_sessions: int | None, split: str | None = "test", seed: int = 0, max_images: int | None = None,
                   min_images: int = 2, root: str | None = None) -> list[Session]:
    """Up to ``n_sessions`` dialogues of a split (None: all), in a seeded random order; dialogues with fewer than
    ``min_images`` pictures (after ``max_images``) are skipped."""
    allow = allowed_keys("mmdu", split)
    recs = [r for r in records(root) if allow is None or dialogue_id(r) in allow]
    random.Random(seed).shuffle(recs)
    images = _Images(Path(root) if root else ROOT)
    out = []
    for rec in recs:
        if n_sessions is not None and len(out) >= n_sessions:
            break
        s = to_session(rec, max_images, images)
        if s is not None and len(s.pictures) >= min_images:
            out.append(s)
    return out
