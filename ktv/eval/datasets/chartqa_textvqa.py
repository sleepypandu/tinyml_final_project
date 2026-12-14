"""Multi-image sessions built from ChartQA (test) and TextVQA (validation): the ``chartqa_textvqa`` suite.

The user shares N images, one per turn, and the assistant replies "Got it.". Each image gets one question, asked
``lag`` images later (``ktv.eval.session.interleave_plan``), so no answer appears in the history before its question
is asked; follow-up sessions also ask some images a second question later.

Held-out evaluation: ``split`` ("train" / "val" / "test") keeps only images of that split of the frozen manifest
``splits/chartqa_textvqa.json`` (``ktv.eval.splits``); ``split=None`` uses every image.
"""

from __future__ import annotations

import glob
import hashlib
import io
import random
from dataclasses import dataclass, field

import pyarrow.parquet as pq
from PIL import Image

from ..session import Picture, Question, Session, interleave_plan
from ..splits import allowed_keys

CHARTQA_GLOB = "data/chartqa/data/test-*.parquet"
TEXTVQA_GLOB = "data/textvqa/data/validation-*.parquet"


@dataclass
class Item:
    """One raw question with its image (sessions turn these into ``Picture`` + ``Question``)."""

    source: str  # "chartqa" | "textvqa"
    item_id: str
    question: str
    answers: list[str]  # ChartQA: one gold answer; TextVQA: ten human answers
    image_bytes: bytes = field(repr=False)
    image_key: str = ""  # identifies the image (ChartQA: md5 of the bytes; TextVQA: image_id)

    def image(self) -> Image.Image:
        return Image.open(io.BytesIO(self.image_bytes)).convert("RGB")

    @property
    def reference(self) -> str:
        """Teacher-forced assistant reply: the most common gold answer (ties: first seen)."""
        return max(dict.fromkeys(self.answers), key=self.answers.count)


def _files(pattern: str) -> list[str]:
    files = sorted(glob.glob(pattern))
    if not files:
        raise FileNotFoundError(
            f"no files match {pattern!r}. Download with: uv run hf download --repo-type dataset "
            "lmms-lab/ChartQA --local-dir data/chartqa (and lmms-lab/textvqa --include 'data/validation-*' "
            "--local-dir data/textvqa)"
        )
    return files


def load_items(source: str, n: int, seed: int = 0, exclude: frozenset[str] = frozenset(),
               allow: frozenset[str] | None = None) -> list[Item]:
    """Sample ``n`` questions whose images are all distinct, skipping images whose key is in ``exclude`` (and, with
    ``allow``, any image whose key is not in it)."""
    if n == 0:
        return []
    rng = random.Random(seed)
    if source == "chartqa":
        rows = pq.read_table(_files(CHARTQA_GLOB)).to_pylist()  # ~70 MB including images
        order = list(range(len(rows)))
        rng.shuffle(order)
        seen, items = set(), []
        for i in order:
            image_bytes = rows[i]["image"]["bytes"]
            digest = hashlib.md5(image_bytes).hexdigest()
            if digest in seen or digest in exclude or (allow is not None and digest not in allow):
                continue
            seen.add(digest)
            items.append(
                Item("chartqa", f"chartqa-{i}", rows[i]["question"], [rows[i]["answer"]], image_bytes, digest)
            )
            if len(items) == n:
                return items
    elif source == "textvqa":
        files = _files(TEXTVQA_GLOB)
        meta = []  # (file index, row index, metadata); images are read later, only for chosen rows
        for fi, f in enumerate(files):
            rows = pq.read_table(f, columns=["image_id", "question_id", "question", "answers"]).to_pylist()
            meta += [(fi, ri, row) for ri, row in enumerate(rows)]
        rng.shuffle(meta)
        seen, chosen = set(), []
        for fi, ri, row in meta:
            if row["image_id"] in seen or row["image_id"] in exclude or (allow is not None and row["image_id"] not in allow):
                continue
            seen.add(row["image_id"])
            chosen.append((fi, ri, row))
            if len(chosen) == n:
                break
        if len(chosen) == n:
            image_bytes = {}
            for fi in sorted({fi for fi, _, _ in chosen}):  # one file's image column in memory at a time
                column = pq.read_table(files[fi], columns=["image"]).column("image")
                for cfi, ri, _ in chosen:
                    if cfi == fi:
                        image_bytes[(fi, ri)] = column[ri].as_py()["bytes"]
                del column
            return [
                Item(
                    "textvqa", f"textvqa-{row['question_id']}", row["question"], list(row["answers"]),
                    image_bytes[(fi, ri)], row["image_id"],
                )
                for fi, ri, row in chosen
            ]
    else:
        raise ValueError(f"unknown source {source!r}")
    raise ValueError(f"only found fewer than {n} distinct images in {source}")


def _session(session_id: str, items: list[Item], lag: int) -> Session:
    pictures = [Picture(it.image_key, it.image_bytes) for it in items]
    questions = [Question(it.source, it.item_id, it.question, it.answers, [k]) for k, it in enumerate(items)]
    return Session(session_id, pictures, questions, interleave_plan(len(items), lag))


def build_sessions(n_sessions: int, images_per_session: int, seed: int = 0, exclude: frozenset[str] = frozenset(),
                   split: str | None = None, lag: int = 3) -> list[Session]:
    """Sessions of distinct images (no image repeats across sessions either), never using images whose key is in
    ``exclude``; every image is asked about. Half of the images come from each dataset, shuffled together."""
    rng = random.Random(seed)
    allow = allowed_keys("chartqa_textvqa", split)
    total = n_sessions * images_per_session
    n_chart = (total + 1) // 2
    pool = (load_items("chartqa", n_chart, seed, exclude, allow)
            + load_items("textvqa", total - n_chart, seed, exclude, allow))
    rng.shuffle(pool)
    k = images_per_session
    prefix = f"mixed-{split}" if split else "mixed"
    return [_session(f"{prefix}-s{seed}-{i:03d}", pool[i * k: (i + 1) * k], lag) for i in range(n_sessions)]


def all_image_keys() -> dict[str, list[str]]:
    """Every image key of each dataset (for building the split manifest)."""
    chart = sorted({hashlib.md5(r["image"]["bytes"]).hexdigest()
                    for r in pq.read_table(_files(CHARTQA_GLOB), columns=["image"]).to_pylist()})
    text = sorted({r["image_id"] for f in _files(TEXTVQA_GLOB)
                   for r in pq.read_table(f, columns=["image_id"]).to_pylist()})
    return {"chartqa": chart, "textvqa": text}
