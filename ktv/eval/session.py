"""What an evaluation session is: pictures shown one per turn, and questions asked at given steps."""

from __future__ import annotations

import io
from dataclasses import dataclass, field

from PIL import Image

ANSWER_SUFFIX = "\nAnswer the question using a single word or phrase."


@dataclass
class Picture:
    key: str  # identifies the image across datasets/splits (ChartQA: md5 of the bytes; TextVQA: image id)
    image_bytes: bytes = field(repr=False)

    def image(self) -> Image.Image:
        return Image.open(io.BytesIO(self.image_bytes)).convert("RGB")


@dataclass
class Question:
    source: str  # "chartqa" | "textvqa" | "mmdu" (decides the metric)
    item_id: str
    text: str
    answers: list[str]  # ChartQA: one gold answer; TextVQA: ten human answers; MMDU: the dialogue's own answer
    about: list[int]  # indices of the pictures it is about (0-based)
    prompt: str | None = None  # the user turn as asked (MMDU: the dialogue's own question); None: ``question_text``

    @property
    def reference(self) -> str:
        """Teacher-forced assistant reply: the most common gold answer (ties: first seen)."""
        if self.source == "mmdu":  # the dialogue's own (long) assistant turn
            return self.answers[0]
        return max(dict.fromkeys(self.answers), key=self.answers.count)


@dataclass
class Session:
    session_id: str
    pictures: list[Picture]
    questions: list[Question]
    plan: dict[int, list[int]]  # step -> questions asked then (step t < n: right after picture t; n: after the last)
    turn_text: str = "plain"  # "plain": "Here is (another) picture."; "label": "This is Image{t + 1}." (MMDU:
    # questions name pictures by these labels)

    def picture_text(self, t: int) -> str:
        if self.turn_text == "label":
            return f"This is Image{t + 1}."
        return "Here is a picture." if t == 0 else "Here is another picture."


def question_text(q: Question) -> str:
    if q.prompt is not None:
        return q.prompt
    return f"About one of the pictures I shared: {q.text}{ANSWER_SUFFIX}"


def interleave_plan(n_images: int, lag: int) -> dict[int, list[int]]:
    """Interleaved protocol: the question about image j (0-based) is asked right after image j + lag arrives, or
    after the last image if that comes later. Returns {step: [question indices]}, step n_images = the end."""
    plan = {t: [] for t in range(n_images + 1)}
    for j in range(n_images):
        plan[min(j + lag, n_images)].append(j)
    return plan
