"""Input checks for the demo: every picture, question and cap a user can type is checked and normalized here, before
any cache changes, so a bad input costs a message, never a broken conversation.

A ``DemoError`` carries a message meant for the user; anything else escaping the demo is a bug.
"""

from __future__ import annotations

import math
import unicodedata
from fractions import Fraction

import numpy as np
from PIL import Image, ImageDraw, ImageOps

from ..eval.metrics import normalize_vqa, relaxed_accuracy

MAX_QUESTION_CHARS = 1000  # longer questions are cut here
MAX_SIDE_PX = 4096  # larger pictures are scaled down first (the processor shrinks them to its pixel budget anyway)
MIN_SIDE_PX = 56  # smaller ones are scaled up (the processor needs at least 28 pixels a side)
# Pictures of fewer pixels are scaled up too (to about 256 tokens; every dataset picture is larger), so that no
# picture is so small that its share of the cap cannot pay for one entry per layer.
MIN_AREA_PX = 448 * 448
MAX_ASPECT = 8.0  # more elongated pictures are padded with white to this aspect ratio (never cropped)


class DemoError(ValueError):
    """A problem the user can fix; the message is for them."""


def prepare_image(image) -> Image.Image:
    """A picture as the model takes it: RGB, upright (EXIF orientation), transparency over white, the first frame of
    an animation, and a size the processor accepts: at most ``MAX_SIDE_PX`` a side, an aspect ratio of at most
    ``MAX_ASPECT`` (padded), at least ``MIN_SIDE_PX`` a side and ``MIN_AREA_PX`` pixels (scaled up). Never
    cropped."""
    if image is None:
        raise DemoError("Choose a picture first.")
    if isinstance(image, np.ndarray):
        try:
            image = Image.fromarray(image)
        except (TypeError, ValueError) as exc:
            raise DemoError(f"That array is not a picture ({exc}).") from exc
    if not isinstance(image, Image.Image):
        raise DemoError("That is not a picture.")
    try:
        if getattr(image, "n_frames", 1) > 1:
            image.seek(0)
        image.load()
        try:
            image = ImageOps.exif_transpose(image)
        except Exception:  # unreadable EXIF: keep the picture as stored
            pass
        if image.mode in ("I", "I;16", "I;16B", "I;16L", "I;16N", "F"):  # 16-bit or float: stretch to 8 bits
            a = np.nan_to_num(np.asarray(image, dtype=np.float64), nan=0.0, posinf=0.0, neginf=0.0)
            lo, hi = float(a.min()), float(a.max())
            a = (a - lo) * (255.0 / (hi - lo)) if hi > lo else np.zeros_like(a)
            image = Image.fromarray(a.astype(np.uint8), "L")
        if image.mode in ("P", "PA"):
            image = image.convert("RGBA")
        if image.mode in ("RGBA", "LA", "La", "RGBa"):
            rgba = image.convert("RGBA")
            image = Image.alpha_composite(Image.new("RGBA", rgba.size, (255, 255, 255, 255)), rgba)
        image = image.convert("RGB")
    except Exception as exc:  # truncated or corrupt data, unsupported modes
        raise DemoError(f"Could not read the picture ({type(exc).__name__}: {exc}).") from exc
    w, h = image.size
    if w < 1 or h < 1:
        raise DemoError("The picture is empty.")
    if max(w, h) > MAX_SIDE_PX:
        scale = MAX_SIDE_PX / max(w, h)
        image = image.resize((max(1, round(w * scale)), max(1, round(h * scale))), Image.Resampling.LANCZOS)
        w, h = image.size
    if max(w, h) > MAX_ASPECT * min(w, h):  # pad the short side (centered, white)
        size = (w, math.ceil(w / MAX_ASPECT)) if w > h else (math.ceil(h / MAX_ASPECT), h)
        canvas = Image.new("RGB", size, (255, 255, 255))
        canvas.paste(image, ((size[0] - w) // 2, (size[1] - h) // 2))
        image, (w, h) = canvas, size
    if min(w, h) < MIN_SIDE_PX or w * h < MIN_AREA_PX:
        scale = max(MIN_SIDE_PX / min(w, h), math.sqrt(MIN_AREA_PX / (w * h)))
        image = image.resize((max(MIN_SIDE_PX, round(w * scale)), max(MIN_SIDE_PX, round(h * scale))),
                             Image.Resampling.BICUBIC)
    return image


def special_strings(tokenizer) -> list[str]:
    """The tokenizer's added tokens (chat and vision markers, tool tags), longest first: user text must not carry
    them, or a question could forge a turn or an image placeholder."""
    return sorted(tokenizer.get_added_vocab(), key=len, reverse=True)


def clean_text(text: str, special: list[str]) -> str:
    """``text`` with the tokenizer's added tokens and control characters removed (tabs and newlines kept, lone
    surrogates dropped), Unicode in NFC form, ends stripped."""
    text = unicodedata.normalize("NFC", text.encode("utf-8", "replace").decode("utf-8"))
    for s in special:
        text = text.replace(s, " ")
    text = "".join(ch for ch in text if ch in "\n\t" or unicodedata.category(ch) not in ("Cc", "Cs"))
    return text.strip()


def clean_question(question, special: list[str], max_chars: int = MAX_QUESTION_CHARS) -> tuple[str, bool]:
    """The question as the caches will hear it, and whether it was cut to ``max_chars``."""
    if not isinstance(question, str):
        raise DemoError("Type a question.")
    text = clean_text(question, special)
    if not text:
        raise DemoError("Type a question.")
    cut = len(text) > max_chars
    return (text[:max_chars].rstrip() if cut else text), cut


def check_cap(cap) -> float:
    """The picture-memory cap as a fraction of the pictures' 16-bit memory: a number in (0, 1], or a fraction written
    as text ("1/32")."""
    try:
        if isinstance(cap, bool):
            raise TypeError("not a number")
        value = float(Fraction(cap.strip()) if isinstance(cap, str) else cap)
    except (TypeError, ValueError, ZeroDivisionError, OverflowError) as exc:
        raise DemoError(f"The memory cap must be a fraction such as 1/32, not {cap!r}.") from exc
    if not math.isfinite(value) or not 0 < value <= 1:
        raise DemoError(f"The memory cap must be a fraction between 0 and 1, such as 1/32, not {cap!r}.")
    return value


def fraction_label(x: float, at_least: bool = False) -> str:
    """A share (of memory, of tokens) written like the cap: "1/32" or "3/10" when it is a simple fraction, else one
    over a number of three significant digits ("1/32.5" for 0.0308). With ``at_least`` the denominator is rounded
    down, so the share written is never below ``x`` (for "needs a cap of at least ...")."""
    if not x > 0:
        return "0"
    f = Fraction(x).limit_denominator(1 << 16)
    if abs(float(f) - x) <= 1e-12 * x and (f.numerator == 1 or f.denominator <= 100):
        return f"{f.numerator}/{f.denominator}"
    digits = 2 - math.floor(math.log10(1 / x))
    scaled = (math.floor if at_least else round)(10.0 ** digits / x)
    return f"1/{scaled / 10 ** digits if digits > 0 else scaled * 10 ** -digits:,.10g}"


def answers_agree(a: str, b: str, short: bool = True) -> bool:
    """Whether two answers say the same: for short answers, numbers within 5% of each other (ChartQA's relaxed
    accuracy, either way round) or the same words up to case, punctuation and articles (VQA normalization); for long
    ones, only the latter."""
    if normalize_vqa(a) == normalize_vqa(b):
        return True
    return short and bool(relaxed_accuracy(a, b) or relaxed_accuracy(b, a))


def synthetic_chart(seed: int, size: tuple[int, int] = (640, 480)) -> Image.Image:
    """A bar chart drawn from ``seed``, at any size: a picture for the warm-up and the tests that needs no
    dataset."""
    rng = np.random.default_rng(seed)
    w, h = max(1, int(size[0])), max(1, int(size[1]))
    img = Image.new("RGB", (w, h), (255, 255, 255))
    draw = ImageDraw.Draw(img)
    left, right, top, bottom = 0.08 * w, 0.97 * w, 0.12 * h, 0.88 * h  # the plot area
    n = int(rng.integers(4, 8))
    values = rng.integers(5, 100, n)
    bar = (right - left) / n
    for i, v in enumerate(values):
        x0, y0 = left + i * bar + 0.15 * bar, bottom - (bottom - top) * v / 100
        draw.rectangle([x0, min(y0, bottom), max(x0, x0 + 0.7 * bar), bottom],
                       fill=tuple(int(x) for x in rng.integers(40, 220, 3)))
        draw.text((x0, max(0.0, y0 - 14)), str(int(v)), fill=(0, 0, 0))
        draw.text((x0, min(h - 12.0, bottom + 4)), f"Item {i + 1}", fill=(0, 0, 0))
    draw.line([(left - 3, top), (left - 3, bottom), (right, bottom)], fill=(0, 0, 0), width=2)
    draw.text((left, 2), f"Chart {seed}", fill=(0, 0, 0))
    return img
