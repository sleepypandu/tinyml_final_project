"""Answer scoring: ChartQA relaxed accuracy, (simplified) VQA accuracy for TextVQA, and ROUGE-L F1 for MMDU's long
answers (judge-free; MMDU's own scorer is GPT-4o)."""

from __future__ import annotations

import re

_ARTICLES = {"a", "an", "the"}
_NUMBER_WORDS = {
    "none": "0", "zero": "0", "one": "1", "two": "2", "three": "3", "four": "4",
    "five": "5", "six": "6", "seven": "7", "eight": "8", "nine": "9", "ten": "10",
}
_WORD = re.compile(r"\w+")
_PUNCT = re.compile(r"[;/\[\]\"{}()=+\\_\-><@`,?!*#%^&$|~:]")


def _to_float(text: str) -> float | None:
    text = text.strip().rstrip(".").replace(",", "")
    try:
        if text.endswith("%"):
            return float(text[:-1]) / 100
        return float(text)
    except ValueError:
        return None


def relaxed_accuracy(pred: str, gold: str, max_relative_change: float = 0.05) -> float:
    """ChartQA metric: numbers within 5% relative error are correct; otherwise case-insensitive match.

    Like the reference implementation, a gold value of 0 falls back to exact match. Unlike it, commas
    and a trailing period are stripped before parsing numbers.
    """
    p, g = _to_float(pred), _to_float(gold)
    if p is not None and g:
        return float(abs(p - g) / abs(g) <= max_relative_change)
    return float(pred.strip().rstrip(".").lower() == gold.strip().rstrip(".").lower())


def normalize_vqa(text: str) -> str:
    """Simplified VQA answer normalization: lowercase, punctuation, articles, number words."""
    text = text.lower().replace("\n", " ").replace("\t", " ").strip()
    text = re.sub(r"(?<=\d),(?=\d)", "", text)  # 1,000 -> 1000
    text = re.sub(r"(?<!\d)\.|\.(?!\d)", "", text)  # drop periods except decimal points
    text = _PUNCT.sub(" ", text)
    return " ".join(_NUMBER_WORDS.get(w, w) for w in text.split() if w not in _ARTICLES)


def vqa_accuracy(pred: str, answers: list[str]) -> float:
    """min(1, #matching human answers / 3), the usual simplification of the VQA metric."""
    p = normalize_vqa(pred)
    return min(1.0, sum(normalize_vqa(a) == p for a in answers) / 3)


def rouge_l(pred: str, ref: str) -> float:
    """ROUGE-L F1 on lowercased word tokens (longest common subsequence; no stemming)."""
    p, r = _WORD.findall(pred.lower()), _WORD.findall(ref.lower())
    if not p or not r:
        return 0.0
    prev = [0] * (len(r) + 1)
    for a in p:
        cur = [0]
        for j, b in enumerate(r):
            cur.append(prev[j] + 1 if a == b else max(prev[j + 1], cur[j]))
        prev = cur
    lcs = prev[-1]
    if lcs == 0:
        return 0.0
    precision, recall = lcs / len(p), lcs / len(r)
    return 2 * precision * recall / (precision + recall)


def score_answer(source: str, pred: str, answers: list[str]) -> float:
    """The dataset's metric for a generated answer ``pred``."""
    if source == "chartqa":
        return relaxed_accuracy(pred, answers[0])
    if source == "textvqa":
        return vqa_accuracy(pred, answers)
    if source == "mmdu":
        return rouge_l(pred, answers[0])
    raise ValueError(f"unknown source {source!r}")
