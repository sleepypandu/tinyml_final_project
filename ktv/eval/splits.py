"""Frozen train/val/test splits by image key, so no image is shared across splits.

Each suite's manifest lives in ``splits/<suite>.json`` (committed): {"suite", "fractions", "seed", "splits":
{"train": [keys], "val": [...], "test": [...]}}. ``scripts/make_splits.py`` builds them once from the downloaded
data; afterwards they never change, so the held-out set stays the same across runs and machines.

Assignment is by a salted SHA-256 of the key (stable, and independent of dataset order).
"""

from __future__ import annotations

import functools
import hashlib
import json
from pathlib import Path

SPLITS_DIR = Path(__file__).resolve().parents[2] / "splits"
SPLITS = ("train", "val", "test")


def bucket(key: str, fractions=(0.6, 0.1, 0.3), seed: int = 0) -> str:
    h = int.from_bytes(hashlib.sha256(f"{seed}:{key}".encode()).digest()[:8], "big") / 2**64
    acc = 0.0
    for name, f in zip(SPLITS, fractions):
        acc += f
        if h < acc:
            return name
    return SPLITS[-1]


def assign(keys, fractions=(0.6, 0.1, 0.3), seed: int = 0) -> dict[str, list[str]]:
    out = {name: [] for name in SPLITS}
    for key in sorted(set(keys)):
        out[bucket(key, fractions, seed)].append(key)
    return out


def write_manifest(suite: str, splits: dict[str, list[str]], **info) -> Path:
    SPLITS_DIR.mkdir(exist_ok=True)
    path = SPLITS_DIR / f"{suite}.json"
    path.write_text(json.dumps({"suite": suite, **info, "splits": splits}, indent=0))
    return path


@functools.lru_cache(maxsize=None)
def load_manifest(suite: str) -> dict[str, frozenset[str]]:
    path = SPLITS_DIR / f"{suite}.json"
    if not path.exists():
        raise FileNotFoundError(f"{path} missing: run `uv run python -I scripts/make_splits.py`")
    data = json.loads(path.read_text())["splits"]
    return {name: frozenset(keys) for name, keys in data.items()}


def allowed_keys(suite: str, split: str | None) -> frozenset[str] | None:
    """The image keys of a split (None: no restriction)."""
    if split is None:
        return None
    if split not in SPLITS:
        raise ValueError(f"unknown split {split!r}; expected one of {SPLITS}")
    return load_manifest(suite)[split]
