"""Region maps: a picture drawn with the entries a cache holds for it in one layer.

Each original token is one 28-pixel patch of the picture (after the vision encoder's 2x2 merge, which is what the
cache stores). ``owners`` says which stored entry stands for each token (``ktv.demo.tracking``); the map outlines
every entry's tokens as one region and darkens the evicted ones.
"""

from __future__ import annotations

import colorsys

import numpy as np
import torch
from PIL import Image, ImageDraw

STYLES = ("regions", "mosaic")
GOLDEN = 0.6180339887  # hue step: neighboring entry ids get well-separated colors


def region_map(picture: Image.Image, grid: tuple[int, int], owner: torch.Tensor, style: str = "regions",
               width: int = 448, plain: bool = False) -> Image.Image:
    """``picture`` with its token grid (``grid`` = (rows, cols), row-major tokens) partitioned by ``owner`` ([rows *
    cols] the entry standing for each token, any id; -1 evicted).

    ``style="regions"``: the picture with each entry's tokens tinted one color and outlined. ``"mosaic"``: each entry
    painted the average color of its tokens (what a merged entry "sees"). Evicted tokens are darkened. ``plain``: the
    uncompressed cache (every token its own entry): the picture with its token grid, untinted."""
    if style not in STYLES:
        raise ValueError(f"style must be one of {STYLES}, not {style!r}")
    rows, cols = grid
    ids = owner.reshape(rows, cols).numpy()
    width = max(64, int(width))
    height = max(1, round(picture.height * width / picture.width))
    if height > 1.5 * width:  # tall pictures: fit the height instead
        height = round(1.5 * width)
        width = max(1, round(picture.width * height / picture.height))
    evicted = ids < 0
    if style == "mosaic":
        cells = np.asarray(picture.resize((cols, rows), Image.Resampling.BOX), dtype=np.float64).reshape(-1, 3)
        flat = ids.reshape(-1)
        keep = flat >= 0
        _, inv = np.unique(flat[keep], return_inverse=True)
        sums = np.zeros((int(inv.max()) + 1 if len(inv) else 0, 3))
        np.add.at(sums, inv, cells[keep])
        counts = np.bincount(inv, minlength=len(sums))[:, None]
        out = cells * 0.15  # evicted: darkened
        out[keep] = (sums / np.maximum(counts, 1))[inv]
        img = Image.fromarray(out.reshape(rows, cols, 3).round().clip(0, 255).astype(np.uint8), "RGB")
        img = img.resize((width, height), Image.Resampling.NEAREST)
    else:
        img = picture.resize((width, height), Image.Resampling.BICUBIC)
        if not plain:
            tint = np.zeros((rows, cols, 4), dtype=np.uint8)
            for i, j in zip(*np.nonzero(~evicted)):
                r, g, b = colorsys.hsv_to_rgb((int(ids[i, j]) * GOLDEN) % 1.0, 0.75, 0.95)
                tint[i, j] = (round(255 * r), round(255 * g), round(255 * b), 80)
            tint[evicted] = (0, 0, 0, 190)
            overlay = Image.fromarray(tint, "RGBA").resize((width, height), Image.Resampling.NEAREST)
            img = Image.alpha_composite(img.convert("RGBA"), overlay).convert("RGB")
    _outline(img, ids, (200, 200, 200) if plain else (255, 255, 255) if style == "mosaic" else (20, 20, 20))
    return img


def _outline(img: Image.Image, ids: np.ndarray, color: tuple[int, int, int]) -> None:
    """Draw a line wherever neighboring tokens belong to different entries."""
    draw = ImageDraw.Draw(img)
    rows, cols = ids.shape
    w, h = img.size
    for i in range(rows):
        for j in range(cols):
            x0, x1 = j * w / cols, (j + 1) * w / cols
            y0, y1 = i * h / rows, (i + 1) * h / rows
            if j + 1 < cols and ids[i, j] != ids[i, j + 1]:
                draw.line([(x1, y0), (x1, y1)], fill=color, width=1)
            if i + 1 < rows and ids[i, j] != ids[i + 1, j]:
                draw.line([(x0, y1), (x1, y1)], fill=color, width=1)
