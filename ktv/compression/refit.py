"""The closed-form attention-matching refit of a compressed image, and the reference queries it is fit on.

Compressing an image's block (per layer: keys, values and a per-head log-mass bias per entry) changes what attention
reads from it. After Zweiger et al., "Fast KV Compaction via Attention Matching" (arXiv 2602.16284), the compact
block's keys are kept fixed and, per KV head, every entry's bias and value are refit so that the block reproduces,
on a set of reference queries, what the block returned before this compression:

* bias: relative least squares on the block's attention mass, sum_j u_j exp(q . c_j + beta0_j) ~ sum_i exp(q . k_i +
  b_i) for every reference query, with u = exp(beta - beta0) shrunk towards 1 (ridge ``LAM_W``, relative to the
  mean diagonal of the normal equations) and clamped to [e^-3, e^3];
* values: least squares on the block's normalized attention output, shrunk towards the current values (``LAM_V``).

Every query is weighted by the block's share of its attention, so queries that barely read the image barely count.
The reference queries are question-blind (``RefQueries``): the image's own queries at ingest (first compression
only) and a bank of synthetic queries built from the model's weights (``ktv.compression.bank``), each source given
equal total weight. Compression is RAM-only, so at a re-compression the target is the block's previous compressed
state.

``store_compressed`` is the shared tail of the fitted policies: optional key fit, key quantization on the image's
grid, the refit, value quantization, and storing the packed entries in the cache.
"""

from __future__ import annotations

import math

import torch

from ..bench import timing
from ..cache.kvcache import Block, QuantEntries
from .quant import key_grid, quantize_keys, quantize_values, quantize_values_gptq

LAM_W = 1e-2  # ridge of the bias fit, relative to the mean diagonal of its normal equations
LAM_V = 1e-2  # ridge of the value fit (towards the current values), relative likewise
MAX_LOG_SCALE = 3.0  # the refit bias moves at most this far (in log mass) from the current one
FIT_ELEMS = 1 << 25  # float32 elements of one chunk's [rows, entries] logits, summed over the batch (~128 MB)
FIT_BATCH_ELEMS = 1 << 26  # float32 elements kept by one batched fit (compact logits + targets, ~256 MB)
STAGE_ORDERS = ("fit_quant_refit", "quant_fit_refit", "quant_refit_fit")
VALUE_QUANT = ("plain", "gptq")


def group_heads(q: torch.Tensor, n_kv: int) -> torch.Tensor:
    """[H_q, n, d] -> [H_kv, (H_q / H_kv) * n, d]: the queries that read each KV head (query head h reads KV head
    h // (H_q / H_kv), as in grouped-query attention)."""
    hq, n, d = q.shape
    return q.reshape(n_kv, hq // n_kv * n, d)


def _logits(q, k, bias):
    return (q @ k.transpose(-1, -2)) * k.shape[-1] ** -0.5 + bias[:, None, :]


@torch.inference_mode()
def block_share(cache, layer: int, q: torch.Tensor, seg: int, causal_end: torch.Tensor,
                totals: dict | None = None) -> torch.Tensor:
    """Share [H, M] of segment ``seg``'s entries in each query's attention over the whole layer. ``q`` [H, M, d] is
    post-RoPE and grouped per KV head; ``causal_end`` [M] limits each query to the tokens before it (for queries of
    tokens that are themselves in the cache)."""
    k, _, bias, slots, runs = cache.view(layer)
    logits = _logits(q, k, bias)
    visible = slots.to(q.device)[None, :] < causal_end.to(q.device)[:, None]
    logits.masked_fill_(~visible[None], float("-inf"))
    o, m = runs[seg]
    total = logits.logsumexp(-1)
    if totals is not None:
        totals[layer] = total  # [H, M]: each query's log mass over the visible cache, for reuse
    return (logits[:, :, o:o + m].logsumexp(-1) - total).exp().nan_to_num(0.0)


def solve_spd(g: torch.Tensor, rhs: torch.Tensor) -> torch.Tensor:
    """Batched solve of symmetric positive-definite (ridge-regularized) systems: float64 Cholesky on the device when
    it has float64 (CPU, CUDA), else float64 LU on the CPU (MPS). A system that fails to factor also falls back to
    the CPU. Returns float32 on ``g``'s device."""
    if g.device.type == "mps":
        return _solve_cpu(g, rhs).to(g.device)
    chol, info = torch.linalg.cholesky_ex(g.double())
    if bool((info != 0).any()):
        return _solve_cpu(g, rhs).to(g.device)
    return torch.cholesky_solve(rhs.double(), chol).float()


def _solve_cpu(g: torch.Tensor, rhs: torch.Tensor) -> torch.Tensor:
    return torch.linalg.solve(g.cpu().double(), rhs.cpu().double()).float()


@torch.inference_mode()
def fit_block(k0, v0, b0, c, beta0, v_prior, q, w, lam_w: float = LAM_W, lam_v: float = LAM_V,
              chunk: int | None = None, return_hess: bool = False):
    """Refit per-head biases [H, k] and values [H, k, d] of compact keys ``c`` [H, k, d] so the compact block matches
    the reference block (keys ``k0`` [H, n, d], values ``v0``, per-head biases ``b0`` [H, n]) on queries ``q``
    [H, m, d] weighted by ``w`` [H, m]. ``beta0`` [H, k] is the compact block's current bias and ``v_prior`` its
    current values (the ridge targets). See the module docstring. ``H`` may stack several layers' heads (every
    term is per row of the first axis).

    One pass over the reference rows: the logits against the (large) reference block are computed once per chunk;
    the compact logits and the normalized targets are kept for the value fit, which needs the solved bias.
    ``return_hess``: also return the value fit's regularized normal matrix [H, k, k] (for GPTQ-style rounding)."""
    scale = k0.shape[-1] ** -0.5
    hb, n = k0.shape[:2]
    if chunk is None:
        chunk = max(256, min(q.shape[1], FIT_ELEMS // max(1, hb * max(n, c.shape[1]))))
    kept = []
    gram, rhs = 0, 0
    for r0 in range(0, q.shape[1], chunk):
        qs, sw = q[:, r0:r0 + chunk], w[:, r0:r0 + chunk, None]
        lf = (qs @ k0.transpose(-1, -2)) * scale + b0[:, None, :]
        lc = (qs @ c.transpose(-1, -2)) * scale
        shift = torch.maximum(lf.amax(-1), (lc + beta0[:, None, :]).amax(-1))[..., None]
        ef = (lf - shift).exp()
        del lf
        mass = ef.sum(-1)  # the reference block's mass per query (common scale)
        target = (ef @ v0) / mass[..., None]  # what the reference block returns, normalized within the block
        del ef
        a = (lc + beta0[:, None, :] - shift).exp() / mass[..., None]  # compact entries' mass relative to the target's
        aw = a * sw
        gram = gram + a.transpose(-1, -2) @ aw
        rhs = rhs + aw.sum(1)
        kept.append((lc, sw, target))
    eye = torch.eye(gram.shape[-1], device=gram.device)[None]
    # (floored: a head whose reference rows all carry zero weight has an all-zero system; it keeps its bias)
    lam = (lam_w * gram.diagonal(dim1=-2, dim2=-1).mean(-1)[:, None, None]).clamp(min=1e-12)
    u = solve_spd(gram + lam * eye, rhs[..., None] + lam)[..., 0].to(q.device)
    beta = beta0 + u.clamp(math.exp(-MAX_LOG_SCALE), math.exp(MAX_LOG_SCALE)).log()
    gram, rhs = 0, 0
    for lc, sw, target in kept:
        p = (lc + beta[:, None, :]).softmax(-1)
        ps = p * sw
        gram = gram + p.transpose(-1, -2) @ ps
        rhs = rhs + ps.transpose(-1, -2) @ target
    lam = (lam_v * gram.diagonal(dim1=-2, dim2=-1).mean(-1)[:, None, None]).clamp(min=1e-12)
    values = solve_spd(gram + lam * eye, rhs + lam * v_prior).to(q.device)
    if return_hess:  # the value fit's Hessian (for GPTQ-style rounding of the values, ``quantize_values_gptq``)
        return beta, values, gram + lam * eye
    return beta, values


def draw_rows(q: torch.Tensor, w: torch.Tensor, rows: int, generator) -> tuple[torch.Tensor, torch.Tensor]:
    """``rows`` reference rows per KV head drawn with replacement in proportion to ``w`` [H, M], each weighted
    ``w.sum() / rows`` (so every weighted sum over rows keeps its expectation). Returns (q [H, rows, d], w [H, rows])."""
    if rows >= q.shape[1]:
        return q, w
    pick = torch.multinomial(w.float().cpu() + 1e-12, rows, replacement=True, generator=generator).to(q.device)
    qs = torch.gather(q, 1, pick[..., None].expand(-1, -1, q.shape[-1]))
    return qs, (w.sum(-1, keepdim=True) / rows).expand(-1, rows).contiguous()


def fit_blocks(items: dict, return_hess: bool = False, batch: bool | None = None) -> dict:
    """``fit_block`` for many layers: ``items`` {layer: (k0, v0, b0, c, beta0, v_prior, q, w)} -> {layer: (beta,
    values[, hess])}. With ``batch`` (default: on accelerators, where the stacked copies cost less than the calls
    they save), layers with the same reference / compact / row counts are stacked along the head axis and fit
    together, in groups bounded by ``FIT_BATCH_ELEMS``."""
    if batch is None:
        batch = next(iter(items.values()))[0].device.type != "cpu" if items else False
    if not batch:
        return {layer: fit_block(*it, return_hess=return_hess) for layer, it in items.items()}
    groups: dict[tuple, list] = {}
    for layer, it in items.items():
        k0, c, q = it[0], it[3], it[6]
        groups.setdefault((k0.shape[1], c.shape[1], q.shape[1]), []).append(layer)
    out = {}
    for (n, k, rows), layers in groups.items():
        h = items[layers[0]][0].shape[0]
        per = max(1, FIT_BATCH_ELEMS // max(1, h * rows * (k + items[layers[0]][0].shape[-1])))
        for i in range(0, len(layers), per):
            part = layers[i:i + per]
            stacked = [torch.cat([items[layer][j] for layer in part]) for j in range(8)]
            res = fit_block(*stacked, return_hess=return_hess)
            for j, layer in enumerate(part):
                out[layer] = tuple(x[j * h:(j + 1) * h] for x in res)
    return out


class BankMass:
    """The log attention mass [H, B] that bank queries ({layer: [H_q, B, d]} post-RoPE) give each image and the rest
    of the cache, per layer and KV head, from one scoring of the cache; ``update`` re-scores an image after it
    changes (text entries never change within a step)."""

    CHUNK = 2048  # bank query rows scored at once: bounds the [H, rows, entries] float32 temporaries

    def __init__(self, cache, bank, n_kv: int):
        self.bank, self.n_kv = bank, n_kv
        self.images = [cache.segments[s].image for s in cache.image_segments()]
        self.blocks, self.rest = [], []  # per layer: [images, H, B] and [H, B]
        for layer in range(cache.num_layers):
            k, _, bias, _, runs = cache.view(layer)
            q = self._queries(layer, k.device)
            cols = torch.ones(k.shape[1], dtype=torch.bool)
            for s in cache.image_segments():
                o, m = runs.get(s, (0, 0))
                cols[o:o + m] = False
            rest_idx = cols.nonzero()[:, 0].to(k.device)
            blocks, rest = [], []
            for c in range(0, q.shape[1], self.CHUNK):
                logits = _logits(q[:, c:c + self.CHUNK], k, bias)
                spans = [runs.get(s, (0, 0)) for s in cache.image_segments()]
                blocks.append(torch.stack([self._lse(logits[:, :, o:o + m]) for o, m in spans]))
                rest.append(self._lse(logits[:, :, rest_idx]))
                del logits
            self.blocks.append(torch.cat(blocks, -1))
            self.rest.append(torch.cat(rest, -1))

    def _queries(self, layer: int, device) -> torch.Tensor:
        return group_heads(self.bank[layer].to(device).float(), self.n_kv)  # [H, B, d]

    @staticmethod
    def _lse(logits: torch.Tensor) -> torch.Tensor:
        if logits.shape[-1] == 0:
            return logits.new_full(logits.shape[:-1], float("-inf"))
        return logits.logsumexp(-1)

    def total(self, layer: int) -> torch.Tensor:
        """[H, B]: each bank query's log attention mass over the whole cache (the softmax denominator)."""
        return torch.cat([self.rest[layer][None], self.blocks[layer]]).logsumexp(0)

    def share(self, layer: int, image: int) -> torch.Tensor:
        """[H, B]: image ``image``'s share of each bank query's attention over the cache."""
        i = self.images.index(image)
        total = torch.cat([self.rest[layer][None], self.blocks[layer]]).logsumexp(0)
        return (self.blocks[layer][i] - total).exp().nan_to_num(0.0)

    def update(self, cache, image: int) -> None:
        seg, i = cache.segment_of_image(image), self.images.index(image)
        for layer in range(cache.num_layers):
            b = cache.get_block(layer, seg)
            self.blocks[layer][i] = self._lse(_logits(self._queries(layer, b.k.device), b.k, b.bias))


class RefQueries:
    """Reference queries for image ``image`` (segment ``seg``): the bank queries placed after the cache (``bank``:
    {layer: [H_q, B, d]} post-RoPE; their shares come from ``bank_mass``) and, at the image's first compression, its
    own queries at ingest (``own``: {layer: [H_q, n, d]} post-RoPE, one per image token, read causally). Each query
    is weighted by the block's share of its attention; each source gets the same total weight.

    ``weights`` also records, per layer, each own query's log attention mass over the visible cache
    (``own_totals``), which the selection scores reuse as their softmax denominators."""

    def __init__(self, n_kv: int, seg: int, span: tuple[int, int], bank, bank_mass: BankMass, image: int,
                 own: dict | None = None):
        self.n_kv, self.seg, self.span, self.own, self.bank = n_kv, seg, span, own, bank
        self.bank_mass, self.image = bank_mass, image
        self.own_totals: dict = {}  # layer -> [H, M] own queries' log mass over the visible cache (from weights)

    def _sources(self, layer: int, device):
        out = []
        if self.own is not None:
            out.append(("own", group_heads(self.own[layer].to(device).float(), self.n_kv)))
        out.append(("bank", group_heads(self.bank[layer].to(device).float(), self.n_kv)))
        return out

    def queries(self, layer: int, device) -> torch.Tensor:
        """[H, M, d]: every reference query of this layer (own first, then bank), grouped per KV head."""
        return torch.cat([q for _, q in self._sources(layer, device)], 1)

    def weights(self, cache, layer: int) -> torch.Tensor:
        """[H, M] weights of ``queries(layer)`` for the image as the cache holds it now."""
        s, e = self.span
        device = cache.device
        parts = []
        for name, q in self._sources(layer, device):
            if name == "bank":
                parts.append(self.bank_mass.share(layer, self.image))
                continue
            causal = (torch.arange(s, e, device=device) + 1).repeat(q.shape[1] // (e - s))
            parts.append(block_share(cache, layer, q, self.seg, causal, self.own_totals))
        totals = [p.sum(-1, keepdim=True).clamp(min=1e-12) for p in parts]
        mean = sum(totals) / len(totals)
        return torch.cat([p / t for p, t in zip(parts, totals)], 1) * mean


def image_queries(log: list, span: tuple[int, int], first: int) -> dict:
    """The image tokens' queries from a ``cache.query_log`` recorded while feeding tokens ``first``.. (the image's
    span in logical indices): {layer: [H_q, n, d]} on the CPU in bf16."""
    by_layer: dict = {}
    for layer, q in log:
        by_layer.setdefault(layer, []).append(q[0])
    s, e = span
    return {layer: torch.cat(qs, 1)[:, s - first:e - first].to(torch.bfloat16).cpu() for layer, qs in by_layer.items()}


def _grid(old: Block, k: torch.Tensor, spec):
    """The image's key grid: the one it already has (fixed at its first compression), else a fresh one for ``k``."""
    return old.grid if old.grid is not None else key_grid(k, spec)


def _with_keys(b: Block, k: torch.Tensor) -> Block:
    return Block(k, b.v, b.bias, b.slots, b.grid, b.spec)


@torch.inference_mode()
def store_compressed(runner, seg: int, before: dict, blocks: dict, weights: dict | None, ref: RefQueries | None, spec,
                     generator, *, key_fit: bool = False, refit: bool = True, frozen: dict | None = None,
                     stage_order: str = "fit_quant_refit", value_quant: str = "plain",
                     targets: dict | None = None) -> None:
    """Quantize, refit and store the compact ``blocks`` {layer: Block} of segment ``seg`` (an image), which were
    made from ``before`` {layer: Block} (the image as the cache held it). ``weights`` {layer: [H, M]} weigh
    ``ref.queries(layer)`` (needed when ``key_fit`` or ``refit``).

    Stages, per layer:

    1. ``key_fit`` (only if something was merged): the closed-form least-squares key fit of the merged entries
       (``keyfit.lsq_keys``; ``frozen`` {layer: bool [k]} entries keep their keys);
    2. keys quantized on the image's per-channel grid (fixed at its first compression);
    3. ``refit``: biases and values refit against ``before`` (or ``targets`` {layer: Block}, e.g. the image's
       original tokens) for the quantized keys (``fit_blocks``);
    4. values quantized (``value_quant``: ``"plain"``, round-to-nearest in per-token groups, or ``"gptq"``,
       GPTQ-style rounding against the value fit's Hessian), and everything packed into the cache.

    ``stage_order`` (ablations of the key fit): ``"fit_quant_refit"`` (as listed), ``"quant_fit_refit"`` (quantize
    the merged keys first and fit from the quantized keys) or ``"quant_refit_fit"`` (the key fit last, against the
    quantized and refit block; the stored biases are then the key fit's)."""
    from .keyfit import lsq_keys

    if stage_order not in STAGE_ORDERS:
        raise ValueError(f"unknown stage_order {stage_order!r}; known: {STAGE_ORDERS}")
    if value_quant not in VALUE_QUANT:
        raise ValueError(f"unknown value_quant {value_quant!r}; known: {VALUE_QUANT}")
    cache = runner.cache
    dtype = cache.dtype
    L = cache.num_layers
    key_fit = key_fit and any(blocks[layer].m < before[layer].m for layer in range(L))
    fit_last = key_fit and stage_order == "quant_refit_fit"
    starts = None  # {layer: (keys, bias, values)} from the key fit
    if key_fit and stage_order == "quant_fit_refit":  # quantize the merged keys before the key fit
        blocks = {layer: _with_keys(b, quantize_keys(b.k, _grid(before[layer], b.k, spec), spec)[1].to(b.k.dtype))
                  for layer, b in blocks.items()}
    if key_fit and not fit_last:
        with timing.stage("key_fit"):
            starts = lsq_keys(before, blocks, weights, ref, generator, dtype, frozen=frozen)
    with timing.stage("quantize_refit"):
        keys, fitted, items, hess = {}, {}, {}, {}
        with timing.stage("quantize_keys"):
            for layer in range(L):
                b, b0 = blocks[layer], before[layer]
                k = starts[layer][0] if starts is not None else b.k
                grid = _grid(b0, k, spec)
                k_codes, k_deq = quantize_keys(k, grid, spec)
                beta, values = (starts[layer][1], starts[layer][2]) if starts is not None else (b.bias, b.v)
                keys[layer], fitted[layer] = (k_codes, grid), (beta, values)
                if refit:
                    t0 = targets[layer] if targets is not None else b0
                    items[layer] = (t0.k, t0.v, t0.bias, k_deq.float(), beta, values,  # what attention reads
                                    ref.queries(layer, b0.k.device), weights[layer])
        if items:
            with timing.stage("refit"):
                if value_quant == "gptq":
                    for layer, res in fit_blocks(items, return_hess=True).items():
                        fitted[layer], hess[layer] = res[:2], res[2]
                else:
                    fitted.update(fit_blocks(items))
        if fit_last:  # the key fit last, against the block as quantized and refit
            with timing.stage("key_fit"):
                now = {}
                for layer in range(L):
                    (_, grid), (beta, values) = keys[layer], fitted[layer]
                    b = blocks[layer]
                    now[layer] = Block(quantize_keys(b.k, grid, spec)[1].to(b.k.dtype), values, beta, b.slots,
                                       b.grid, b.spec)
                last = lsq_keys(before, now, weights, ref, generator, dtype, frozen=frozen)
                for layer in range(L):
                    k, beta, values = last[layer]
                    grid = keys[layer][1]
                    keys[layer] = (quantize_keys(k, grid, spec)[0], grid)
                    fitted[layer] = (beta, values)
        with timing.stage("store"):
            vq = _gptq_values(fitted, hess, spec) if hess else {}
            for layer in range(L):
                b = blocks[layer]
                (k_codes, grid), (beta, values) = keys[layer], fitted[layer]
                if layer in vq:
                    v_codes, v_lo, v_scale = vq[layer]
                else:
                    v_codes, v_lo, v_scale, _ = quantize_values(values, spec)
                cache.set_quantized(layer, seg, QuantEntries(spec, k_codes, grid[0], grid[1], v_codes, v_lo, v_scale,
                                                             beta, b.slots))


def _gptq_values(fitted: dict, hess: dict, spec) -> dict:
    """GPTQ-style value rounding for every refit layer, batched over the layers with the same entry count."""
    by_m: dict[int, list] = {}
    for layer in hess:
        by_m.setdefault(fitted[layer][1].shape[1], []).append(layer)
    out = {}
    for part in by_m.values():
        vals = torch.cat([fitted[layer][1] for layer in part])
        hs = torch.cat([hess[layer] for layer in part])
        c, lo, sc, _ = quantize_values_gptq(vals, hs, spec)
        h = fitted[part[0]][1].shape[0]
        for j, layer in enumerate(part):
            out[layer] = tuple(x[j * h:(j + 1) * h] for x in (c, lo, sc))
    return out


def quantize_block(cache, layer: int, seg: int, block: Block, spec) -> None:
    """Store a block as-is in ``spec`` (no refit): keys on the image's grid (kept if it has one), values per token."""
    k = block.k
    grid = block.grid if block.grid is not None else key_grid(k, spec)
    k_codes, _ = quantize_keys(k, grid, spec)
    v_codes, v_lo, v_scale, _ = quantize_values(block.v, spec)
    cache.set_quantized(layer, seg, QuantEntries(spec, k_codes, grid[0], grid[1], v_codes, v_lo, v_scale,
                                                 block.bias, block.slots))
