"""Closed-form least-squares fit of merged keys (the key fit of KTV-LSQ, an optional stage before the refit).

A merged entry stands for a cluster of tokens, but its mean key under-reads them: exp(q . mean) <= mean exp(q . k_i)
(Jensen), and the error depends on the query. The key fit re-solves each merged entry's key and bias so that its
logit q . k / sqrt(d) + b matches the log-sum-exp of its cluster's logits on reference queries -- per KV head, one
ridge least-squares system in the (d + 1) unknowns [k, b], pulled towards the merged key and bias.
"""

from __future__ import annotations

import torch

from .refit import draw_rows, solve_spd

LSQ_LAM = 1e-2  # ridge (towards the merged key and bias), relative to the mean diagonal of the queries' Gram matrix
LSQ_MAX_OVER = 5.0  # a fitted entry's logit may exceed the reference block's log mass by at most this on any row
LSQ_ROWS = 2048  # reference queries drawn per KV head (by refit weight)


def _nearest_entry(x0: torch.Tensor, x: torch.Tensor, gram: torch.Tensor) -> torch.Tensor:
    """[H, n] index of the compact entry (rows of ``x`` [H, m, d+1], as [key, bias]) nearest each reference entry
    (``x0`` [H, n, d+1]) in the reference queries' logit metric ``gram`` [H, d+1, d+1]: the mean squared logit
    difference over the queries."""
    gx = x @ gram  # [H, m, d+1]
    dist = (x * gx).sum(-1)[:, None, :] - 2 * (x0 @ gx.transpose(-1, -2))  # x0's own term is constant per row
    return dist.argmin(-1)


@torch.inference_mode()
def lsq_keys(before: dict, now: dict, weights: dict, ref, generator, dtype, frozen: dict | None = None,
             rows: int = LSQ_ROWS, lam: float = LSQ_LAM) -> dict:
    """Fit the keys and biases of the compact blocks ``now`` {layer: Block} to the blocks they were made from
    (``before``), per KV head:

    1. ``rows`` reference queries are drawn by refit weight (``weights`` {layer: [H, M]} over ``ref.queries``);
    2. every reference entry joins the compact entry nearest it in the queries' logit metric (its cluster);
    3. each entry with at least two members solves a ridge least-squares system: its logit should match the
       log-sum-exp of its members' logits, each row weighted by the cluster's share of the block's mass at that
       query (so the fit is tight where the entry is read);
    4. a solution is kept only if it fits its own target better than the merged key does, is finite, and is
       nowhere much louder than the whole reference block (``LSQ_MAX_OVER``: a wild key overflows the refit).

    ``frozen`` {layer: bool [k]}: entries that keep their key and bias (kept tokens); they still take members, so
    those do not distort the clusters of the entries being fit. Values are left to the refit.
    Returns {layer: (keys rounded to ``dtype`` [H, m, d], bias [H, m], values [H, m, d])}."""
    out = {}
    for layer in sorted(now):
        b0, b = before[layer], now[layer]
        dev = b0.k.device
        q, w = ref.queries(layer, dev), weights[layer]
        qs, _ = draw_rows(q, w, rows, generator)
        h, r, d = qs.shape
        a = torch.cat([qs * d ** -0.5, torch.ones(h, r, 1, device=dev)], -1)  # [H, R, d+1]: logit = a . [k, b]
        x0 = torch.cat([b0.k.float(), b0.bias.float()[..., None]], -1)  # [H, n, d+1] reference entries
        x = torch.cat([b.k.float(), b.bias.float()[..., None]], -1)  # [H, m, d+1] compact entries
        gram = a.transpose(-1, -2) @ a / r
        fz = frozen.get(layer) if frozen else None
        fz = torch.zeros(b.m, dtype=torch.bool, device=dev) if fz is None else fz.to(dev).bool()
        assign = _nearest_entry(x0, x, gram)  # [H, n]
        l0 = a @ x0.transpose(-1, -2)  # [H, R, n] reference logits
        shift = l0.amax(-1, keepdim=True)
        onehot = torch.zeros(h, b0.m, b.m, device=dev).scatter_(2, assign[..., None], 1.0)
        mass = (l0 - shift).exp() @ onehot  # [H, R, m] each cluster's mass per query
        has = onehot.sum(1) > 0  # [H, m]
        target = mass.clamp(min=1e-30).log() + shift
        target = torch.where(has[:, None, :], target, a @ x.transpose(-1, -2))  # no members: keep its logits
        sw = mass / mass.sum(-1, keepdim=True).clamp(min=1e-30)  # [H, R, m] the cluster's share of the block
        sw = sw / sw.mean(1, keepdim=True).clamp(min=1e-30)
        # only entries that some head gives at least two members, and that are not frozen, need a system: a
        # singleton's merged key already is its member
        need = ((onehot.sum(1) >= 2) & ~fz[None]).any(0).nonzero()[:, 0]  # [J]
        sol = x.clone()
        if len(need):
            swj, tj = sw[..., need], target[..., need]
            gj = torch.einsum("hrm,hri,hrj->hmij", swj, a, a) / r  # [H, J, d+1, d+1]
            rj = (swj * tj).transpose(1, 2) @ a / r  # [H, J, d+1]
            ridge = lam * gram.diagonal(dim1=-2, dim2=-1).mean(-1)[:, None, None, None]
            eye = torch.eye(d + 1, device=dev)
            sol[:, need] = solve_spd(gj + ridge * eye, (rj + ridge[..., 0] * x[:, need])[..., None])[..., 0]
        fitted = a @ sol.transpose(-1, -2)  # [H, R, m]
        err_new = (sw * (fitted - target) ** 2).sum(1).nan_to_num(float("inf"))  # [H, m]
        err_old = (sw * (a @ x.transpose(-1, -2) - target) ** 2).sum(1)
        over = (fitted - l0.logsumexp(-1, keepdim=True)).amax(1).nan_to_num(float("inf")) > LSQ_MAX_OVER
        keep = (fz[None] | ~has)[..., None] | (err_new > err_old)[..., None] | over[..., None]
        bad = ~torch.isfinite(sol).all(-1, keepdim=True)
        sol = torch.where(keep | bad, x, sol)
        out[layer] = (sol[..., :d].to(dtype).float(), sol[..., d], b.v.float())
    return out
