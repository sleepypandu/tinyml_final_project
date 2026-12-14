"""Paired contrasts of arms against a reference arm (the significance tests in docs/RESULTS.md).

    uv run python -I scripts/analyze_contrasts.py results/heldout/all.jsonl --ref attention_matching --metric kl
    uv run python -I scripts/analyze_contrasts.py results/mmdu/shard*.jsonl --ref attention_matching --metric kl

Rows are matched by (session, ask index). For each arm and budget level (the arm-name suffix after "@"), it reports:
- the arm's mean on the questions in scope;
- Δ vs the reference at the same level, with a 95 % paired bootstrap CI over sessions (10,000 resamples, seed 0);
- ΔNLL vs full and KL from full.

Scope: ``--scope old`` (default) means questions about older images (images_after ≥ 1); ``all`` means every
question. Metric: ``score`` (the native score, the default), ``nll`` (per-token NLL of the reference answer) or
``kl`` (per-token KL from the uncompressed cache along the reference answer); lower is better for both. Arm names
written by older versions of the code are mapped to the current names (``ktv.policies.LEGACY_NAMES``).
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # repo root, so `ktv` imports under python -I

from ktv.policies import LEGACY_NAMES  # noqa: E402

N_BOOT = 10_000


def current_name(policy: str) -> str:
    name, at, level = policy.partition("@")
    return LEGACY_NAMES.get(name, name) + at + level


def load(paths):
    rows = {}
    for p in paths:
        for line in open(p):
            r = json.loads(line)
            rows[(current_name(r["policy"]), r["session_id"], r["ask_index"])] = r
    return rows


def boot(diffs: dict, seed: int = 0):
    """diffs: session -> list of per-question differences. Question-weighted mean and percentile CI."""
    keys = sorted(diffs)
    tot = sum(sum(v) for v in diffs.values())
    n = sum(len(v) for v in diffs.values())
    rng = random.Random(seed)
    sums = [(sum(diffs[k]), len(diffs[k])) for k in keys]
    est = []
    for _ in range(N_BOOT):
        s = c = 0
        for _ in keys:
            a, b = sums[rng.randrange(len(keys))]
            s += a
            c += b
        est.append(s / c)
    est.sort()
    return tot / n, est[int(0.025 * N_BOOT)], est[int(0.975 * N_BOOT) - 1], n, len(keys)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("files", nargs="+")
    ap.add_argument("--ref", required=True, help="reference policy name without the @level suffix")
    ap.add_argument("--scope", default="old", choices=["old", "all"])
    ap.add_argument("--metric", default="score", choices=["score", "nll", "kl"])
    args = ap.parse_args()
    rows = load(args.files)
    full = {(s, a): r for (p, s, a), r in rows.items() if p == "full"}
    keys = [k for k, r in full.items() if args.scope == "all" or r["images_after"] >= 1]
    args.ref = LEGACY_NAMES.get(args.ref, args.ref)
    arms = sorted({p for p, _, _ in rows if p not in ("full", "no_image")})
    levels = sorted({p.split("@", 1)[1] for p in arms if "@" in p}, key=float)

    def val(p, k):
        r = rows.get((p, *k))
        if r is None:
            return None
        return r[args.metric]

    print(f"{len(keys)} questions in scope ({args.scope}), metric {args.metric}, reference {args.ref}; "
          f"{len({s for s, _ in keys})} sessions")
    for name in ["full", "no_image"]:
        xs = [val(name, k) for k in keys]
        print(f"{name:<34} {'':>8} {sum(xs) / len(xs):8.4f}")
    for lv in levels:
        ref = f"{args.ref}@{lv}"
        print(f"\n--- {lv} ---")
        for p in [a for a in arms if a.endswith("@" + lv)]:
            ks = [k for k in keys if val(p, k) is not None]
            if not ks:
                continue
            mean = sum(val(p, k) for k in ks) / len(ks)
            dn = [rows[(p, *k)]["nll"] - full[k]["nll"] for k in ks]
            kl = [rows[(p, *k)]["kl"] for k in ks if rows[(p, *k)]["kl"] >= 0]
            line = f"{p:<34} n={len(ks):<5} {mean:8.4f}  ΔNLL {sum(dn) / len(dn):+.4f}  KL {sum(kl) / max(1, len(kl)):.4f}"
            if p != ref and all(val(ref, k) is not None for k in ks):
                diffs = defaultdict(list)
                for k in ks:
                    diffs[k[0]].append(val(p, k) - val(ref, k))
                e, lo, hi, _, _ = boot(diffs)
                line += f"  Δ vs {args.ref} {e:+.4f} [{lo:+.4f}, {hi:+.4f}]"
            print(line)


if __name__ == "__main__":
    main()
