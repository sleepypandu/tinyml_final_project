"""Evaluate compression policies under hard caps on image KV memory.

Writes one JSON line per question per arm (``full`` and ``no_image`` references included) to ``<out>.jsonl``, one per
arm per step (memory, time, FLOPs) to ``<out>.steps.jsonl``, and the arguments to ``<out>.meta.json``. Summarize with
scripts/analyze_contrasts.py.

    # the held-out DRS cohort of docs/RESULTS.md (37 sessions of test images unused by sessions 0-74)
    uv run python -I scripts/evaluate.py --split test --n-sessions 37 --fresh-after 75 \\
        --policies ktv,attention_matching,h2o --out results/my_run

    # MMDU, NLL and KL only (no generation), the first 24 test dialogues
    uv run python -I scripts/evaluate.py --suite mmdu --split test --n-sessions 0 --stop 24 \\
        --max-new-tokens 0 --policies ktv,attention_matching --out results/my_mmdu

Suites:
* ``chartqa_textvqa`` (DRS sessions): 8 images per session, half ChartQA, half TextVQA, shown one per turn; the
  question about image j is asked right after image j + 3 arrives (``--interleave``), or at the end.
* ``mmdu``: the MMDU benchmark's multi-turn, multi-image dialogues with long reference answers.

Every question records the reference answer's teacher-forced NLL and the KL from the uncompressed cache along it;
``--max-new-tokens 0`` skips generation (NLL and KL only; no score).
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # repo root, so `ktv` imports under python -I

from ktv.runtime.env import cap_mps_memory, default_device, release_memory  # noqa: E402

cap_mps_memory()

import argparse  # noqa: E402
import dataclasses  # noqa: E402
import json  # noqa: E402
import time  # noqa: E402

import torch  # noqa: E402

from ktv import models, policies  # noqa: E402
from ktv.compression.bank import QueryBank  # noqa: E402
from ktv.eval.protocol import Arm, run_session  # noqa: E402

DEFAULT_POLICIES = "ktv,attention_matching,h2o"


def build_sessions(args):
    if args.suite == "chartqa_textvqa":
        from ktv.eval.datasets.chartqa_textvqa import build_sessions

        if not args.fresh_after:
            return build_sessions(args.n_sessions, args.n_images, args.seed, split=args.split, lag=args.interleave)
        # a held-out cohort: sessions built only from images that the first FRESH_AFTER sessions do not use
        used = build_sessions(args.fresh_after, args.n_images, args.seed, split=args.split, lag=args.interleave)
        exclude = frozenset(p.key for s in used for p in s.pictures)
        sessions = build_sessions(args.n_sessions, args.n_images, args.seed, exclude=exclude, split=args.split,
                                  lag=args.interleave)
        tag = f"-s{args.seed}-fresh{args.fresh_after}-"
        return [dataclasses.replace(s, session_id=s.session_id.replace(f"-s{args.seed}-", tag)) for s in sessions]
    if args.suite == "mmdu":
        from ktv.eval.datasets.mmdu import build_sessions

        return build_sessions(args.n_sessions or None, args.split, args.seed, max_images=args.n_images)
    raise SystemExit(f"unknown suite {args.suite}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--suite", default="chartqa_textvqa", choices=["chartqa_textvqa", "mmdu"])
    ap.add_argument("--split", default="val", choices=["train", "val", "test"])
    ap.add_argument("--n-sessions", type=int, default=8, help="0: every session of the split (mmdu)")
    ap.add_argument("--n-images", type=int, default=None,
                    help="images per session (default 8; mmdu: stop each dialogue before the turn that would exceed "
                         "it, default all)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--start", type=int, default=0, help="skip the first START sessions (resume, shards)")
    ap.add_argument("--stop", type=int, default=None,
                    help="stop before session STOP (shards: --start/--stop of the same --n-sessions, since the "
                         "sessions depend on --n-sessions)")
    ap.add_argument("--fresh-after", type=int, default=0, metavar="N",
                    help="chartqa_textvqa: build the sessions from images not in the first N sessions of the same "
                         "seed and split (a held-out cohort; session ids get '-freshN-')")
    ap.add_argument("--interleave", type=int, default=3, metavar="LAG",
                    help="chartqa_textvqa: ask about image j after image j + LAG")
    ap.add_argument("--policies", default=DEFAULT_POLICIES,
                    help="comma-separated (ktv.policies; legacy names from results/ also work); empty: only full and "
                         "no_image")
    ap.add_argument("--caps", default="0.03125,0.0625", help="fractions of the session's 16-bit image KV")
    ap.add_argument("--bank-size", type=int, default=1024, help="synthetic reference queries")
    ap.add_argument("--max-new-tokens", type=int, default=None,
                    help="answer tokens generated (default 16; mmdu 128); 0: no generation, NLL and KL only")
    ap.add_argument("--timed", action="store_true", help="synchronized stage timings (slower)")
    ap.add_argument("--flops", action="store_true", help="count compression FLOPs (slower)")
    ap.add_argument("--unpacked", action="store_true", help="store dequantized values (accuracy-only debugging)")
    ap.add_argument("--model", default=models.DEFAULT_MODEL)
    ap.add_argument("--max-image-tokens", type=int, default=512)
    ap.add_argument("--device", default=default_device())
    ap.add_argument("--dtype", default="bfloat16")
    ap.add_argument("--out", default=None, help="output stem (default results/<suite>-<split>-<timestamp>)")
    args = ap.parse_args()
    if args.n_images is None and args.suite != "mmdu":
        args.n_images = 8
    if args.max_new_tokens is None:
        args.max_new_tokens = 128 if args.suite == "mmdu" else 16

    names = [p for p in args.policies.split(",") if p]
    caps = [float(c) for c in args.caps.split(",")]
    made = [policies.make(n).name for n in names]  # fail fast on typos
    if len(set(made)) < len(made):
        raise SystemExit(f"two policies share a name: {made}")
    stem = Path(args.out or f"results/{args.suite}-{args.split}-{time.strftime('%Y%m%d-%H%M%S')}")
    stem.parent.mkdir(parents=True, exist_ok=True)
    answers, steps_path, meta_path = (Path(f"{stem}{ext}") for ext in (".jsonl", ".steps.jsonl", ".meta.json"))

    sessions = build_sessions(args)[args.start:args.stop]  # before the model: the data-loading peak doesn't overlap it
    print(f"{len(sessions)} {args.suite}/{args.split} sessions, {sum(len(s.questions) for s in sessions)} questions; "
          f"policies {made} at caps {caps} -> {answers}")

    adapter = models.load(args.model, args.device, getattr(torch, args.dtype), args.max_image_tokens)
    bank = QueryBank.synthetic(adapter, size=args.bank_size, seed=0, max_offset=256) if names else None

    def arms():
        out = []
        for n in names:
            uncapped = getattr(policies.make(n), "uncapped", False)  # memory independent of the cap: run once
            out += [Arm(policies.make(n), cap) for cap in (caps[:1] if uncapped else caps)]
        return out

    meta_path.write_text(json.dumps({"args": vars(args), "model": args.model}, indent=1))
    t0 = time.perf_counter()
    with answers.open("a") as fa, steps_path.open("a") as fs:
        for i, session in enumerate(sessions):
            rows, steps = run_session(adapter, session, arms(), bank, args.max_new_tokens, packed=not args.unpacked,
                                      timed=args.timed, count_flops=args.flops)
            fa.writelines(json.dumps(dataclasses.asdict(r)) + "\n" for r in rows)
            fs.writelines(json.dumps(dataclasses.asdict(s)) + "\n" for s in steps)
            fa.flush()
            fs.flush()
            release_memory()
            el = time.perf_counter() - t0
            print(f"session {i + 1}/{len(sessions)}  {el:.0f}s elapsed, "
                  f"~{el / (i + 1) * (len(sessions) - i - 1):.0f}s left", flush=True)


if __name__ == "__main__":
    main()
