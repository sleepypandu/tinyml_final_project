"""Summarize scripts/evaluate.py results: accuracy and answer NLL per policy against the uncompressed cache, with
session-level bootstrap CIs, image memory, the cap check, and (from the matching .steps.jsonl) measured cache
bytes, compression time and FLOPs per step, and question latency (with --timed).

    uv run python -I scripts/analyze.py [results/a.jsonl [results/b.jsonl ...]]   (default: the latest file)

With several files, keep the first copy of a policy/question pair. This supports disjoint session shards and
combining a run's controls with another run's arms on the same sessions. Arm names written by older versions of the
code (the committed results) are shown under their current names.

The first table covers every question: the dataset's score, answer NLL and the KL from the uncompressed cache along
the reference answer, each as a paired difference from ``full`` with a 95% session-bootstrap CI; for long answers
(MMDU) also ROUGE-L agreement with ``full``'s own generation. The diagnostic tables follow.

"Diagnostic" questions are those the full cache gets right and the no-image control gets wrong (score >= 0.5 counts
as right). "Older" images are every image but the session's last one.
"""

import glob
import json
import random
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # repo root, so `ktv` imports under python -I


def mean(xs) -> float:
    xs = list(xs)
    return sum(xs) / len(xs) if xs else float("nan")


def current_name(policy: str) -> str:
    """Arm names written by older versions of the code, mapped to the current ones (``ktv.policies``)."""
    from ktv.policies import LEGACY_NAMES

    name, at, level = policy.partition("@")
    return LEGACY_NAMES.get(name, name) + at + level


def load_rows(paths: list[str]) -> list[dict]:
    rows, seen = [], set()
    for path in paths:
        with open(path) as source:
            for line in source:
                row = json.loads(line)
                row["policy"] = current_name(row["policy"])
                key = row["policy"], row["session_id"], row["item_id"]
                if key not in seen:
                    seen.add(key)
                    rows.append(row)
    return rows


def main() -> None:
    runs = [p for p in glob.glob("results/*.jsonl") if not p.endswith(".steps.jsonl")
            and not Path(p).name.startswith("bench-")]
    if not sys.argv[1:] and not runs:
        sys.exit("no results/*.jsonl: pass the evaluate.py output file(s)")
    paths = sys.argv[1:] or [max(runs, key=lambda p: Path(p).stat().st_mtime)]  # the newest run
    path = " + ".join(paths)
    rows = load_rows(paths)
    policies = list(dict.fromkeys(r["policy"] for r in rows))  # in run order

    def key(r):
        return r["session_id"], r["item_id"]

    by = {p: {key(r): r for r in rows if r["policy"] == p} for p in policies}
    if not {"full", "no_image"} <= set(by):
        sys.exit("needs both the 'full' and 'no_image' policies in the file")
    keys = list(by["full"])
    diag = [k for k in keys if by["full"][k]["source"] != "mmdu"  # long answers: no right / wrong
            and by["full"][k]["score"] >= 0.5 and 0 <= by["no_image"][k]["score"] < 0.5]
    old = [k for k in diag if by["full"][k]["images_after"] >= 1]
    newest = [k for k in diag if by["full"][k]["images_after"] == 0]

    by_session = defaultdict(list)
    for k in old:
        by_session[k[0]].append(k)
    sessions = list(by_session)

    def ci_vs_full(p: str, n_boot: int = 2000) -> tuple[float, float]:
        """95% CI of the accuracy difference vs. full on `old`, resampling whole sessions."""
        if not sessions:
            return float("nan"), float("nan")
        rng = random.Random(0)
        diffs = []
        for _ in range(n_boot):
            sample = [k for s in (rng.choice(sessions) for _ in sessions) for k in by_session[s]]
            diffs.append(mean(by[p][k]["score"] - by["full"][k]["score"] for k in sample))
        diffs.sort()
        return diffs[int(0.025 * n_boot)], diffs[int(0.975 * n_boot)]

    print(f"{path}: {len({k[0] for k in keys})} sessions, {len(keys)} questions, {len(diag)} diagnostic "
          f"({len(old)} about older images, {len(newest)} about the last one)")
    all_questions(by, policies, keys)
    image_age(by, policies, keys)
    if not diag:
        print("\nno diagnostic questions (e.g. long-answer suites, or no generation): skipping the diagnostic tables")
        steps_summary(paths)
        return

    def image_share(r: dict) -> float:
        """Image memory when the question was asked (the measured ``image_bytes``: images, plus any pool, which for
        the text-pooling policies also holds merged text), as a share of the images' 16-bit size (the no-image
        control at the same question holds exactly the uncompressed text)."""
        text = by["no_image"][key(r)]["kv_bytes"]
        if r["policy"] in ("full", "no_image"):
            return (r["kv_bytes"] - text) / (r["full_kv_bytes"] - text)
        return r["image_bytes"] / (r["full_kv_bytes"] - text)

    print(f"\n{'policy':<46} {'KV kept':>7} {'img mem':>8} {'img max':>8} {'acc all':>8} {'acc old':>8} "
          f"{'Δ old vs full [95% CI]':>23} {'ΔNLL old':>9} {'acc last':>9}")
    for p in policies:
        rs = list(by[p].values())
        kv = mean(r["kv_bytes"] / r["full_kv_bytes"] for r in rs)
        shares = [image_share(r) for r in rs]
        acc_all = mean(by[p][k]["score"] for k in diag)
        acc_old = mean(by[p][k]["score"] for k in old)
        lo, hi = ci_vs_full(p)
        delta = f"{acc_old - mean(by['full'][k]['score'] for k in old):+.2f} [{lo:+.2f}, {hi:+.2f}]"
        dnll = mean(by[p][k]["nll"] - by["full"][k]["nll"] for k in old)
        acc_new = mean(by[p][k]["score"] for k in newest)
        print(f"{p:<46} {kv:>7.3f} {mean(shares):>8.3f} {max(shares):>8.3f} {acc_all:>8.2f} {acc_old:>8.2f} "
              f"{delta:>23} {dnll:>+9.2f} {acc_new:>9.2f}")
    print("KV kept = whole cache when asked; img mem / img max = mean / largest image memory when asked (share of the"
          " images' 16-bit size; pool policies count the whole pool, pooled text included); acc all = all diagnostic"
          " questions; acc last = about the session's last image")

    arms = [p for p in policies if any(r.get("cap_peak", -1) >= 0 for r in by[p].values())]
    if arms:
        print(f"\n{'policy':<46} {'cap peak':>9}")
        for p in arms:
            print(f"{p:<46} {max(r['cap_peak'] for r in by[p].values()):>9.3f}")
        print("cap peak = the largest image memory / cap after any step of any session (<= 1: the cap held)")

    ages = sorted({by["full"][k]["images_after"] for k in diag})
    print("\naccuracy on diagnostic questions by images after the asked-about one in the session:")
    print(f"{'policy':<46} " + " ".join(f"{a:>6}" for a in ages))
    print(f"{'(n)':<46} " + " ".join(f"{sum(by['full'][k]['images_after'] == a for k in diag):>6}" for a in ages))
    for p in policies:
        cells = [mean(by[p][k]["score"] for k in diag if by["full"][k]["images_after"] == a) for a in ages]
        print(f"{p:<46} " + " ".join(f"{c:>6.2f}" for c in cells))

    if any(r.get("em", -1) >= 0 for r in rows):
        print(f"\n{'policy':<46} {'MMQA EM':>8} {'MMQA F1':>8}  (all questions)")
        for p in policies:
            rs = [r for r in by[p].values() if r.get("em", -1) >= 0]
            print(f"{p:<46} {mean(r['em'] for r in rs):>8.3f} {mean(r['score'] for r in rs):>8.3f}")

    if any(r.get("ttft", -1) >= 0 for r in rows):
        print(f"\n{'policy':<46} {'TTFT ms':>8} {'TPOT ms':>8}  (question prefill / per answer token)")
        for p in policies:
            rs = list(by[p].values())
            print(f"{p:<46} {1e3 * mean(r['ttft'] for r in rs if r['ttft'] >= 0):>8.1f} "
                  f"{1e3 * mean(r['tpot'] for r in rs if r['tpot'] >= 0):>8.1f}")
        print("single cold measurements right after each step's compression; use scripts/bench_latency.py (warm "
              "medians) for latency claims")

    steps_summary(paths)


def paired_ci(by_session: dict, diff, n_boot: int = 2000) -> tuple[float, float, float]:
    """Mean of ``diff(key)`` over every key, and its 95% CI resampling whole sessions ({session: [keys]})."""
    sessions = [s for s in by_session if by_session[s]]
    point = mean(diff(k) for s in sessions for k in by_session[s])
    if len(sessions) < 2:
        return point, float("nan"), float("nan")
    rng = random.Random(0)
    per = {s: [diff(k) for k in by_session[s]] for s in sessions}
    boots = []
    for _ in range(n_boot):
        draw = [rng.choice(sessions) for _ in sessions]
        boots.append(sum(sum(per[s]) for s in draw) / sum(len(per[s]) for s in draw))
    boots.sort()
    return point, boots[int(0.025 * n_boot)], boots[int(0.975 * n_boot)]


def all_questions(by: dict, policies: list[str], keys: list) -> None:
    """Every question, paired with ``full``: score, answer NLL, KL from full, and agreement with full's answer."""
    from ktv.eval.metrics import rouge_l

    by_session = defaultdict(list)
    for k in keys:
        by_session[k[0]].append(k)
    full = by["full"]
    scored = all(full[k]["score"] >= 0 for k in keys)
    long_form = any(full[k]["source"] == "mmdu" for k in keys) and scored

    def fmt(t):
        return f"{t[0]:+.3f} [{t[1]:+.3f}, {t[2]:+.3f}]"

    print(f"\nall {len(keys)} questions, paired with full (95% session-bootstrap CIs):")
    print(f"{'policy':<46} {'n':>5} {'budget%':>7} {'score':>6} {'Δscore vs full':>24} {'ΔNLL vs full':>24} {'KL from full':>12}"
          + (f" {'ROUGE-L vs full ans':>19}" if long_form else ""))
    for p in policies:
        ks = [k for k in keys if k in by[p]]
        bs = {s: [k for k in v if k in by[p]] for s, v in by_session.items()}
        sc = mean(by[p][k]["score"] for k in ks) if scored else float("nan")
        dscore = fmt(paired_ci(bs, lambda k, p=p: by[p][k]["score"] - full[k]["score"])) if scored else "n/a"
        dnll = fmt(paired_ci(bs, lambda k, p=p: by[p][k]["nll"] - full[k]["nll"]))
        kls = [by[p][k].get("kl", -1) for k in ks]
        kl = mean(x for x in kls if x >= 0) if any(x >= 0 for x in kls) else float("nan")
        fraction_by_session = {k[0]: by[p][k].get("budget_frac", -1) for k in ks}
        fractions = fraction_by_session.values()
        budget = 100 * mean(fractions) if fractions and min(fractions) >= 0 else float("nan")
        line = f"{p:<46} {len(ks):>5} {budget:>7.2f} {sc:>6.3f} {dscore:>24} {dnll:>24} {kl:>12.4f}"
        if long_form:
            line += f" {mean(rouge_l(by[p][k]['pred'], full[k]['pred']) for k in ks):>19.3f}"
        print(line)
    print("budget% = the arm's image budget as a share of the session's 16-bit image KV (mean over sessions); "
          "score = the dataset's metric (MMDU: ROUGE-L F1 vs the reference turn); NLL / KL are per reference token, "
          "teacher-forced; KL = KL(full || policy) on full's top-64 tokens + a tail bucket")


def image_age(by: dict, policies: list[str], keys: list) -> None:
    """Score explicitly grounded MMDU questions by arrivals before the question."""
    groups = defaultdict(list)
    for key in keys:
        row = by["full"][key]
        if row["source"] == "mmdu" and row["score"] >= 0 and 0 < row["picture"] <= row["asked_after"]:
            groups[row["asked_after"] - row["picture"]].append(key)
    if not groups:
        return
    print("\nAll-question score by images between the first referenced image and the question:")
    ages = sorted(groups)
    print(f"{'policy':<46} " + " ".join(f"{age:>6}" for age in ages))
    print(f"{'(n)':<46} " + " ".join(f"{len(groups[age]):>6}" for age in ages))
    for policy in policies:
        means = [mean(by[policy][key]["score"] for key in groups[age] if key in by[policy]) for age in ages]
        print(f"{policy:<46} " + " ".join(f"{value:>6.3f}" for value in means))


def steps_summary(paths: list[str]) -> None:
    def steps_file(path: str) -> Path:
        return Path(path[: -len(".jsonl")] + ".steps.jsonl" if path.endswith(".jsonl") else path + ".steps.jsonl")

    steps = [json.loads(line) for path in paths if steps_file(path).exists() for line in open(steps_file(path))]
    for s in steps:
        s["policy"] = current_name(s["policy"])
    if steps:
        print(f"\n{'policy':<46} {'img MiB':>8} {'max MiB':>8} {'cache MiB':>9} {'dev MiB':>8} {'comp s/step':>11} "
              f"{'GFLOP/step':>10}")
        for p in dict.fromkeys(s["policy"] for s in steps):
            ss = [s for s in steps if s["policy"] == p]
            comp = mean(sum(v for k, v in s["seconds"].items() if k == "compress") for s in ss)
            fl = [s["flops"].get("compress", 0) for s in ss if s["flops"]]
            print(f"{p:<46} {mean(s['image_bytes'] for s in ss) / 2**20:>8.2f} "
                  f"{max(s['image_bytes'] for s in ss) / 2**20:>8.2f} {mean(s['tensor_bytes'] for s in ss) / 2**20:>9.2f} "
                  f"{mean(s['device_bytes'] for s in ss) / 2**20:>8.0f} "
                  f"{comp if any(s['seconds'] for s in ss) else float('nan'):>11.2f} "
                  f"{mean(fl) / 1e9 if fl else float('nan'):>10.1f}")
        print("per arm step (after compression): image KV (mean / max), every cache tensor, allocator bytes in use; "
              "compression seconds (--timed) and FLOPs (--flops)")


if __name__ == "__main__":
    main()
