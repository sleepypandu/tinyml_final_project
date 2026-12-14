"""Build the frozen split manifests in splits/ (run once after downloading the data; commit the result).

    uv run python -I scripts/make_splits.py [--suites chartqa_textvqa,mmdu]

chartqa_textvqa: every ChartQA test chart and TextVQA validation image, 60/10/30 train/val/test by image key.
mmdu: the 110 MMDU benchmark dialogues (ids 0-109), 15/85 val/test by dialogue id; needs no data
(see ktv/eval/datasets/mmdu.py).
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # repo root, so `ktv` imports under python -I

from ktv.eval import splits  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--suites", default="chartqa_textvqa,mmdu")
    args = ap.parse_args()
    for suite in args.suites.split(","):
        if suite == "chartqa_textvqa":
            from ktv.eval.datasets.chartqa_textvqa import all_image_keys

            keys = all_image_keys()
            out = splits.assign(keys["chartqa"] + keys["textvqa"], (0.6, 0.1, 0.3), seed=0)
            path = splits.write_manifest(suite, out, fractions=[0.6, 0.1, 0.3], seed=0, unit="image key")
        elif suite == "mmdu":
            from ktv.eval.datasets.mmdu import make_splits

            out = make_splits()
            path = splits.write_manifest(suite, out, fractions=[0.0, 0.15, 0.85], seed=0, unit="dialogue id")
        else:
            raise SystemExit(f"unknown suite {suite}")
        print(path, {k: len(v) for k, v in out.items()})


if __name__ == "__main__":
    main()
