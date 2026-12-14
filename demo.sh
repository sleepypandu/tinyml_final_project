#!/usr/bin/env bash
# The KTV live demo in one command: installs what it needs, downloads the model on the first run (~7.5 GB), warms up,
# then opens http://127.0.0.1:7860 in your browser. Extra flags go to the demo (e.g. ./demo.sh --tiny); see docs/DEMO.md.
set -euo pipefail
cd "$(dirname "$0")"
if ! command -v uv >/dev/null; then
  echo "uv is missing. Install it with:  brew install uv   (or: curl -LsSf https://astral.sh/uv/install.sh | sh)" >&2
  exit 1
fi
echo "==> [1/3] Python packages (first run: a few hundred MB, a few minutes on a fast connection)"
uv sync --extra demo
echo "==> [2/3] Model (first run: downloads ~7.5 GB, with progress bars), then a warm-up of about a minute"
echo "==> [3/3] The page opens in your browser when ready (http://127.0.0.1:7860, or the next free port). Stop with Ctrl-C."
exec uv run --extra demo python -I scripts/demo.py "$@"
