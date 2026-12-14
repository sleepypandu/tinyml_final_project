# Running the KTV demo

The demo is a local web page where you chat with Qwen2.5-VL-3B about pictures you share one at a time. Every
question is answered side by side by:

- **Uncompressed**: the model with its full cache (the reference);
- **KTV**: the same model, with every picture's KV cache compressed under a memory cap by the final method;
- optionally, in the same storage and under the same cap, the two baselines of the experiments: **Attention
  Matching** and **H2O**.

You can move the memory cap during the conversation and see, per picture and layer, which parts of the picture
each stored entry stands for.

Code: `scripts/demo.py` (the page), `ktv/demo/` (the sessions behind it), `demo.sh` (the one-command launcher).

## What it runs

The demo runs the experiments' own code, not a re-implementation: every compressed cache is a `ktv.runtime.Runner`
over the packed `KVCache`, compressed by a policy taken from the policy registry and called the way
`ktv/eval/protocol.py` calls it (`Policy.on_step` after each picture, with the picture's own queries at ingest and the
synthetic `QueryBank` of 1,024 question-blind queries).

| side | registered policy | what it does |
| --- | --- | --- |
| KTV | `ktv` | the method ([METHOD.md](METHOD.md)): per layer, score entries by the attention they get from question-blind reference queries; evict the lowest-scoring half of what must go; keep the top quarter of the picture's share unmerged; k-means-merge the rest; 3-bit keys; closed-form refit of every entry's attention weight and value; 2-bit values |
| Attention Matching | `attention_matching` | keep the top-scoring entries, evict the rest, then the same refit (our implementation of Zweiger et al.'s fit) |
| H2O | `h2o` | keep the top-scoring entries, no fit (H2O / SnapKV adapted to question-blind compression) |

All three use equal shares per picture, fewer entries in the first 10 of the 36 layers, and the same k3v2i storage.
The compressed caches never see a question before compressing a picture.

## What you need

- A Linux machine with an NVIDIA GPU, or an Apple-silicon Mac (M1 or later) with **16 GB of RAM or more** (it runs
  on the Mac GPU, MPS, in bf16). The model takes about 7.5 GB; the caches add a few hundred MB at most. On a 16 GB
  Mac, quit heavy apps first (other browser windows, IDEs, Docker). The demo refuses to start on a Mac with less
  than 16 GB.
- About 8 GB of disk for the model.
- Internet on the first run, for the packages and the model. After that it runs offline.
- [uv](https://docs.astral.sh/uv/), the Python package manager the repo uses: `brew install uv` (or
  `curl -LsSf https://astral.sh/uv/install.sh | sh`).

## Run it

```bash
git clone --depth 1 --filter=blob:none --no-checkout -b main https://github.com/sleepypandu/tinyml_final_project.git
cd tinyml_final_project
git sparse-checkout set --no-cone '/*' '!/results/'
git checkout main
./demo.sh
```

These commands fetch the code without the experiment outputs in `results/` (a few MB instead of hundreds). For
everything, use `git clone https://github.com/sleepypandu/tinyml_final_project.git`. If you already have a clone:
`git fetch && git checkout main && git pull`, then `./demo.sh`.

`demo.sh` prints each step as it goes: it installs the Python packages (`uv sync --extra demo`), downloads the model
on the first run (about 7.5 GB, 5–15 minutes), runs a warm-up (two drawn charts, under a minute) so your first
question is not slow, and opens **http://127.0.0.1:7860** in your browser (or the next free port, if another app holds 7860). Stop it with Ctrl-C.

To try the interface without the model, use `./demo.sh --tiny`: a tiny random model on the CPU, ready in seconds,
whose answers are noise.

Options (pass them to `demo.sh`):

| flag | default | what it does |
| --- | --- | --- |
| `--cap` | `1/32` | the starting cap: 1/32, 1/16, 1/8, 1/4, 1/2 or 1/1 of the pictures' 16-bit memory |
| `--max-new-tokens` | 32 | longest answer, in tokens (greedy decoding) |
| `--port` | 7860, or the next free port | if another app holds 7860 (VS Code often does), the demo picks the next free one and says so; give a port to use exactly that one |
| `--host` | 127.0.0.1 | `0.0.0.0` to open it to other machines on your network |
| `--device` | `cuda` if there is an NVIDIA GPU, else `mps` on a Mac, else `cpu` | `cpu` is about 100× slower |
| `--no-warmup` | off | skip the warm-up run |
| `--no-browser` | off | do not open a browser tab when ready (for a remote machine) |
| `--tiny` | off | the tiny random model (interface only) |

`demo.sh` is the same as `uv run --extra demo python -I scripts/demo.py` after a `uv sync --extra demo`. Once the
model is downloaded you can force offline mode with `HF_HUB_OFFLINE=1 ./demo.sh`.

### Memory

- **The Mac's GPU memory cap.** PyTorch may take up to `PYTORCH_MPS_HIGH_WATERMARK_RATIO` × the Mac's recommended
  working set (about 2/3 of its RAM). The demo sets it to 1.0: about 10.7 GB on a 16 GB Mac. Set the variable
  yourself to override it.
- **One conversation at a time.** A conversation's caches are freed when you click *New conversation*, reload the
  page or close the tab. Opening the demo in a second tab closes the first tab's conversation.

## Using it

1. **Share pictures.** Upload or paste one (*Your picture* → *Share picture*), click a picture in the sample
   gallery, or use **Share all samples in order** to load all eight. Each shared picture is compressed as it
   arrives, with progress shown as each cache finishes. Questions typed meanwhile wait their turn. A conversation
   holds at most 12 pictures (the uncompressed cache keeps every one at 16 bits).
2. **Ask.** Type a question about any picture you shared, or pick one from **Questions** (they appear once a sample
   is shared). Every cache answers, greedily, and the table shows each answer, its time in seconds, whether it says
   what the uncompressed cache says, and, for sample questions with short answers, whether it matches the
   benchmark's reference. **Short answers** (on by default) adds the benchmark's "Answer the question using a single
   word or phrase."
3. **Move the cap.** *Picture memory cap* goes from 1/32 (the experiments' main cap, about 3 % of the pictures'
   16-bit memory) to 1/1 (everything kept). See "The cap" below for what moving it does.
4. **See what is kept.** Pick a picture and a layer. The maps show, per cache, which 28-pixel patches each stored
   entry stands for (see "The region maps").
5. **Compare with** (collapsed panel) turns the two baselines on or off, from the next new conversation. Fewer
   caches make each picture and answer faster.
6. **New conversation** (or the chat's trash icon) clears everything.

*Per-picture details* lists each picture's memory share and the share of its tokens each cache keeps. *About this
demo* summarizes the method and the accounting.

### The cap

The cap is a share of what the pictures held take uncompressed (16-bit), so it grows with each picture. It covers
the pictures only; the conversation's text stays at 16 bits in every cache.

- **A new picture** is compressed once, from its full cache, to the cap. The pictures already held keep what they
  have.
- **Lowering the cap** re-compresses every picture held above it, from what is stored (RAM only: what was merged or
  evicted earlier is gone).
- **Raising the cap** cannot regrow anything, for the same reason: the pictures held keep what they have, and the
  new cap applies to pictures shared afterwards. The chat says so when you raise it.
- **A cap too small** to give every layer of a picture at least one entry is refused, with the smallest cap that
  would work.

Memory is **measured** on each cache (`KVCache.tensor_bytes`: every stored tensor, with the codes packed): key and
value codes, value scales, each entry's per-head weight and position, and each picture's key grid. The pictures'
part is the total minus the text. This is the measure the experiments check the cap on; it equals the bytes the
policies plan with.

How this differs from the experiments: they know a session's eight pictures in advance and fix the budget at the
cap times all of them, so early pictures start larger and are re-compressed as later ones arrive. A live chat
cannot know what comes next, so here each picture is compressed once to the cap when it arrives. With the same
pictures at the end, the shares are the same; the early pictures went through fewer re-compressions. Also, each
cache here keeps its own answers in its history, while the experiments feed the reference answers (teacher
forcing).

### The region maps

Each picture becomes a grid of tokens, one per 28-pixel patch (after the vision encoder's 2×2 merge). For one layer
of one cache, the map outlines the patches each stored entry stands for as one region:

- **Regions** tints each entry's patches its own color; **Mosaic** paints each entry the average color of its
  patches. Darkened patches were **evicted**: no stored entry stands for them.
- A **single-patch region** is an entry kept unmerged (or a k-means cluster of one). In KTV and Attention Matching it
  is not the original token: its key is stored at 3 bits and its attention weight and value were re-solved by the
  refit, then the value stored at 2 bits. In H2O it is the original token at 3/2 bits.
- A **larger region** is a merged entry (KTV only): its key and value come from its members' means (plain at a picture's first
  compression, weighted by the mass each member stands for after), re-placed at the position of the member closest to the cluster's center, then quantized and refit like every
  other entry.
- Which merged entry a token belongs to is exact: the demo replays each merge's k-means with a copy of the policy's
  random generator and accepts the replay only if it reproduces the merge's output; otherwise that layer falls back
  to the nearest merged key (`ktv/demo/tracking.py`). The tracking only reads: compression is bit-identical with or
  without it (`tests/test_demo.py`).
- The first 10 layers keep about a third as many entries as the others, so their maps are coarser.

## A short script for presenting

1. Click **Share all samples in order** at 1/32. While it compresses, explain that each picture's cache is
   compressed when it arrives, to about 3 % of its size, without knowing the questions.
2. Ask a sample question about an early picture, such as a number on a chart. Compare the answers with the
   uncompressed cache and the reference.
3. Open the maps for that picture: KTV keeps merged regions plus a few single patches; Attention Matching and H2O
   keep single patches and darken the rest.
4. Start a new conversation at 1/8, share a few samples, then move the cap down to 1/32 and ask again, to show what
   re-compressing does to answers.

## The sample pictures

The eight sample pictures (`scripts/demo_samples/`) and their questions are one session from the benchmarks'
public evaluation splits: five photos from TextVQA (validation; the images come from Open Images) and three charts
from ChartQA (validation). They remain under those datasets' licenses. `samples.json` lists each picture's source and
item id.

## Other machines

- **Running it on a remote GPU box and viewing it on your laptop:** start it there with `./demo.sh --no-browser`,
  then on the laptop run `ssh -L 7860:127.0.0.1:7860 <user>@<host>` and open http://127.0.0.1:7860.
- **On a GPU shared with other jobs:** the demo needs about 8–9 GB of GPU memory; check there is room first.

## Limitations

- **Speed.** Every cache hears the whole conversation, so a picture is read once per cache (up to four times) and
  each question is answered up to four times. On an NVIDIA GB10, a picture takes about 2 s to read into the caches
  and 1–2 s to compress per cache; an answer takes well under a second per cache. On a Mac expect several times
  longer. Lowering the cap re-compresses every picture held, in every compressed cache.
- **One conversation, one user.** The page serves one conversation at a time, and handlers run one at a time.
- **Not a benchmark.** The demo shows answers and memory; it does not compute the experiments' metrics (KL and NLL
  against the full cache over the evaluation sessions). For those, see [METHOD.md](METHOD.md) and
  [RESULTS.md](RESULTS.md).
- **Tiny mode** exercises only the interface (memory, cap, maps); its answers are noise.

## Troubleshooting

- **`MPS backend out of memory`**: click *New conversation*, untick the baselines under *Compare with*, and quit
  other heavy apps. If it keeps happening, restart the demo (Ctrl-C, then `./demo.sh`).
- **"This conversation was closed to free memory"**: the demo was opened in another tab, or this page was reloaded.
  Click *New conversation*.
- **"This conversation stopped after an error"**: a step failed part-way, so the caches may no longer hold the same
  conversation. Click *New conversation*; the error is in the terminal's log.
- **`Address already in use`**: another demo is still running. Use `--port 7861`, or stop the old one.
- **The first answer is slow**: you used `--no-warmup`, or the warm-up had not finished yet.
- **`uv: command not found`**: install uv (see "What you need").
