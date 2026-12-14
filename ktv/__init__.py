"""KTV: question-blind compression of a vision-language model's image KV cache under a hard memory cap.

Layout:

- ``models``: model adapters (Qwen2.5-VL); ``runtime``: the conversation, the runner that feeds it to the model and
  the attention hook that reads the compressed cache.
- ``cache``: the compressed KV cache (packed 3-bit keys / 2-bit values per image) and its byte accounting.
- ``compression``: the building blocks: merging, quantization, the closed-form refit, the LSQ key fit, budgets.
- ``policies``: the compression policies evaluated (``ktv`` and its ablations, Attention Matching, baselines).
- ``eval``: datasets, frozen splits, the streaming protocol and metrics; ``bench``: memory, timing and FLOPs.
"""
