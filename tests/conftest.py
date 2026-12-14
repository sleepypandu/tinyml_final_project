import functools
import io

import pyarrow.parquet as pq
import pytest
import torch
from helpers import DEVICE, DTYPE, MAX_IMAGE_TOKENS, MODEL, REAL, tiny_config
from PIL import Image
from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration

from ktv.models import adapter_for

CHARTQA = "data/chartqa/data/test-00000-of-00001.parquet"

if not REAL:  # CPU runs stay off the GPU entirely (the protocol would otherwise empty the MPS cache between arms)
    torch.backends.mps.is_available = functools.wraps(torch.backends.mps.is_available)(lambda: False)


@pytest.fixture(scope="session")
def model_and_processor():
    processor = AutoProcessor.from_pretrained(MODEL)
    processor.image_processor.size.longest_edge = MAX_IMAGE_TOKENS * 28 * 28
    if REAL:
        model = Qwen2_5_VLForConditionalGeneration.from_pretrained(MODEL, dtype=DTYPE)
    else:
        torch.manual_seed(0)
        model = Qwen2_5_VLForConditionalGeneration(tiny_config())
    return model.to(DEVICE, DTYPE).eval(), processor


@pytest.fixture(scope="session")
def adapter(model_and_processor):
    return adapter_for(*model_and_processor)


@pytest.fixture(scope="session")
def images():
    rows = pq.read_table(CHARTQA).slice(0, 2).to_pylist()
    return [Image.open(io.BytesIO(r["image"]["bytes"])).convert("RGB") for r in rows]
