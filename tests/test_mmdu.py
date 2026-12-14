"""The MMDU suite (on a synthetic two-dialogue copy of the benchmark's format), ROUGE-L, the teacher-forced KL
against the uncompressed cache, and absolute budgets. Needs neither the model nor the data."""

import io
import json
import zipfile

import pytest
import torch
from PIL import Image

from ktv.eval import splits
from ktv.eval.datasets import mmdu
from ktv.eval.metrics import rouge_l, score_answer
from ktv.eval.protocol import _answer_nll, score_reference
from ktv.eval.session import question_text
from scripts.analyze import load_rows


def _jpeg(color) -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", (8, 8), color).save(buf, format="JPEG")
    return buf.getvalue()


RECORDS = [
    {"id": 0, "set": "val", "image": [f"/mmdu_pics/a{k}.jpg" for k in range(5)], "conversations": [
        {"from": "user", "value": "Image1: <ImageHere>. Image2: <ImageHere>. Image3: <ImageHere>. "
                                  "Describe the patterns you can observe in the Image3."},
        {"from": "assistant", "value": "Lace, intricate and delicate."},
        {"from": "user", "value": "What type of lace is it?"},
        {"from": "assistant", "value": "Needle lace."},
        {"from": "user", "value": "Image4: <ImageHere>. How does Image4 compare with Image1?"},
        {"from": "assistant", "value": "Image4 is coarser."},
        {"from": "user", "value": "Image5: <ImageHere>. What is in it?"},
        {"from": "assistant", "value": "A loom."},
        {"from": "user", "value": "Summarize everything."},
        {"from": "assistant", "value": "Lace and a loom."},
    ]},
    {"id": 1, "set": "val", "image": ["/mmdu_pics/b0.jpg"], "conversations": [
        {"from": "user", "value": "Image1: <ImageHere>. What is this?"},
        {"from": "assistant", "value": "A cat."},
    ]},
]


@pytest.fixture
def mmdu_root(tmp_path):
    (tmp_path / "benchmark.json").write_text(json.dumps(RECORDS))
    with zipfile.ZipFile(tmp_path / "mmdu_pics.zip", "w") as z:
        for rec in RECORDS:
            for i, p in enumerate(rec["image"]):
                z.writestr("mmdu_pics/" + p.rsplit("/", 1)[1], _jpeg((40 * i, 0, 0)))
    mmdu.records.cache_clear()
    yield str(tmp_path)
    mmdu.records.cache_clear()


def test_dialogue_becomes_a_question_blind_session(mmdu_root):
    from pathlib import Path

    s = mmdu.to_session(mmdu.records(mmdu_root)[0], images=mmdu._Images(Path(mmdu_root)))
    assert s.session_id == "mmdu-0" and len(s.pictures) == 5 and len(s.questions) == 5
    assert s.picture_text(2) == "This is Image3."
    q = s.questions
    # placeholders and their labels are gone; the question is asked as written (no short-answer suffix)
    assert q[0].text == "Describe the patterns you can observe in the Image3."
    assert question_text(q[0]) == q[0].text and q[2].text == "How does Image4 compare with Image1?"
    # about: the pictures named, else the ones the turn introduced, else none
    assert q[0].about == [2] and q[2].about == [3, 0] and q[3].about == [4] and q[1].about == q[4].about == []
    # each question right after the last picture its turn introduced; turns after the last picture's turn at the end
    assert s.plan == {0: [], 1: [], 2: [0, 1], 3: [2], 4: [3], 5: [4]}
    assert q[1].reference == "Needle lace." and s.pictures[4].image().size == (8, 8)


def test_max_images_stops_before_the_turn_that_exceeds_it(mmdu_root):
    from pathlib import Path

    s = mmdu.to_session(mmdu.records(mmdu_root)[0], max_images=3, images=mmdu._Images(Path(mmdu_root)))
    assert len(s.pictures) == 3 and len(s.questions) == 2
    assert s.plan == {0: [], 1: [], 2: [0], 3: [1]}  # the text-only turn now follows the last picture's turn
    assert mmdu.to_session(mmdu.records(mmdu_root)[0], max_images=2, images=mmdu._Images(Path(mmdu_root))) is None


def test_build_sessions_skips_single_image_dialogues(mmdu_root):
    sessions = mmdu.build_sessions(None, split=None, root=mmdu_root)
    assert [s.session_id for s in sessions] == ["mmdu-0"]


def test_mmdu_split_is_frozen_and_disjoint():
    m = splits.load_manifest("mmdu")
    assert not m["train"] and not (m["val"] & m["test"])
    assert m["val"] | m["test"] == {str(i) for i in range(110)}
    assert {k: sorted(v) for k, v in mmdu.make_splits().items()} == {k: sorted(v) for k, v in m.items()}


def test_analysis_keeps_disjoint_shards_and_first_copy_of_a_question(tmp_path):
    first_path, second_path = tmp_path / "first.jsonl", tmp_path / "second.jsonl"
    first = {"policy": "full", "session_id": "mmdu-0", "item_id": "q0", "score": 0.25}
    second = {**first, "session_id": "mmdu-1", "score": 0.75}
    first_path.write_text(json.dumps(first) + "\n")
    second_path.write_text(json.dumps({**first, "score": 0}) + "\n" + json.dumps(second) + "\n")
    assert load_rows([first_path, second_path]) == [first, second]


def test_rouge_l():
    assert rouge_l("The cat sat on the mat.", "the cat sat on the mat") == 1.0
    assert rouge_l("", "a b") == 0.0 and rouge_l("x", "y") == 0.0
    assert abs(rouge_l("the cat sat on the mat", "the cat is on the mat") - 5 / 6) < 1e-9
    assert score_answer("mmdu", "a b c", ["a b c d"]) == pytest.approx(2 * 0.75 / 1.75)


def test_kl_from_full_is_zero_on_itself_and_a_lower_bound():
    g = torch.Generator().manual_seed(0)
    a = 3 * torch.randn(300, 1000, generator=g)
    b = a + 0.5 * torch.randn(300, 1000, generator=g)
    t = torch.randint(0, 1000, (300,), generator=g)
    nll, kl, teacher = score_reference(a, t, record=True)
    assert kl == 0.0 and teacher[0].shape == (300, 64)
    assert nll == pytest.approx(float(torch.nn.functional.cross_entropy(a, t)), rel=1e-5)
    assert score_reference(a, t, teacher=teacher)[1] == pytest.approx(0.0, abs=1e-6)
    pa, pb = a.log_softmax(-1), b.log_softmax(-1)
    exact = float((pa.exp() * (pa - pb)).sum(-1).mean())
    _, kl_b, _ = score_reference(b, t, teacher=teacher, rows_per_chunk=7)  # chunking does not change it
    assert 0 < kl_b <= exact + 1e-6 and kl_b == pytest.approx(score_reference(b, t, teacher=teacher)[1], rel=1e-5)
    assert score_reference(b, t)[1] == -1.0


def test_answer_nll_stops_at_the_stop_token():
    logits = torch.randn(1, 4, 10)
    targets = torch.tensor([3, 7, 9, 2])  # stop id 7: scores 3 and 7 only
    nll = _answer_nll(logits[0, :1], logits[:, 1:], targets, stop_id=7)
    want = float(torch.nn.functional.cross_entropy(logits[0, :2], targets[:2]))
    assert nll == pytest.approx(want, rel=1e-5)
