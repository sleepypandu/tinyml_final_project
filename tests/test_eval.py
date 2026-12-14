"""Datasets, held-out splits, question text and answer scoring; the synthetic query bank."""

import torch

from ktv.compression.bank import QueryBank
from ktv.eval import splits
from ktv.eval.datasets.chartqa_textvqa import build_sessions
from ktv.eval.metrics import relaxed_accuracy, score_answer, vqa_accuracy
from ktv.eval.session import question_text


def test_relaxed_accuracy():
    assert relaxed_accuracy("14", "14.0") == 1
    assert relaxed_accuracy("13", "14") == 0
    assert relaxed_accuracy("0.56", "0.57") == 1
    assert relaxed_accuracy("Yes", "yes") == 1
    assert relaxed_accuracy("1,234", "1234") == 1
    assert relaxed_accuracy("0", "0") == 1


def test_vqa_accuracy():
    answers = ["dakota"] * 6 + ["dakota digital"] * 3 + ["clos culombu"]
    assert vqa_accuracy("Dakota.", answers) == 1
    assert vqa_accuracy("clos culombu", answers) == 1 / 3
    assert vqa_accuracy("the two", ["2", "2", "two"]) == 1
    assert vqa_accuracy("kodak", answers) == 0


def test_sessions_are_deterministic_with_distinct_images():
    a, b = build_sessions(2, 3, seed=1), build_sessions(2, 3, seed=1)
    assert [[q.item_id for q in s.questions] for s in a] == [[q.item_id for q in s.questions] for s in b]
    keys = [p.key for s in a for p in s.pictures]
    assert len(set(keys)) == len(keys)
    assert {q.source for s in a for q in s.questions} == {"chartqa", "textvqa"}
    assert a[0].session_id == "mixed-s1-000"
    excluded = build_sessions(2, 3, seed=1, exclude=frozenset(p.key for p in a[0].pictures))
    assert not {p.key for s in excluded for p in s.pictures} & {p.key for p in a[0].pictures}


def test_score_answer_dispatches_on_the_source():
    assert score_answer("chartqa", "14", ["14.0"]) == 1.0
    assert score_answer("textvqa", "dakota", ["dakota"] * 3) == 1.0


def test_question_text_names_no_picture():
    s = build_sessions(1, 1, seed=0)[0]
    text = question_text(s.questions[0])
    assert "Picture" not in text and s.questions[0].text in text


def test_splits_are_disjoint_and_used():
    for suite in ("chartqa_textvqa", "mmdu"):
        m = splits.load_manifest(suite)
        assert not (m["train"] & m["test"]) and not (m["train"] & m["val"]) and not (m["val"] & m["test"])
    test = build_sessions(2, 4, seed=0, split="test")
    keys = splits.allowed_keys("chartqa_textvqa", "test")
    assert all(p.key in keys for s in test for p in s.pictures)
    assert test[0].session_id.startswith("mixed-test")


def test_synthetic_bank_is_data_free_and_deterministic(adapter):
    a, b = QueryBank.synthetic(adapter, size=32), QueryBank.synthetic(adapter, size=32)
    assert a.queries.shape == (adapter.num_layers, adapter.num_heads, 32, adapter.head_dim)
    assert torch.equal(a.queries, b.queries) and torch.equal(a.offsets, b.offsets)
    assert 1 <= int(a.offsets.min()) and int(a.offsets.max()) <= 256
    assert not torch.equal(a.queries, QueryBank.synthetic(adapter, size=32, seed=1).queries)


def test_rotated_after_places_each_query_at_its_offset(adapter):
    g = torch.Generator().manual_seed(0)
    queries, offsets = torch.randn(2, 4, 6, 128, generator=g), torch.tensor([1, 2, 3, 7, 8, 30])
    got = QueryBank(queries, offsets).rotated_after(adapter, 100, "cpu")
    cos, sin, _ = adapter.cos_sin((100 + offsets).float()[None].expand(3, -1), "cpu")
    assert torch.allclose(got, adapter.apply_rope(queries, cos, sin), atol=1e-5)
