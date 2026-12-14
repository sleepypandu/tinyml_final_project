"""Policies under hard caps: the allocation helpers, and whole sessions in which every policy must respect its cap
after every step (tiny model by default)."""

import random

import pytest
import torch
from helpers import ingest

from ktv import policies
from ktv.compression.allocate import layer_weights, water_fill
from ktv.compression.bank import QueryBank
from ktv.eval.datasets.chartqa_textvqa import build_sessions
from ktv.eval.protocol import Arm, run_session, token_bytes
from ktv.eval.session import interleave_plan
from ktv.policies.base import StepContext

CAPPED = sorted(n for n, cls in policies.REGISTRY.items() if not getattr(cls, "uncapped", False))


def test_water_fill_equal_shares_with_ceilings():
    assert water_fill([100, 100, 100], 150, [1, 1, 1]) == [0.5, 0.5, 0.5]
    assert water_fill([100, 100, 100], 120, [0.2, 1, 1]) == [0.2, 0.5, 0.5]
    assert water_fill([100, 100], 500, [0.3, 1]) == [0.3, 1]
    rng = random.Random(0)
    for _ in range(200):
        sizes = [rng.randint(50, 500) for _ in range(rng.randint(1, 6))]
        ceilings = [rng.choice([1.0, rng.random()]) for _ in sizes]
        budget = rng.random() * sum(sizes)
        f = water_fill(sizes, budget, ceilings)
        assert sum(x * n for x, n in zip(f, sizes)) <= budget + 1e-6
        assert all(0 <= x <= c + 1e-12 for x, c in zip(f, ceilings))
        uncapped = [x for x, c in zip(f, ceilings) if x < c - 1e-12]
        assert max(uncapped, default=0) - min(uncapped, default=0) < 1e-9


def test_layer_weights():
    assert layer_weights(36) == [1 / 3] * 10 + [1.0] * 26
    assert layer_weights(2)[0] < layer_weights(2)[-1]


def test_interleave_plan():
    assert interleave_plan(5, 2) == {0: [], 1: [], 2: [0], 3: [1], 4: [2], 5: [3, 4]}


def test_an_evicted_images_share_goes_to_the_others(adapter):
    """An image whose share cannot pay its fixed cost is evicted before anything is compressed, and its share is
    re-split among the other images instead of being left unused."""
    runner, _, own = ingest(adapter, n_images=3)
    sizes = [e - s for s, e in runner.image_spans]
    budget_tokens = 0.25 * sum(sizes)
    fixed = 0.4 * budget_tokens  # three images cannot each pay this, two can
    policy = policies.make("random_evict")
    policy.cost_fn = lambda m: (0.2 * m + fixed) / max(m, 1)
    policy.start(runner)
    ctx = StepContext(runner, 2, budget_tokens * token_bytes(runner.cache), torch.Generator().manual_seed(0), own,
                      None)
    policy.on_step(ctx)
    evicted = [k for k, im in enumerate(policy.images) if im.storage == "evicted"]
    assert evicted == [min(range(3), key=sizes.__getitem__)]
    assert runner.cache.entries(0, runner.cache.segment_of_image(evicted[0])) == 0
    used = sum(im.assigned * n for im, n in zip(policy.images, sizes))
    assert budget_tokens - 2 * 0.2 - 1e-6 < used <= budget_tokens + 1e-6


@pytest.fixture(scope="module")
def session_rows(adapter):
    session = build_sessions(1, 8, seed=0)[0]
    arms = [Arm(policies.make(name), 0.0625) for name in CAPPED] + [Arm(policies.make("kivi"), 0.0625)]
    arms += [Arm(policies.make("ktv"), cap) for cap in (0.03125, 0.125)]
    rows, steps = run_session(adapter, session, arms, QueryBank.synthetic(adapter, size=64), max_new_tokens=2)
    by = {}
    for r in rows:
        by.setdefault(r.policy, []).append(r)
    return session, by, steps


def test_every_policy_answers_every_question_within_its_cap(session_rows):
    session, by, steps = session_rows
    assert {"full", "no_image"} <= set(by)
    plan = interleave_plan(8, 3)
    want = {j: min(step + 1, 8) for step, js in plan.items() for j in js}
    for p, rows in by.items():
        assert sorted(r.picture - 1 for r in rows) == list(range(8)), p
        assert all(r.asked_after == want[r.picture - 1] for r in rows), p
    for name in CAPPED:
        p = f"{name}@6.25"
        assert all(0 < r.cap_peak <= 1 + 1e-6 for r in by[p]), (p, by[p][0].cap_peak)
    for s in steps:  # measured after every step
        if not s.policy.startswith("kivi"):
            assert s.image_bytes <= s.budget_bytes * (1 + 1e-6), s
    assert by["kivi@6.25"][0].cap_peak > 1  # quantization alone cannot meet the cap
    assert all(r.cap_peak == -1.0 for p in ("full", "no_image") for r in by[p])


def test_tighter_caps_keep_less_memory(session_rows):
    _, by, _ = session_rows
    last = {p: max(rows, key=lambda r: r.ask_index) for p, rows in by.items()}
    kv = [last[p].image_bytes for p in ("no_image", "ktv@3.125", "ktv@6.25", "ktv@12.5", "full")]
    assert kv == sorted(kv) and len(set(kv)) == len(kv), kv


def test_shares_too_small_for_metadata_evict_the_image(adapter):
    """At a cap below an image's fixed quantization metadata the image is evicted (not merged into 0 entries)."""
    session = build_sessions(1, 3, seed=0, lag=1)[0]
    arms = [Arm(policies.make(n), 0.002) for n in ("ktv", "attention_matching", "h2o", "random_evict")]
    rows, steps = run_session(adapter, session, arms, QueryBank.synthetic(adapter, size=16), max_new_tokens=2)
    for arm in arms:
        rs = [r for r in rows if r.policy == arm.name]
        assert len(rs) == 3 and all(r.cap_peak <= 1 + 1e-6 for r in rs)
        assert "evicted" in rs[-1].config


def test_legacy_names_build_the_same_policies():
    for old, new in policies.LEGACY_NAMES.items():
        assert policies.make(old).name == new
