"""Kiểm thử nhanh các thành phần cốt lõi: python -m pytest tests -q"""
import itertools
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.data.preprocessing import make_kfold_splits  # noqa: E402
from src.evaluation.metrics import f1_against_users  # noqa: E402
from src.evaluation.summary import generate_summary, knapsack, upsample_scores  # noqa: E402
from src.models import build_model, list_models  # noqa: E402


def test_knapsack_matches_brute_force():
    rng = np.random.RandomState(0)
    for _ in range(20):
        n = 8
        values = rng.rand(n)
        weights = rng.randint(1, 10, size=n)
        cap = 20
        best = 0.0
        for r in range(n + 1):
            for comb in itertools.combinations(range(n), r):
                if weights[list(comb)].sum() <= cap:
                    best = max(best, values[list(comb)].sum())
        chosen = knapsack(values, weights, cap)
        assert weights[chosen].sum() <= cap
        assert abs(values[chosen].sum() - best) < 1e-9


def test_summary_respects_budget():
    n_frames, step = 600, 15
    picks = np.arange(0, n_frames, step)
    scores = np.random.RandomState(1).rand(len(picks))
    cps = np.array([[i, i + 59] for i in range(0, n_frames, 60)])
    nfps = cps[:, 1] - cps[:, 0] + 1
    summary = generate_summary(scores, cps, n_frames, nfps, picks, budget=0.15)
    assert summary.shape == (n_frames,)
    assert summary.sum() <= 0.15 * n_frames


def test_upsample_length():
    picks = np.array([0, 15, 30])
    out = upsample_scores([0.1, 0.5, 0.9], 45, picks)
    assert len(out) == 45 and out[0] == np.float32(0.1) and out[44] == np.float32(0.9)


def test_f1_perfect_and_zero():
    s = np.zeros((1, 100), dtype=np.float32)
    s[0, :15] = 1
    assert abs(f1_against_users(s[0], s, "avg") - 1.0) < 1e-6
    other = np.zeros(100)
    other[50:65] = 1
    assert f1_against_users(other, s, "avg") == 0.0


def test_splits_cover_all_videos_once():
    keys = [f"video_{i}" for i in range(1, 21)]
    splits = make_kfold_splits(keys, 5, 42)
    tests = sum([s["test"] for s in splits], [])
    assert sorted(tests) == sorted(keys)
    for s in splits:
        assert not set(s["train"]) & set(s["test"])


def test_registry_has_two_models_with_same_interface():
    import torch

    assert {"baseline", "mlp"} <= set(list_models())
    x = torch.randn(1, 30, 16)
    for name in ("baseline", "mlp"):
        m = build_model({"name": name, "hidden_dim": 8}, input_dim=16)
        assert m(x).shape == (1, 30)
