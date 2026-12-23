"""Kiểm thử độ đo trên TVSum thật (tự bỏ qua nếu chưa có file h5)."""
from pathlib import Path

import numpy as np
import pytest

from src.data.dataset import VideoSummDataset
from src.evaluation.metrics import average_metrics, evaluate_video

H5 = Path(__file__).resolve().parents[1] / "datasets/tvsum/eccv16_dataset_tvsum_google_pool5.h5"


@pytest.mark.skipif(not H5.exists(), reason="chưa có dữ liệu TVSum")
def test_gtscore_beats_random():
    ds = VideoSummDataset(H5)
    rng = np.random.RandomState(42)
    good, rand = [], []
    for i in range(len(ds)):
        meta = ds[i]["segment_metadata"]
        good.append(evaluate_video(meta["gtscore"], meta)[0])
        rand.append(evaluate_video(rng.rand(len(meta["picks"])), meta)[0])
    g, r = average_metrics(good), average_metrics(rand)
    print(f"\nF1 gtscore={g['f1']*100:.2f}  F1 ngau nhien={r['f1']*100:.2f}")
    assert g["f1"] > r["f1"]
    assert all(v["summary_ratio"] <= 0.15 for v in good + rand)
