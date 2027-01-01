import numpy as np
import pytest
import torch

from src.data.preprocessing import build_preprocessor

T, D, STEP = 11, 4, 15


def _sample():
    features = np.random.RandomState(0).rand(T, D).astype(np.float32)
    meta = {"picks": np.arange(T) * STEP, "gtscore": np.linspace(0, 1, T, dtype=np.float32), "n_frames": T * STEP}
    return {"video_key": "v", "visual_features": torch.from_numpy(features), "segment_metadata": meta}


def _apply(**cfg):
    sample = _sample()
    return sample["visual_features"].numpy(), build_preprocessor(cfg)(sample)


def test_none_keeps_features():
    before, out = _apply(name="none")
    assert np.array_equal(out["visual_features"].numpy(), before)


def test_zscore_has_zero_mean_and_unit_std():
    _, out = _apply(name="zscore")
    x = out["visual_features"].numpy()
    assert np.allclose(x.mean(axis=0), 0, atol=1e-4)
    assert np.allclose(x.std(axis=0), 1, atol=1e-3)


def test_minmax_range():
    _, out = _apply(name="minmax")
    x = out["visual_features"].numpy()
    assert np.allclose(x.min(axis=0), 0) and np.allclose(x.max(axis=0), 1, atol=1e-3)


def test_smooth_is_moving_average():
    before, out = _apply(name="smooth", window=3)
    x = out["visual_features"].numpy()
    assert x.shape == before.shape
    assert np.allclose(x[1:-1], (before[:-2] + before[1:-1] + before[2:]) / 3, atol=1e-5)
    assert np.allclose(x[0], (2 * before[0] + before[1]) / 3, atol=1e-5)


@pytest.mark.parametrize("stride", [2, 3, 4])
def test_subsample_keeps_labels_aligned_and_restores_length(stride):
    before, out = _apply(name="subsample", stride=stride)
    meta = out["segment_metadata"]
    assert np.array_equal(out["visual_features"].numpy(), before[::stride])
    assert len(meta["gtscore"]) == len(meta["picks"]) == len(out["visual_features"])
    assert np.array_equal(meta["picks"], np.arange(0, T, stride) * STEP)

    restored = build_preprocessor({"name": "subsample", "stride": stride}).restore_scores(meta["picks"], T)
    assert np.array_equal(restored, np.arange(T) // stride * stride * STEP)


def test_original_sample_is_not_changed():
    sample = _sample()
    build_preprocessor({"name": "subsample", "stride": 2})(sample)
    assert len(sample["segment_metadata"]["gtscore"]) == len(sample["visual_features"]) == T


@pytest.mark.parametrize("cfg", [{"name": "smooth", "window": 4}, {"name": "subsample", "stride": 0}])
def test_invalid_parameter_is_rejected(cfg):
    with pytest.raises(ValueError, match="preprocess"):
        build_preprocessor(cfg)


def test_unknown_method_is_rejected():
    with pytest.raises(KeyError, match="Chưa có cách tiền xử lý"):
        build_preprocessor({"name": "abc"})
