from pathlib import Path

import pytest

from src.data.splits import check_splits, load_or_create_splits, make_kfold_splits, split_validation

ROOT = Path(__file__).resolve().parents[1]
KEYS = [f"video_{i}" for i in range(1, 11)]


def test_generated_splits_are_clean():
    for k in (5, 10):
        assert check_splits(make_kfold_splits(KEYS, k, 42), KEYS, "s.json") == []


def test_video_in_both_train_and_test_is_rejected():
    splits = make_kfold_splits(KEYS, 5, 42)
    splits[1]["train"].append(splits[1]["test"][0])
    with pytest.raises(ValueError, match="Rò rỉ dữ liệu: fold 1"):
        check_splits(splits, KEYS, "s.json")


def test_unknown_video_is_rejected():
    splits = make_kfold_splits(KEYS, 5, 42)
    splits[0]["test"].append("video_99")
    with pytest.raises(ValueError, match="không tồn tại"):
        check_splits(splits, KEYS, "s.json")


@pytest.mark.parametrize("dataset, n_videos", [("tvsum", 50), ("summe", 25)])
def test_official_split_files_are_clean(dataset, n_videos):
    path = ROOT / "datasets" / dataset / "splits_5fold_seed42.json"
    keys = [f"video_{i}" for i in range(1, n_videos + 1)]
    assert check_splits(load_or_create_splits(keys, 5, 42, path), keys, path.name) == []


def test_original_pgl_sum_split_gives_warnings():
    path = ROOT / "datasets/tvsum/tvsum_splits.json"
    keys = [f"video_{i}" for i in range(1, 51)]
    warnings = check_splits(load_or_create_splits(keys, 5, 42, path), keys, path.name)
    assert warnings[0] == "tvsum_splits.json chỉ kiểm tra 34/50 video"
    assert len(warnings) == 2


def test_validation_is_taken_from_train_only():
    split = make_kfold_splits(KEYS, 5, 42)[0]
    train, val = split_validation(split["train"], 0.25, seed=42)
    assert len(val) == 2
    assert sorted(train + val) == sorted(split["train"])
    assert not set(val) & (set(train) | set(split["test"]))
    assert (train, val) == split_validation(split["train"], 0.25, seed=42)


@pytest.mark.parametrize("ratio", [0, 1, 0.99])
def test_invalid_validation_ratio_is_rejected(ratio):
    with pytest.raises(ValueError, match="val_ratio"):
        split_validation(KEYS[:3], ratio, seed=42)
