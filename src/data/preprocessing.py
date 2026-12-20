"""Chia fold theo video. Fold được lưu ra file JSON để mọi model dùng chung một cách chia."""
import json
from pathlib import Path

import numpy as np


def make_kfold_splits(keys, k: int = 5, seed: int = 42) -> list:
    keys = list(keys)
    if k < 2 or k > len(keys):
        raise ValueError(f"Số fold k={k} không hợp lệ với {len(keys)} video")
    rng = np.random.RandomState(seed)
    perm = rng.permutation(len(keys))
    parts = np.array_split(perm, k)
    splits = []
    for i in range(k):
        test_idx = set(parts[i].tolist())
        splits.append(
            {
                "train": [keys[j] for j in range(len(keys)) if j not in test_idx],
                "test": [keys[j] for j in sorted(test_idx)],
            }
        )
    return splits


def _normalize_split_entry(entry: dict) -> dict:
    """Chấp nhận cả định dạng {train, test} lẫn {train_keys, test_keys} của các repo công bố."""
    if "train" in entry and "test" in entry:
        return {"train": list(entry["train"]), "test": list(entry["test"])}
    if "train_keys" in entry and "test_keys" in entry:
        strip = lambda ks: [str(x).split("/")[-1] for x in ks]
        return {"train": strip(entry["train_keys"]), "test": strip(entry["test_keys"])}
    raise ValueError("File split phải có (train, test) hoặc (train_keys, test_keys)")


def load_or_create_splits(keys, k: int, seed: int, split_path) -> list:
    """Đọc file split nếu có; nếu chưa có thì tạo rồi lưu lại tại split_path."""
    split_path = Path(split_path)
    keyset = set(keys)
    if split_path.exists():
        with open(split_path, "r", encoding="utf-8") as f:
            raw = json.load(f)
        splits = [_normalize_split_entry(e) for e in raw]
        for i, s in enumerate(splits):
            missing = (set(s["train"]) | set(s["test"])) - keyset
            if missing:
                raise ValueError(
                    f"Fold {i} trong {split_path.name} có video không tồn tại trong dữ liệu: "
                    f"{sorted(missing)[:5]}"
                )
        return splits

    splits = make_kfold_splits(keys, k, seed)
    split_path.parent.mkdir(parents=True, exist_ok=True)
    with open(split_path, "w", encoding="utf-8") as f:
        json.dump(splits, f, indent=2)
    return splits
