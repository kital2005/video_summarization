import json
from collections import Counter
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
    if "train" in entry and "test" in entry:
        return {"train": list(entry["train"]), "test": list(entry["test"])}
    if "train_keys" in entry and "test_keys" in entry:
        strip = lambda ks: [str(x).split("/")[-1] for x in ks]
        return {"train": strip(entry["train_keys"]), "test": strip(entry["test_keys"])}
    raise ValueError("File split phải có (train, test) hoặc (train_keys, test_keys)")


def check_splits(splits: list, keys, name: str) -> list:
    keys = set(keys)
    tested = Counter()
    for i, s in enumerate(splits):
        train, test = set(s["train"]), set(s["test"])
        missing = (train | test) - keys
        if missing:
            raise ValueError(
                f"Fold {i} trong {name} có video không tồn tại trong dữ liệu: {sorted(missing)[:5]}"
            )
        overlap = train & test
        if overlap:
            raise ValueError(
                f"Rò rỉ dữ liệu: fold {i} trong {name} có video vừa train vừa test: {sorted(overlap)[:5]}"
            )
        tested.update(test)

    warnings = []
    if len(tested) < len(keys):
        warnings.append(f"{name} chỉ kiểm tra {len(tested)}/{len(keys)} video")
    repeated = sum(n > 1 for n in tested.values())
    if repeated:
        warnings.append(f"{name} có {repeated} video được kiểm tra ở nhiều fold")
    return warnings


def split_validation(train_keys: list, ratio: float, seed: int) -> tuple:
    n_val = max(1, round(len(train_keys) * ratio))
    if not 0 < ratio < 1 or n_val >= len(train_keys):
        raise ValueError(f"val_ratio={ratio} không hợp lệ với {len(train_keys)} video train")
    val = set(np.random.RandomState(seed).permutation(len(train_keys))[:n_val].tolist())
    return (
        [k for i, k in enumerate(train_keys) if i not in val],
        [k for i, k in enumerate(train_keys) if i in val],
    )


def load_or_create_splits(keys, k: int, seed: int, split_path) -> list:
    split_path = Path(split_path)
    if split_path.exists():
        with open(split_path, "r", encoding="utf-8") as f:
            raw = json.load(f)
        return [_normalize_split_entry(e) for e in raw]

    splits = make_kfold_splits(keys, k, seed)
    split_path.parent.mkdir(parents=True, exist_ok=True)
    with open(split_path, "w", encoding="utf-8") as f:
        json.dump(splits, f, indent=2)
    return splits
