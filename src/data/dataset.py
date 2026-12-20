"""Đọc SumMe / TVSum từ file h5 định dạng phổ biến (đặc trưng GoogLeNet pool5, 2 fps).

Mỗi video là một group trong h5 (video_1, video_2, ...) gồm:
  features, gtscore, gtsummary, change_points, n_frames, n_frame_per_seg,
  picks, user_summary, video_name

Giao diện chung (hợp đồng giữa Data, Model, Evaluation): mỗi mẫu là dict
  video_key, video_name,
  visual_features : Tensor (T, D)
  text_features   : None (để dành cho nhánh TEXT sau này)
  segment_metadata: dict(cps, n_frames, nfps, picks, gtscore, user_summary)
"""
from pathlib import Path

import h5py
import numpy as np
import torch


def _natural_key(k: str):
    tail = k.rsplit("_", 1)[-1]
    return (0, int(tail)) if tail.isdigit() else (1, k)


def list_video_keys(h5_path) -> list:
    with h5py.File(str(h5_path), "r") as f:
        return sorted(f.keys(), key=_natural_key)


def _decode(x):
    if isinstance(x, bytes):
        return x.decode("utf-8")
    if isinstance(x, np.ndarray) and x.shape == ():
        return _decode(x.item())
    return str(x)


def _read_sample(f: h5py.File, key: str) -> dict:
    g = f[key]
    feats = np.asarray(g["features"][...], dtype=np.float32)
    meta = {
        "cps": np.asarray(g["change_points"][...], dtype=np.int64),
        "n_frames": int(g["n_frames"][()]),
        "nfps": np.asarray(g["n_frame_per_seg"][...], dtype=np.int64),
        "picks": np.asarray(g["picks"][...], dtype=np.int64),
        "gtscore": np.asarray(g["gtscore"][...], dtype=np.float32) if "gtscore" in g else None,
        "user_summary": (
            np.asarray(g["user_summary"][...], dtype=np.float32) if "user_summary" in g else None
        ),
    }
    name = _decode(g["video_name"][()]) if "video_name" in g else key
    return {
        "video_key": key,
        "video_name": name,
        "visual_features": torch.from_numpy(feats),
        "text_features": None,
        "segment_metadata": meta,
    }


class VideoSummDataset:
    """Tập dữ liệu tóm tắt video. Dùng `get(key)` hoặc `samples(keys)` để lấy mẫu."""

    def __init__(self, h5_path, cache: bool = True):
        self.h5_path = Path(h5_path)
        if not self.h5_path.exists():
            raise FileNotFoundError(
                f"Không thấy file dữ liệu: {self.h5_path}\n"
                "Hãy tải file h5 (đặc trưng GoogLeNet) vào thư mục datasets/<tên bộ dữ liệu>/ "
                "hoặc tạo dữ liệu giả bằng: python scripts/make_dummy_data.py"
            )
        self.keys = list_video_keys(self.h5_path)
        self._cache = {}
        if cache:
            with h5py.File(str(self.h5_path), "r") as f:
                for k in self.keys:
                    self._cache[k] = _read_sample(f, k)

    def __len__(self):
        return len(self.keys)

    def get(self, key: str) -> dict:
        if key in self._cache:
            return self._cache[key]
        with h5py.File(str(self.h5_path), "r") as f:
            return _read_sample(f, key)

    def __getitem__(self, idx: int) -> dict:
        return self.get(self.keys[idx])

    def samples(self, keys) -> list:
        return [self.get(k) for k in keys]

    @property
    def feature_dim(self) -> int:
        return int(self.get(self.keys[0])["visual_features"].shape[1])
