"""Trích xuất đặc trưng thị giác. Bài 1 dùng đặc trưng GoogLeNet đã có sẵn trong file h5.

Chủ sở hữu: thành viên C. Khi cần tự trích đặc trưng từ video thô (ví dụ I3D), thêm lớp
kế thừa VisualEncoder; phần còn lại của khung không phải sửa.
"""
import numpy as np


class VisualEncoder:
    """Giao diện chung: video -> đặc trưng (T, D)."""

    feature_dim: int = 0

    def encode(self, video_path) -> np.ndarray:
        raise NotImplementedError


class PrecomputedVisualEncoder(VisualEncoder):
    """Đặc trưng đã tính sẵn nằm trong file h5, dataset.py đọc trực tiếp nên không cần làm gì."""

    def __init__(self, feature_dim: int = 1024):
        self.feature_dim = feature_dim

    def encode(self, video_path) -> np.ndarray:
        raise RuntimeError(
            "Đặc trưng đã được tính sẵn trong file h5 (dataset.h5_path); "
            "không cần trích xuất lại."
        )
