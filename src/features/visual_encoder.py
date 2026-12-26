import numpy as np


class VisualEncoder:
    feature_dim: int = 0

    def encode(self, video_path) -> np.ndarray:
        raise NotImplementedError


class PrecomputedVisualEncoder(VisualEncoder):
    def __init__(self, feature_dim: int = 1024):
        self.feature_dim = feature_dim

    def encode(self, video_path) -> np.ndarray:
        raise RuntimeError(
            "Đặc trưng đã được tính sẵn trong file h5 (dataset.h5_path); "
            "không cần trích xuất lại."
        )
