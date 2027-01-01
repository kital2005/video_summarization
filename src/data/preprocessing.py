import numpy as np
import torch

PREPROCESSOR_REGISTRY = {}


def register_preprocessor(name: str):
    def deco(cls):
        if name in PREPROCESSOR_REGISTRY:
            raise KeyError(f"Cách tiền xử lý '{name}' đã được đăng ký")
        PREPROCESSOR_REGISTRY[name] = cls
        return cls

    return deco


def build_preprocessor(cfg: dict):
    params = dict(cfg)
    name = params.pop("name")
    if name not in PREPROCESSOR_REGISTRY:
        raise KeyError(f"Chưa có cách tiền xử lý '{name}'. Hiện có: {sorted(PREPROCESSOR_REGISTRY)}")
    return PREPROCESSOR_REGISTRY[name](**params)


@register_preprocessor("none")
class Preprocessor:
    stride = 1

    def transform(self, features: np.ndarray) -> np.ndarray:
        return features

    def __call__(self, sample: dict) -> dict:
        meta = dict(sample["segment_metadata"])
        for key in ("picks", "gtscore"):
            if meta[key] is not None:
                meta[key] = meta[key][:: self.stride]
        features = self.transform(sample["visual_features"].numpy()).astype(np.float32)
        return {**sample, "visual_features": torch.from_numpy(features), "segment_metadata": meta}

    def restore_scores(self, scores: np.ndarray, length: int) -> np.ndarray:
        return np.repeat(scores, self.stride)[:length]


@register_preprocessor("subsample")
class Subsample(Preprocessor):
    def __init__(self, stride: int = 2):
        if stride < 1:
            raise ValueError(f"preprocess.stride={stride} phải từ 1 trở lên")
        self.stride = stride

    def transform(self, features: np.ndarray) -> np.ndarray:
        return features[:: self.stride]


@register_preprocessor("smooth")
class TemporalSmoothing(Preprocessor):
    def __init__(self, window: int = 5):
        if window < 1 or window % 2 == 0:
            raise ValueError(f"preprocess.window={window} phải là số lẻ dương")
        self.window = window

    def transform(self, features: np.ndarray) -> np.ndarray:
        pad = self.window // 2
        padded = np.pad(features.astype(np.float64), ((pad + 1, pad), (0, 0)), mode="edge")
        total = np.cumsum(padded, axis=0)
        return (total[self.window :] - total[: -self.window]) / self.window


@register_preprocessor("zscore")
class ZScore(Preprocessor):
    def transform(self, features: np.ndarray) -> np.ndarray:
        return (features - features.mean(axis=0)) / (features.std(axis=0) + 1e-6)


@register_preprocessor("minmax")
class MinMax(Preprocessor):
    def transform(self, features: np.ndarray) -> np.ndarray:
        low, high = features.min(axis=0), features.max(axis=0)
        return (features - low) / (high - low + 1e-6)
