"""Đăng ký và tạo model theo tên trong config. Thêm model mới KHÔNG cần sửa file này:
chỉ cần dùng decorator @register_model("tên") trong file model mới rồi import nó ở
src/models/__init__.py.

Giao diện bắt buộc của mọi model:
    __init__(self, input_dim: int, **params)
    forward(self, visual_features, text_features=None) -> Tensor (B, T) điểm trong [0, 1]
"""
MODEL_REGISTRY = {}


def register_model(name: str):
    def deco(cls):
        if name in MODEL_REGISTRY:
            raise KeyError(f"Model '{name}' đã được đăng ký")
        MODEL_REGISTRY[name] = cls
        return cls

    return deco


def list_models() -> list:
    return sorted(MODEL_REGISTRY)


def build_model(model_cfg: dict, input_dim: int):
    cfg = dict(model_cfg)
    name = cfg.pop("name")
    if name not in MODEL_REGISTRY:
        raise KeyError(f"Chưa đăng ký model '{name}'. Các model hiện có: {list_models()}")
    return MODEL_REGISTRY[name](input_dim=input_dim, **cfg)
