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
