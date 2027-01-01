from .model_factory import MODEL_REGISTRY, build_model, list_models, register_model  # noqa: F401

# import để model tự đăng ký
from . import baseline  # noqa: F401
from . import mlp  # noqa: F401
from . import pgl_sum  # noqa: F401
