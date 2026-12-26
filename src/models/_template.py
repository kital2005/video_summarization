"""Mẫu thêm model mới, xem README. File này không được import."""
import torch.nn as nn

from .model_factory import register_model


# @register_model("ten_model")
class TemplateModel(nn.Module):
    def __init__(self, input_dim: int, hidden_dim: int = 256, dropout: float = 0.2):
        super().__init__()
        raise NotImplementedError

    def forward(self, visual_features, text_features=None):
        # đầu vào (B, T, D), trả về điểm (B, T) trong [0, 1]
        raise NotImplementedError
