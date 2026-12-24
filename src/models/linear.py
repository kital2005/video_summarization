"""Model thứ ba (hồi quy tuyến tính theo từng phân đoạn), dùng để chứng minh tiêu chí của đề:
thêm model mới mà không sửa luồng đọc dữ liệu, huấn luyện và đánh giá.

Chỉ có 3 thay đổi trong cả nhánh: file này, một dòng import trong src/models/__init__.py
và configs/model/linear.yaml.
"""
import torch
import torch.nn as nn

from .model_factory import register_model


@register_model("linear")
class LinearScorer(nn.Module):
    def __init__(self, input_dim: int, dropout: float = 0.0):
        super().__init__()
        self.drop = nn.Dropout(dropout)
        self.fc = nn.Linear(input_dim, 1)

    def forward(self, visual_features, text_features=None):
        # visual_features: (B, T, D) -> điểm (B, T) trong [0, 1]
        return torch.sigmoid(self.fc(self.drop(visual_features))).squeeze(-1)
