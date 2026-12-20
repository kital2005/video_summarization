"""Hai model nhỏ để khung chạy được ngay: BiLSTM (baseline) và MLP (model thứ hai).

Khi chọn được repo công bố (VASNet, DR-DSN, SUM-GAN, ...), bọc model của repo đó theo
cùng giao diện (xem src/models/_template.py) và đăng ký thêm, không thay thế khung.
"""
import torch
import torch.nn as nn

from .model_factory import register_model


@register_model("baseline")
class BiLSTMBaseline(nn.Module):
    def __init__(self, input_dim: int, hidden_dim: int = 256, num_layers: int = 1, dropout: float = 0.2):
        super().__init__()
        self.lstm = nn.LSTM(
            input_dim,
            hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            bidirectional=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )
        self.head = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(2 * hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, 1),
        )

    def forward(self, visual_features, text_features=None):
        out, _ = self.lstm(visual_features)           # (B, T, 2H)
        return torch.sigmoid(self.head(out)).squeeze(-1)  # (B, T)


@register_model("mlp")
class MLPScorer(nn.Module):
    def __init__(self, input_dim: int, hidden_dim: int = 256, dropout: float = 0.2):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, 1),
        )

    def forward(self, visual_features, text_features=None):
        return torch.sigmoid(self.net(visual_features)).squeeze(-1)
