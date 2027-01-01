import torch
import torch.nn as nn

from .model_factory import register_model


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
