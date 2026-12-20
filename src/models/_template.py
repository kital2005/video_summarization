"""MẪU để thêm model mới (file này không được import). Các bước:

1. Sao chép file này thành src/models/ten_model.py và đổi tên lớp.
2. Dán code model của repo công bố vào, giữ đúng giao diện bên dưới
   (nhận visual_features (B, T, D), trả về điểm (B, T) trong [0, 1]).
3. Thêm một dòng `from . import ten_model  # noqa` vào src/models/__init__.py.
4. Tạo configs/model/ten_model.yaml với `name: ten_model` và các siêu tham số.
5. Chạy: python main.py dataset=tvsum model=ten_model

Nếu model gốc có vòng huấn luyện và loss riêng (ví dụ DR-DSN dùng REINFORCE), tạo thêm một
Trainer riêng trong src/training/ và chọn nó qua cấu hình; phần dữ liệu và đánh giá giữ nguyên.
"""
import torch.nn as nn

from .model_factory import register_model


# @register_model("ten_model")
class TemplateModel(nn.Module):
    def __init__(self, input_dim: int, hidden_dim: int = 256, dropout: float = 0.2):
        super().__init__()
        raise NotImplementedError

    def forward(self, visual_features, text_features=None):
        # visual_features: (B, T, D) -> trả về (B, T)
        raise NotImplementedError
