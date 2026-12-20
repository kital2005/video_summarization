"""Chỗ để dành cho nhánh TEXT (ví dụ RoBERTa) ở các bài sau.

Hiện tại `text_features` luôn là None trong mẫu dữ liệu; model nhận tham số này nhưng bỏ qua.
Khi bổ sung TEXT, chỉ cần cài đặt lớp này và điền `text_features` trong data/dataset.py,
không phải sửa vòng huấn luyện hay đánh giá.
"""


class TextEncoder:
    feature_dim: int = 0

    def encode(self, texts):
        raise NotImplementedError("Nhánh TEXT chưa được triển khai trong Bài 1")
