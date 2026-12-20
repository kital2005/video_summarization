"""Hàm mất mát và chuẩn hóa nhãn."""
import numpy as np
import torch
import torch.nn as nn


def build_loss(name: str) -> nn.Module:
    name = name.lower()
    if name == "mse":
        return nn.MSELoss()
    if name == "l1":
        return nn.L1Loss()
    if name == "bce":
        return nn.BCELoss()
    raise ValueError(f"Loss không hỗ trợ: {name} (chọn mse | l1 | bce)")


def make_target(gtscore) -> torch.Tensor:
    """Đưa gtscore của video về [0, 1] bằng min-max."""
    g = np.asarray(gtscore, dtype=np.float32)
    g = (g - g.min()) / (g.max() - g.min() + 1e-8)
    return torch.from_numpy(g)
