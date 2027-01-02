"""Kiểm thử model pgl_sum: python -m pytest tests -q"""
import sys
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.models import build_model, list_models  # noqa: E402


def test_pgl_sum_registered():
    assert "pgl_sum" in list_models()


@pytest.mark.parametrize("dim", [64, 1024])
def test_pgl_sum_output_shape_and_range(dim):
    model = build_model({"name": "pgl_sum"}, input_dim=dim)
    model.eval()
    with torch.no_grad():
        out = model(torch.randn(2, 60, dim))
    assert out.shape == (2, 60)
    assert float(out.min()) >= 0.0 and float(out.max()) <= 1.0


def test_pgl_sum_attention_fusion_is_configurable():
    torch.manual_seed(0)
    x = torch.randn(1, 40, 64)
    outputs = []
    for attn_fusion in ("add", "max"):
        torch.manual_seed(0)
        model = build_model({"name": "pgl_sum", "attn_fusion": attn_fusion}, input_dim=64).eval()
        outputs.append(model(x))
    assert not torch.allclose(*outputs)


def test_pgl_sum_backward():
    model = build_model({"name": "pgl_sum"}, input_dim=64)
    out = model(torch.randn(1, 40, 64))
    out.sum().backward()
    assert any(p.grad is not None for p in model.parameters())
