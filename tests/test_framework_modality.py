"""Kiểm thử tham số modality (thành viên A): python -m pytest tests -q"""
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.experiment import check_modality  # noqa: E402


def test_video_is_supported():
    check_modality("video")


@pytest.mark.parametrize("m", ["text", "video_text"])
def test_text_branches_report_not_implemented(m):
    with pytest.raises(NotImplementedError, match="chưa được triển khai"):
        check_modality(m)


def test_unknown_value_is_rejected():
    with pytest.raises(ValueError, match="không hợp lệ"):
        check_modality("audio")
