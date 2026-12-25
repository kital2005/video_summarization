"""Video tóm tắt giữ được âm thanh của các đoạn được chọn."""
import subprocess

import numpy as np
import pytest

from src.evaluation.summary import selected_intervals, write_summary_video


def test_selected_intervals():
    assert selected_intervals([1, 1, 0, 0, 1], 1.0) == [(0.0, 2.0), (4.0, 5.0)]


def test_summary_video_has_audio(tmp_path):
    ffmpeg = pytest.importorskip("imageio_ffmpeg").get_ffmpeg_exe()
    src, out = tmp_path / "src.mp4", tmp_path / "out.mp4"
    subprocess.run([ffmpeg, "-loglevel", "error", "-f", "lavfi", "-i", "testsrc=size=160x120:rate=10:duration=4",
                    "-f", "lavfi", "-i", "sine=duration=4", "-shortest", str(src)], check=True)
    mask = np.zeros(40, dtype=np.int8)
    mask[5:15] = mask[25:30] = 1
    assert write_summary_video(src, mask, out) == 15
    info = subprocess.run([ffmpeg, "-i", str(out)], capture_output=True, text=True).stderr
    assert "Audio:" in info and "Video:" in info
