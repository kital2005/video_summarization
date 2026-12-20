"""Từ điểm quan trọng dự đoán tạo bản tóm tắt: nội suy về frame, chọn phân đoạn bằng knapsack."""
from pathlib import Path

import numpy as np


def knapsack(values, weights, capacity: int) -> list:
    """Knapsack 0/1 bằng quy hoạch động. Trả về chỉ số các phân đoạn được chọn."""
    values = np.asarray(values, dtype=np.float64)
    weights = np.asarray(weights, dtype=np.int64)
    n = len(values)
    capacity = int(capacity)
    dp = np.zeros((n + 1, capacity + 1), dtype=np.float64)
    for i in range(1, n + 1):
        w, v = int(weights[i - 1]), values[i - 1]
        dp[i] = dp[i - 1]
        if 0 < w <= capacity:
            dp[i, w:] = np.maximum(dp[i - 1, w:], dp[i - 1, : capacity + 1 - w] + v)
    chosen, c = [], capacity
    for i in range(n, 0, -1):
        if dp[i, c] != dp[i - 1, c]:
            chosen.append(i - 1)
            c -= int(weights[i - 1])
    return chosen[::-1]


def upsample_scores(scores, n_frames: int, picks) -> np.ndarray:
    """Điểm theo frame đã lấy mẫu (picks) -> điểm cho từng frame của video gốc."""
    scores = np.asarray(scores, dtype=np.float32)
    picks = np.asarray(picks, dtype=np.int64)
    if len(scores) != len(picks):
        raise ValueError(f"len(scores)={len(scores)} khác len(picks)={len(picks)}")
    frame_scores = np.zeros(n_frames, dtype=np.float32)
    bounds = np.append(picks, n_frames)
    for i in range(len(picks)):
        frame_scores[bounds[i] : bounds[i + 1]] = scores[i]
    return frame_scores


def generate_summary(scores, cps, n_frames: int, nfps, picks, budget: float = 0.15) -> np.ndarray:
    """Trả về vector nhị phân (n_frames,): 1 = frame nằm trong bản tóm tắt."""
    cps = np.asarray(cps, dtype=np.int64)
    nfps = np.asarray(nfps, dtype=np.int64)
    frame_scores = upsample_scores(scores, n_frames, picks)
    shot_scores = np.array([frame_scores[s : e + 1].mean() for s, e in cps], dtype=np.float64)
    capacity = int(n_frames * budget)
    chosen = knapsack(shot_scores, nfps, capacity)
    summary = np.zeros(n_frames, dtype=np.int8)
    for i in chosen:
        s, e = cps[i]
        summary[s : e + 1] = 1
    return summary


def find_video_file(video_dir, video_name: str):
    if video_dir is None:
        return None
    for ext in (".mp4", ".avi", ".mkv", ".webm", ".mov"):
        p = Path(video_dir) / f"{video_name}{ext}"
        if p.exists():
            return p
    return None


def write_summary_video(video_path, frame_summary, out_path) -> int:
    """Ghi video tóm tắt từ video gốc. Trả về số frame đã ghi."""
    import cv2

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise IOError(f"Không mở được video: {video_path}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    writer = cv2.VideoWriter(str(out_path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
    written, idx = 0, 0
    while idx < len(frame_summary):
        ok, frame = cap.read()
        if not ok:
            break
        if frame_summary[idx]:
            writer.write(frame)
            written += 1
        idx += 1
    cap.release()
    writer.release()
    return written
