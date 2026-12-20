"""Tạo dữ liệu giả cùng định dạng h5 của TVSum (kèm video nhỏ) để kiểm tra khung chạy.

    python scripts/make_dummy_data.py                # tạo datasets/dummy/
    python scripts/make_dummy_data.py --n_videos 30 --dim 64 --no_video

Đặc trưng được sinh có chứa tín hiệu liên quan đến gtscore nên model học được (F1 cao hơn ngẫu nhiên).
Dữ liệu này CHỈ để kiểm tra pipeline, không dùng để báo cáo kết quả thực nghiệm.
"""
import argparse
from pathlib import Path

import h5py
import numpy as np


def make_video(path: Path, n_frames: int, fps: int, rng) -> None:
    import cv2

    w = h = 64
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
    base = rng.randint(0, 255, size=3)
    for i in range(n_frames):
        frame = np.zeros((h, w, 3), dtype=np.uint8)
        frame[:] = (base + i * 3) % 255
        cv2.putText(frame, str(i % 1000), (2, 36), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
        writer.write(frame)
    writer.release()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="datasets/dummy")
    ap.add_argument("--n_videos", type=int, default=20)
    ap.add_argument("--dim", type=int, default=64)
    ap.add_argument("--n_users", type=int, default=5)
    ap.add_argument("--step", type=int, default=15, help="số frame giữa hai lần lấy mẫu (picks)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--no_video", action="store_true")
    args = ap.parse_args()

    rng = np.random.RandomState(args.seed)
    root = Path(args.out)
    (root / "video").mkdir(parents=True, exist_ok=True)
    direction = rng.randn(args.dim).astype(np.float32)
    direction /= np.linalg.norm(direction)

    with h5py.File(root / "dummy_tvsum.h5", "w") as f:
        for v in range(1, args.n_videos + 1):
            T = rng.randint(40, 81)
            n_frames = T * args.step
            picks = np.arange(T) * args.step

            t = np.arange(T)
            raw = sum(rng.uniform(0.5, 1.5) * np.sin(t / rng.uniform(3, 12) + rng.uniform(0, 6)) for _ in range(3))
            raw = raw + 0.3 * rng.randn(T)
            gtscore = ((raw - raw.min()) / (raw.max() - raw.min())).astype(np.float32)

            feats = (0.5 * rng.randn(T, args.dim) + 3.0 * gtscore[:, None] * direction[None, :]).astype(np.float32)

            # phân đoạn (shot): độ dài 5..15 mẫu, đổi sang chỉ số frame (kết thúc bao gồm)
            bounds, s = [], 0
            while s < T:
                e = min(T, s + rng.randint(5, 16))
                bounds.append((s * args.step, e * args.step - 1))
                s = e
            cps = np.array(bounds, dtype=np.int64)
            nfps = (cps[:, 1] - cps[:, 0] + 1).astype(np.int64)

            user_summary = np.zeros((args.n_users, n_frames), dtype=np.float32)
            for u in range(args.n_users):
                noisy = gtscore + 0.15 * rng.randn(T)
                frame_sc = np.repeat(noisy, args.step)[:n_frames]
                shot_sc = np.array([frame_sc[a : b + 1].mean() for a, b in cps])
                order = np.argsort(-shot_sc)
                used = 0
                for i in order:
                    if used + nfps[i] <= 0.15 * n_frames:
                        user_summary[u, cps[i, 0] : cps[i, 1] + 1] = 1
                        used += nfps[i]
            gtsummary = (user_summary.mean(0) > 0.5).astype(np.float32)

            name = f"dummy_{v:03d}"
            g = f.create_group(f"video_{v}")
            g["features"] = feats
            g["gtscore"] = gtscore
            g["gtsummary"] = gtsummary
            g["change_points"] = cps
            g["n_frames"] = n_frames
            g["n_frame_per_seg"] = nfps
            g["picks"] = picks
            g["user_summary"] = user_summary
            g["video_name"] = name

            if not args.no_video:
                make_video(root / "video" / f"{name}.mp4", n_frames, args.step, rng)

    print(f"Đã tạo {args.n_videos} video giả tại {root}/ (h5: dummy_tvsum.h5)")


if __name__ == "__main__":
    main()
