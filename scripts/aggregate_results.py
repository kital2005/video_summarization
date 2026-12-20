"""Tổng hợp thủ công các lần chạy trong outputs/ (main.py cũng tự gọi sau mỗi lần chạy).

    python scripts/aggregate_results.py --root outputs
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.utils.aggregate import aggregate  # noqa: E402

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="outputs")
    args = ap.parse_args()
    out = aggregate(args.root)
    if out.empty:
        print("Chưa có lần chạy nào trong", args.root)
