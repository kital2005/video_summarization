"""Mỗi lần chạy tạo một thư mục riêng: outputs/<dataset>/<model>/run_001, run_002, ..."""
import json
from pathlib import Path

import numpy as np
from omegaconf import OmegaConf

from .paths import resolve_path


def _clean(o):
    """Đổi về kiểu JSON thuần: numpy -> số Python, NaN/inf -> None (JSON hợp lệ, mọi công cụ đọc được)."""
    if isinstance(o, dict):
        return {k: _clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_clean(v) for v in o]
    if isinstance(o, np.ndarray):
        return _clean(o.tolist())
    if isinstance(o, np.integer):
        return int(o)
    if isinstance(o, (float, np.floating)):
        f = float(o)
        return f if np.isfinite(f) else None
    if isinstance(o, Path):
        return str(o)
    return o


class RunManager:
    def __init__(self, root, dataset_name: str, model_name: str):
        base = resolve_path(root) / dataset_name / model_name
        base.mkdir(parents=True, exist_ok=True)

        existing = []
        for p in base.glob("run_*"):
            tail = p.name.split("_", 1)[1]
            if tail.isdigit():
                existing.append(int(tail))
        n = (max(existing) if existing else 0) + 1

        while True:  # mkdir không ghi đè: nếu trùng thì thử số tiếp theo
            run_dir = base / f"run_{n:03d}"
            try:
                run_dir.mkdir()
                break
            except FileExistsError:
                n += 1
        self.run_dir = run_dir
        self.run_id = run_dir.name

    def path(self, name: str) -> Path:
        return self.run_dir / name

    def save_config(self, cfg) -> None:
        OmegaConf.save(cfg, self.path("config.yaml"), resolve=True)

    def save_json(self, name: str, obj) -> None:
        with open(self.path(name), "w", encoding="utf-8") as f:
            json.dump(_clean(obj), f, indent=2, ensure_ascii=False, allow_nan=False)
