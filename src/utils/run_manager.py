"""Mỗi lần chạy tạo một thư mục riêng, tên cho biết thí nghiệm:

outputs/<dataset>/<model>/<dataset>_<model>_ep<epochs>_s<seed>[_tham số đã đổi]_<MMDD>_<HHMM>
ví dụ: summe_baseline_ep40_s42_1224_1210
"""
import json
import re
from datetime import datetime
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


# Tên viết tắt cho tham số hay đổi; tham số khác dùng nguyên tên cuối (vd model.num_layers -> num_layers)
_SHORT = {"lr": "lr", "batch_size": "bs", "weight_decay": "wd", "hidden_dim": "h", "dropout": "do",
          "budget": "b", "folds": "k", "fold": "fold", "split_seed": "split", "optimizer": "", "loss": ""}
_MAX_TAGS = 60  # giới hạn độ dài để đường dẫn trên Windows không quá dài


def changed_tags(overrides) -> str:
    """Các tham số train/model/evaluation truyền trên dòng lệnh -> chuỗi ngắn, vd "lr0.0005_bs4"."""
    tags = []
    for item in overrides or []:
        key, sep, value = str(item).lstrip("+").partition("=")
        group, _, leaf = key.rpartition(".")
        # epochs đã có sẵn trong tên; dataset, model, seed cũng vậy
        # export_video chỉ bật/tắt việc xuất video, không đổi thí nghiệm nên không đưa vào tên
        skip = key in ("train.epochs", "evaluation.export_video")
        if not sep or group.split(".")[0] not in ("train", "model", "evaluation") or skip:
            continue
        tag = re.sub(r"[^A-Za-z0-9.-]+", "-", f"{_SHORT.get(leaf, leaf)}{value}").strip("-.")
        if tag:
            tags.append(tag)
    return "_".join(tags)[:_MAX_TAGS].rstrip("_-.")


def build_run_name(dataset_name, model_name, epochs, seed, overrides=None, now=None) -> str:
    now = now or datetime.now()
    parts = [dataset_name, model_name, f"ep{epochs}", f"s{seed}", changed_tags(overrides), f"{now:%m%d_%H%M}"]
    return "_".join(str(p) for p in parts if p)


class RunManager:
    def __init__(self, root, dataset_name: str, model_name: str, run_name: str):
        base = resolve_path(root) / dataset_name / model_name
        base.mkdir(parents=True, exist_ok=True)

        run_dir, n = base / run_name, 1
        while True:  # mkdir không ghi đè: chạy trùng tên trong cùng phút thì thêm _2, _3, ...
            try:
                run_dir.mkdir()
                break
            except FileExistsError:
                n += 1
                run_dir = base / f"{run_name}_{n}"
        self.run_dir = run_dir
        self.run_id = run_dir.name

    def path(self, name: str) -> Path:
        return self.run_dir / name

    def save_config(self, cfg) -> None:
        OmegaConf.save(cfg, self.path("config.yaml"), resolve=True)

    def save_json(self, name: str, obj) -> None:
        with open(self.path(name), "w", encoding="utf-8") as f:
            json.dump(_clean(obj), f, indent=2, ensure_ascii=False, allow_nan=False)
