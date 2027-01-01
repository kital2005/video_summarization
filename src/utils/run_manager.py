import json
import re
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path

import numpy as np
from omegaconf import OmegaConf

from .paths import resolve_path


def _clean(o):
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


_SHORT = {"lr": "lr", "batch_size": "bs", "weight_decay": "wd", "hidden_dim": "h", "dropout": "do",
          "budget": "b", "folds": "k", "fold": "fold", "split_seed": "split", "optimizer": "", "loss": ""}
_MAX_TAGS = 60  # giới hạn độ dài để đường dẫn trên Windows không quá dài


def changed_tags(overrides) -> str:
    tags = []
    for item in overrides or []:
        key, sep, value = str(item).lstrip("+").partition("=")
        group, _, leaf = key.rpartition(".")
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


def timestamp() -> str:
    return datetime.now().isoformat(sep=" ", timespec="seconds")


class RunManager:
    def __init__(self, root, dataset_name: str, model_name: str, run_name: str):
        base = resolve_path(root) / dataset_name / model_name
        base.mkdir(parents=True, exist_ok=True)

        run_dir, n = base / run_name, 1
        while True:
            try:
                run_dir.mkdir()
                break
            except FileExistsError:
                n += 1
                run_dir = base / f"{run_name}_{n}"
        self.run_dir = run_dir
        self.run_id = run_dir.name
        self.status = {}

    def path(self, name: str) -> Path:
        return self.run_dir / name

    def save_config(self, cfg) -> None:
        OmegaConf.save(cfg, self.path("config.yaml"), resolve=True)

    def save_json(self, name: str, obj) -> None:
        with open(self.path(name), "w", encoding="utf-8") as f:
            json.dump(_clean(obj), f, indent=2, ensure_ascii=False, allow_nan=False)

    def update_status(self, **fields) -> None:
        self.status.update(fields)
        self.save_json("status.json", self.status)

    @contextmanager
    def track_status(self, logger):
        self.update_status(status="running", started_at=timestamp(), finished_at=None, folds_done=[], error=None)
        logger.info("Trạng thái: running")
        try:
            yield
        except KeyboardInterrupt:
            self.update_status(status="interrupted", finished_at=timestamp())
            logger.warning("Trạng thái: interrupted")
            raise
        except Exception as e:
            self.update_status(status="failed", finished_at=timestamp(), error=f"{type(e).__name__}: {e}")
            logger.exception("Trạng thái: failed")
            raise
        self.update_status(status="done", finished_at=timestamp())
        logger.info("Trạng thái: done")
