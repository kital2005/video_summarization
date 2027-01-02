import json
import logging
import re
from pathlib import Path

import numpy as np
import pytest
import torch
from omegaconf import OmegaConf

from src import experiment
from src.utils.logger import get_logger
from src.utils import run_manager
from src.utils.run_manager import RunManager

N_VIDEOS, N_FRAMES, STEP = 10, 120, 10


class FakeDataset:
    feature_dim = 4
    keys = [f"video_{i}" for i in range(N_VIDEOS)]

    def __init__(self, h5_path, cache=True):
        pass

    def __len__(self):
        return N_VIDEOS

    def samples(self, keys):
        cps = np.array([[i, i + 9] for i in range(0, N_FRAMES, 10)])
        gtscore = np.linspace(0, 1, N_FRAMES // STEP)
        user_summary = np.zeros((2, N_FRAMES))
        user_summary[:, -10:] = 1
        meta = {"cps": cps, "n_frames": N_FRAMES, "nfps": np.full(len(cps), 10),
                "picks": np.arange(0, N_FRAMES, STEP), "gtscore": gtscore, "user_summary": user_summary}
        features = torch.from_numpy(np.ones((N_FRAMES // STEP, 4), dtype=np.float32))
        return [{"video_key": k, "video_name": k, "visual_features": features, "segment_metadata": meta} for k in keys]


class FakeModel:
    def parameters(self):
        return []


class FakeTrainer:
    fits = 0
    error = None

    def __init__(self, *args, **kwargs):
        pass

    def fit(self, samples, val_samples):
        type(self).fits += 1
        if self.error is not None and self.fits == 3:
            raise self.error
        return {"loss": [0.2, 0.1], "epochs_run": 2, "best_epoch": 2, "train_time_sec": 1.0}

    def predict(self, sample):
        return sample["segment_metadata"]["gtscore"]


@pytest.fixture
def run(tmp_path, monkeypatch):
    h5_path = tmp_path / "data.h5"
    h5_path.write_bytes(b"fake")
    cfg = OmegaConf.load("configs/default.yaml")
    cfg.pop("hydra")
    cfg.dataset = OmegaConf.load("configs/dataset/dummy.yaml")
    cfg.preprocess = {"name": "none"}
    cfg.dataset.h5_path = str(h5_path)
    cfg.model.name = "fake"
    cfg.device = "cpu"
    cfg.evaluation.export_video = False
    cfg.output.root = str(tmp_path / "outputs")
    cfg.output.save_checkpoint = False

    class RunTrainer(FakeTrainer):
        pass

    monkeypatch.setattr(experiment, "VideoSummDataset", FakeDataset)
    monkeypatch.setattr(experiment, "build_model", lambda *args, **kwargs: FakeModel())
    monkeypatch.setattr(experiment, "Trainer", RunTrainer)

    def _run(error=None, **changes):
        RunTrainer.error = error
        for key, value in changes.items():
            OmegaConf.update(cfg, key.replace("__", "."), value)
        if error is None:
            experiment.run_experiment(cfg)
        else:
            with pytest.raises(type(error)):
                experiment.run_experiment(cfg)
        return next((tmp_path / "outputs" / "dummy" / "fake").iterdir())

    yield _run
    get_logger("vsum")


def _read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def test_finished_run_is_done_with_one_file_per_fold(run):
    run_dir = run()
    assert run_dir.name.endswith("_done")
    status = _read(run_dir / "status.json")
    assert status["status"] == "done"
    assert status["folds_done"] == status["folds_planned"] == [0, 1, 2, 3, 4]
    assert status["started_at"] <= status["finished_at"]

    folds = [_read(run_dir / f"metrics_fold{k}.json") for k in range(5)]
    assert len(list(run_dir.glob("metrics_fold*.json"))) == 5
    tested = [v["video"] for fold in folds for v in fold["per_video"]]
    assert sorted(tested) == sorted(FakeDataset.keys)
    for fold in folds:
        assert not set(fold["train_videos"]) & {v["video"] for v in fold["per_video"]}
    assert _read(run_dir / "metrics.json")["f1"] == pytest.approx(np.mean([fold["f1"] for fold in folds]))


@pytest.mark.parametrize(
    "error, expected", [(KeyboardInterrupt(), "interrupted"), (ValueError("lỗi thử"), "failed")]
)
def test_stopped_run_is_marked_and_keeps_finished_folds(run, error, expected):
    run_dir = run(error)
    assert run_dir.name.endswith(f"_{expected}")
    status = _read(run_dir / "status.json")
    assert status["status"] == expected
    assert status["finished_at"] is not None
    assert status["folds_done"] == [0, 1]
    assert sorted(p.name for p in run_dir.glob("metrics*.json")) == ["metrics_fold0.json", "metrics_fold1.json"]
    assert f"Trạng thái: {expected}" in (run_dir / "log.txt").read_text(encoding="utf-8")


def test_status_is_running_during_run(tmp_path):
    run = RunManager(tmp_path, "tvsum", "baseline", "r")
    with run.track_status(logging.getLogger("test_status")):
        assert _read(run.path("status.json"))["status"] == "running"
        assert run.run_dir.name == "r_running"
    assert run.run_dir.name == "r_done"


def test_results_are_kept_when_folder_cannot_be_renamed(run, monkeypatch):
    def locked(self, target):
        raise PermissionError("thư mục đang mở")

    monkeypatch.setattr(Path, "rename", locked)
    monkeypatch.setattr(run_manager.time, "sleep", lambda seconds: None)
    run_dir = run()
    assert run_dir.name.endswith("_running")
    assert _read(run_dir / "status.json")["status"] == "done"
    assert (run_dir / "metrics.json").exists()
    assert "Không đổi được tên thư mục" in (run_dir / "log.txt").read_text(encoding="utf-8")


def test_every_log_line_has_date_and_time(tmp_path):
    logger = get_logger("test_log", tmp_path / "log.txt")
    logger.info("bắt đầu")
    get_logger("test_log")
    line = (tmp_path / "log.txt").read_text(encoding="utf-8")
    assert re.match(r"\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2} \| INFO \| bắt đầu", line)


def test_validation_videos_are_separate_from_train_and_test(run):
    run_dir = run(train__early_stopping__enabled=True)
    for k in range(5):
        fold = _read(run_dir / f"metrics_fold{k}.json")
        train, val, test = set(fold["train_videos"]), set(fold["val_videos"]), {v["video"] for v in fold["per_video"]}
        assert (len(train), len(val), len(test)) == (6, 2, 2)
        assert train | val | test == set(FakeDataset.keys)


def test_subsampled_run_is_evaluated_on_original_length(run):
    run_dir = run(preprocess={"name": "subsample", "stride": 3})
    with np.load(run_dir / "predictions.npz") as predictions:
        assert {len(predictions[k]) for k in predictions.files} == {N_FRAMES // STEP}
    assert _read(run_dir / "metrics.json")["preprocess"] == {"name": "subsample", "stride": 3}
