"""Kiểm thử quản lý thư mục kết quả (thành viên A): python -m pytest tests -q"""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.utils.run_manager import RunManager  # noqa: E402


def test_runs_never_overwrite_each_other(tmp_path):
    runs = [RunManager(tmp_path, "tvsum", "baseline") for _ in range(3)]
    assert [r.run_id for r in runs] == ["run_001", "run_002", "run_003"]
    assert len({r.run_dir for r in runs}) == 3
    assert all(r.run_dir.is_dir() for r in runs)


def test_each_dataset_and_model_has_its_own_counter(tmp_path):
    a = RunManager(tmp_path, "tvsum", "baseline")
    b = RunManager(tmp_path, "tvsum", "mlp")
    c = RunManager(tmp_path, "summe", "baseline")
    assert a.run_id == b.run_id == c.run_id == "run_001"
    assert a.run_dir.parent != b.run_dir.parent
    assert a.run_dir.parent != c.run_dir.parent
    assert a.run_dir.parent == tmp_path / "tvsum" / "baseline"


def test_counter_continues_after_existing_runs(tmp_path):
    (tmp_path / "tvsum" / "baseline" / "run_007").mkdir(parents=True)
    assert RunManager(tmp_path, "tvsum", "baseline").run_id == "run_008"


def test_save_json_handles_numpy_and_nan(tmp_path):
    run = RunManager(tmp_path, "tvsum", "baseline")
    run.save_json(
        "metrics.json",
        {"f1": np.float32(0.5), "n": np.int64(3), "pred": np.array([0.1, 0.2]), "bad": np.float64("nan")},
    )
    data = json.loads(run.path("metrics.json").read_text(encoding="utf-8"))
    assert data["n"] == 3
    assert abs(data["f1"] - 0.5) < 1e-6
    assert data["pred"] == [0.1, 0.2] or np.allclose(data["pred"], [0.1, 0.2])
    assert data["bad"] is None
