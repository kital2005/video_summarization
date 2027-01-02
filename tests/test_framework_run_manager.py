import json
import sys
from datetime import datetime
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.utils.run_manager import RunManager, build_run_name  # noqa: E402


def test_run_name_matches_supervisor_example():
    name = build_run_name("summe", "baseline", 40, 42,
                          ["dataset=summe", "model=baseline", "train.epochs=40",
                           "evaluation.export_video=true", "seed=42"],
                          now=datetime(2026, 12, 24, 12, 10))
    assert name == "summe_baseline_ep40_s42_1224_1210"


def test_run_name_includes_changed_params():
    name = build_run_name("tvsum", "baseline", 50, 42,
                          ["train.lr=0.0005", "train.batch_size=4", "model.hidden_dim=128",
                           "evaluation.fold=0", "output.root=outputs/x"],
                          now=datetime(2026, 12, 24, 9, 5))
    assert name == "tvsum_baseline_ep50_s42_lr0.0005_bs4_h128_fold0_1224_0905"


def test_run_name_shows_preprocess_and_early_stopping():
    name = build_run_name("tvsum", "baseline", 50, 42,
                          ["preprocess=smooth", "preprocess.window=7", "train.early_stopping.enabled=true",
                           "train.early_stopping.patience=5"],
                          now=datetime(2026, 12, 24, 9, 5))
    assert name == "tvsum_baseline_ep50_s42_smooth_w7_es_pat5_1224_0905"


def test_runs_never_overwrite_each_other(tmp_path):
    runs = [RunManager(tmp_path, "tvsum", "baseline", "same_name") for _ in range(3)]
    assert [r.run_id for r in runs] == ["same_name", "same_name_2", "same_name_3"]
    assert all(r.run_dir.is_dir() for r in runs)
    assert runs[0].run_dir == tmp_path / "tvsum" / "baseline" / "same_name_running"


def test_new_run_does_not_reuse_name_of_finished_run(tmp_path):
    (tmp_path / "tvsum" / "baseline" / "same_name_done").mkdir(parents=True)
    assert RunManager(tmp_path, "tvsum", "baseline", "same_name").run_id == "same_name_2"


def test_save_json_handles_numpy_and_nan(tmp_path):
    run = RunManager(tmp_path, "tvsum", "baseline", "r")
    run.save_json(
        "metrics.json",
        {"f1": np.float32(0.5), "n": np.int64(3), "pred": np.array([0.1, 0.2]), "bad": np.float64("nan")},
    )
    data = json.loads(run.path("metrics.json").read_text(encoding="utf-8"))
    assert data["n"] == 3
    assert abs(data["f1"] - 0.5) < 1e-6
    assert data["pred"] == [0.1, 0.2] or np.allclose(data["pred"], [0.1, 0.2])
    assert data["bad"] is None
