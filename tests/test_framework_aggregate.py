"""Kiểm thử tổng hợp kết quả tự động (thành viên A): python -m pytest tests -q"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.utils.aggregate import aggregate, collect_runs  # noqa: E402


def _fake_run(root, dataset, model, run_id, f1, lr=0.0001, hidden_dim=256):
    d = root / dataset / model / run_id
    d.mkdir(parents=True)
    metrics = {
        "run_id": run_id,
        "dataset": dataset,
        "model": model,
        "model_params": {"hidden_dim": hidden_dim},
        "seed": 42,
        "train": {"lr": lr, "batch_size": 8, "epochs": 10},
        "folds_run": [0, 1, 2, 3, 4],
        "f1": f1,
        "spearman": 0.2,
        "kendall": 0.15,
        "train_time_sec": 12.0,
        "inference_time_sec": 0.5,
        "num_params": 1000,
    }
    (d / "metrics.json").write_text(json.dumps(metrics), encoding="utf-8")


def test_collect_runs_reads_every_metrics_file(tmp_path):
    _fake_run(tmp_path, "tvsum", "baseline", "run_001", 0.50)
    _fake_run(tmp_path, "tvsum", "baseline", "run_002", 0.60)
    _fake_run(tmp_path, "tvsum", "mlp", "run_001", 0.40)
    df = collect_runs(tmp_path)
    assert len(df) == 3
    assert set(df["model"]) == {"baseline", "mlp"}


def test_aggregate_writes_files_and_groups_same_config(tmp_path):
    _fake_run(tmp_path, "tvsum", "baseline", "run_001", 0.50)
    _fake_run(tmp_path, "tvsum", "baseline", "run_002", 0.60)  # cùng cấu hình: gộp thành 1 dòng
    _fake_run(tmp_path, "tvsum", "baseline", "run_003", 0.70, lr=0.001)  # khác lr: dòng riêng
    table = aggregate(tmp_path, verbose=False)
    assert (tmp_path / "summary.csv").exists()
    assert (tmp_path / "summary.md").exists()
    assert (tmp_path / "summary_runs.csv").exists()
    assert len(table) == 2
    assert sorted(table["runs"].tolist()) == [1, 2]
    assert "55.00" in " ".join(table["F1 (%)"].tolist())  # trung bình của 50 và 60


def test_aggregate_on_empty_folder_does_not_crash(tmp_path):
    assert aggregate(tmp_path, verbose=False).empty
