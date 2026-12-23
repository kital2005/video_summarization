"""Kiểm thử tổng hợp kết quả tự động (thành viên A): python -m pytest tests -q"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.utils.aggregate import aggregate, collect_runs  # noqa: E402


def _fake_run(root, dataset, model, run_id, f1, lr=0.0001, hidden_dim=256, coverage=None, per_fold=None, budget=None):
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
    if budget is not None:
        metrics["evaluation"] = {"budget": budget}
    if coverage is not None:
        metrics["coverage"] = coverage
    if per_fold is not None:
        metrics["per_fold"] = per_fold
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


def test_table_starts_with_columns_of_the_assignment_template(tmp_path):
    _fake_run(tmp_path, "tvsum", "baseline", "run_001", 0.50, coverage=0.15)
    table = aggregate(tmp_path, verbose=False)
    assert list(table.columns[:6]) == ["Model", "Dataset", "F1 (%)", "Spearman", "Kendall", "Coverage (%)"]
    assert table["Coverage (%)"].iloc[0] == "15.0"
    assert "Coverage (%)" in (tmp_path / "summary.md").read_text(encoding="utf-8")


def test_coverage_falls_back_to_per_fold_for_old_runs(tmp_path):
    # kết quả cũ chưa có trường coverage: lấy trung bình summary_ratio của các fold
    _fake_run(tmp_path, "tvsum", "baseline", "run_001", 0.50,
              per_fold=[{"summary_ratio": 0.14}, {"summary_ratio": 0.16}])
    df = collect_runs(tmp_path)
    assert abs(df["coverage"].iloc[0] - 0.15) < 1e-9


def test_missing_coverage_shows_dash_instead_of_crashing(tmp_path):
    _fake_run(tmp_path, "tvsum", "baseline", "run_001", 0.50)  # không có coverage, không có per_fold
    table = aggregate(tmp_path, verbose=False)
    assert table["Coverage (%)"].iloc[0] == "-"


def test_runs_with_different_budget_are_not_merged(tmp_path):
    # cùng mô hình, lr, epochs nhưng khác ngân sách: là hai thí nghiệm khác nhau
    _fake_run(tmp_path, "tvsum", "baseline", "run_001", 0.50, coverage=0.15, budget=0.15)
    _fake_run(tmp_path, "tvsum", "baseline", "run_002", 0.30, coverage=0.09, budget=0.10)
    table = aggregate(tmp_path, verbose=False)
    assert len(table) == 2
    assert sorted(table["Budget (%)"].tolist()) == ["10", "15"]
    assert table["runs"].tolist() == [1, 1]


def test_same_budget_different_seed_still_merged(tmp_path):
    _fake_run(tmp_path, "tvsum", "baseline", "run_001", 0.50, budget=0.15)
    _fake_run(tmp_path, "tvsum", "baseline", "run_002", 0.60, budget=0.15)
    table = aggregate(tmp_path, verbose=False)
    assert len(table) == 1 and table["runs"].iloc[0] == 2
