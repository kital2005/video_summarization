"""Tổng hợp mọi metrics.json trong outputs/ thành bảng CSV và Markdown."""
import json

import pandas as pd

from .paths import resolve_path


def collect_runs(root) -> pd.DataFrame:
    root = resolve_path(root)
    rows = []
    for mpath in sorted(root.glob("*/*/run_*/metrics.json")):
        try:
            with open(mpath, "r", encoding="utf-8") as f:
                m = json.load(f)
        except Exception:
            continue
        tr = m.get("train", {})
        coverage = m.get("coverage")
        if coverage is None:  # kết quả cũ chưa có trường coverage: tính từ các fold
            ratios = [f.get("summary_ratio") for f in m.get("per_fold", []) if f.get("summary_ratio") is not None]
            coverage = sum(ratios) / len(ratios) if ratios else None
        rows.append(
            {
                "run": str(mpath.parent.relative_to(root)),
                "dataset": m.get("dataset"),
                "model": m.get("model"),
                "model_params": ", ".join(f"{k}={v}" for k, v in sorted(m.get("model_params", {}).items())),
                "lr": tr.get("lr"),
                "batch_size": tr.get("batch_size"),
                "epochs": tr.get("epochs"),
                "modality": m.get("modality", "video"),
                "budget": (m.get("evaluation") or {}).get("budget"),
                "seed": m.get("seed"),
                "folds": len(m.get("folds_run", [])),
                "f1": m.get("f1"),
                "spearman": m.get("spearman"),
                "kendall": m.get("kendall"),
                "coverage": coverage,
                "train_time_sec": m.get("train_time_sec"),
                "inference_time_sec": m.get("inference_time_sec"),
                "num_params": m.get("num_params"),
            }
        )
    return pd.DataFrame(rows)


def _md_table(df: pd.DataFrame) -> str:
    cols = list(df.columns)
    lines = ["| " + " | ".join(cols) + " |", "|" + "|".join(["---"] * len(cols)) + "|"]
    for _, r in df.iterrows():
        lines.append("| " + " | ".join(str(r[c]) for c in cols) + " |")
    return "\n".join(lines)


def aggregate(root="outputs", verbose: bool = True) -> pd.DataFrame:
    root = resolve_path(root)
    df = collect_runs(root)
    if df.empty:
        return df
    df.to_csv(root / "summary_runs.csv", index=False)

    # Chỉ gộp các lần chạy cùng cấu hình (khác seed thì gộp để tính trung bình ± độ lệch chuẩn);
    # khác ngân sách hoặc modality là thí nghiệm khác nên không được gộp chung.
    keys = ["dataset", "model", "model_params", "lr", "batch_size", "epochs", "folds", "budget", "modality"]
    g = df.groupby(keys, dropna=False)
    table = g.agg(
        runs=("run", "count"),
        f1_mean=("f1", "mean"),
        f1_std=("f1", "std"),
        spearman=("spearman", "mean"),
        kendall=("kendall", "mean"),
        coverage=("coverage", "mean"),
        train_time_sec=("train_time_sec", "mean"),
        num_params=("num_params", "first"),
    ).reset_index()
    table["F1 (%)"] = table.apply(
        lambda r: f"{r.f1_mean*100:.2f}" + (f" ± {r.f1_std*100:.2f}" if r.runs > 1 and r.f1_std == r.f1_std else ""),
        axis=1,
    )
    table["Spearman"] = table["spearman"].map(lambda v: f"{v:.4f}")
    table["Kendall"] = table["kendall"].map(lambda v: f"{v:.4f}")
    table["Coverage (%)"] = table["coverage"].map(lambda v: "-" if v != v else f"{v*100:.1f}")
    table["Budget (%)"] = table["budget"].map(lambda v: "-" if v != v else f"{v*100:.0f}")
    table["Thời gian train (s)"] = table["train_time_sec"].map(lambda v: f"{v:.1f}")
    table = table.rename(columns={"model": "Model", "dataset": "Dataset"})
    # Ba cột đầu theo mẫu bảng của đề (Model, Dataset, F1, Spearman, Kendall) + Coverage; sau đó là cấu hình
    out = table[
        ["Model", "Dataset", "F1 (%)", "Spearman", "Kendall", "Coverage (%)",
         "Budget (%)", "runs", "model_params", "lr", "batch_size", "epochs", "Thời gian train (s)", "num_params"]
    ]
    out.to_csv(root / "summary.csv", index=False)
    md = _md_table(out)
    (root / "summary.md").write_text(md + "\n", encoding="utf-8")
    if verbose:
        print("\nBảng tổng hợp (outputs/summary.md):\n" + md + "\n")
    return out
