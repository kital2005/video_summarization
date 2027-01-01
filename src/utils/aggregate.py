import json

import pandas as pd

from .paths import resolve_path

CONFIG_KEYS = ["dataset", "model", "model_params", "preprocess", "lr", "batch_size", "epochs", "weight_decay",
               "optimizer", "loss", "grad_clip", "early_stopping", "folds", "split_file", "budget", "modality"]


def _describe(params: dict) -> str:
    return ", ".join(f"{k}={v}" for k, v in sorted(params.items()))


def _describe_preprocess(cfg: dict) -> str:
    params = _describe({k: v for k, v in cfg.items() if k != "name"})
    return cfg.get("name", "none") + (f" ({params})" if params else "")


def _describe_early_stopping(cfg: dict) -> str:
    return _describe({k: v for k, v in cfg.items() if k != "enabled"}) if cfg.get("enabled") else "off"


def collect_runs(root) -> pd.DataFrame:
    root = resolve_path(root)
    rows = []
    for mpath in sorted(root.glob("*/*/*/metrics.json")):
        try:
            with open(mpath, "r", encoding="utf-8") as f:
                m = json.load(f)
        except Exception:
            continue
        tr = m.get("train", {})
        ev = m.get("evaluation") or {}
        coverage = m.get("coverage")
        if coverage is None:
            ratios = [f.get("summary_ratio") for f in m.get("per_fold", []) if f.get("summary_ratio") is not None]
            coverage = sum(ratios) / len(ratios) if ratios else None
        rows.append(
            {
                "run": str(mpath.parent.relative_to(root)),
                "dataset": m.get("dataset"),
                "model": m.get("model"),
                "model_params": _describe(m.get("model_params", {})),
                "preprocess": _describe_preprocess(m.get("preprocess", {})),
                "lr": tr.get("lr"),
                "batch_size": tr.get("batch_size"),
                "epochs": tr.get("epochs"),
                "weight_decay": tr.get("weight_decay"),
                "optimizer": tr.get("optimizer"),
                "loss": tr.get("loss"),
                "grad_clip": tr.get("grad_clip"),
                "early_stopping": _describe_early_stopping(tr.get("early_stopping", {})),
                "modality": m.get("modality", "video"),
                "budget": ev.get("budget"),
                "seed": m.get("seed"),
                "folds": ",".join(str(f) for f in m.get("folds_run", [])),
                "split_file": m.get("split_file"),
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

    g = df.groupby(CONFIG_KEYS, dropna=False)
    table = g.agg(
        runs=("run", "count"),
        seeds=("seed", lambda s: ",".join(str(v) for v in sorted(s.dropna().unique()))),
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
    out = table[
        ["Model", "Dataset", "F1 (%)", "Spearman", "Kendall", "Coverage (%)",
         "Budget (%)", "runs", "seeds", "model_params", "preprocess", "lr", "batch_size", "epochs", "weight_decay",
         "optimizer", "loss", "grad_clip", "early_stopping", "folds", "split_file", "modality", "Thời gian train (s)",
         "num_params"]
    ]
    out.to_csv(root / "summary.csv", index=False)
    md = _md_table(out)
    (root / "summary.md").write_text(md + "\n", encoding="utf-8")
    if verbose:
        print("\nBảng tổng hợp (outputs/summary.md):\n" + md + "\n")
    return out
