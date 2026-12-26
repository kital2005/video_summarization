import warnings

import numpy as np
from scipy.stats import kendalltau, spearmanr

from .summary import generate_summary


def f1_against_users(machine_summary, user_summary, eval_metric: str = "avg") -> float:
    machine = np.asarray(machine_summary, dtype=np.float32)
    user_summary = np.asarray(user_summary, dtype=np.float32)
    n = min(len(machine), user_summary.shape[1])
    machine = machine[:n]
    f1s = []
    for user in user_summary[:, :n]:
        overlap = float((machine * user).sum())
        p = overlap / (machine.sum() + 1e-8)
        r = overlap / (user.sum() + 1e-8)
        f1s.append(0.0 if p + r == 0 else 2 * p * r / (p + r))
    return float(np.max(f1s) if eval_metric == "max" else np.mean(f1s))


def rank_correlations(pred_scores, gtscore) -> dict:
    pred = np.asarray(pred_scores, dtype=np.float64)
    gt = np.asarray(gtscore, dtype=np.float64)
    if gt.shape != pred.shape or len(pred) < 2:
        return {"spearman": float("nan"), "kendall": float("nan")}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        sp = spearmanr(pred, gt)[0]
        kd = kendalltau(pred, gt)[0]
    return {"spearman": float(sp), "kendall": float(kd)}


def evaluate_video(scores, meta: dict, budget: float = 0.15, eval_metric: str = "avg"):
    summary = generate_summary(
        scores, meta["cps"], meta["n_frames"], meta["nfps"], meta["picks"], budget
    )
    result = {"summary_ratio": float(summary.mean())}
    if meta.get("user_summary") is not None:
        result["f1"] = f1_against_users(summary, meta["user_summary"], eval_metric)
    else:
        result["f1"] = float("nan")
    if meta.get("gtscore") is not None:
        result.update(rank_correlations(scores, meta["gtscore"]))
    else:
        result.update({"spearman": float("nan"), "kendall": float("nan")})
    return result, summary


def average_metrics(per_video: list) -> dict:
    out = {}
    for k in ("f1", "spearman", "kendall", "summary_ratio"):
        vals = np.array([v[k] for v in per_video], dtype=np.float64)
        out[k] = float(np.nanmean(vals)) if np.isfinite(vals).any() else float("nan")
    return out
