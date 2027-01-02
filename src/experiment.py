import hashlib
import time

import numpy as np
import torch
from hydra.core.hydra_config import HydraConfig
from omegaconf import OmegaConf

from .data.dataset import VideoSummDataset
from .data.preprocessing import build_preprocessor
from .data.splits import check_splits, load_or_create_splits, split_validation
from .evaluation.metrics import average_metrics, evaluate_video
from .evaluation.summary import find_video_file, write_summary_video
from .models import build_model
from .training.trainer import Trainer
from .utils.logger import get_logger
from .utils.paths import resolve_path
from .utils.run_manager import RunManager, build_run_name, timestamp
from .utils.seed import set_seed


def _resolve_device(name: str):
    if name == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(name)


def _data_version(h5_path) -> dict:
    md5 = hashlib.md5()
    with open(h5_path, "rb") as f:
        md5.update(f.read(4 * 1024 * 1024))
    return {"file": h5_path.name, "size_bytes": h5_path.stat().st_size, "md5_head": md5.hexdigest()}


KNOWN_MODALITIES = ("video", "text", "video_text")
SUPPORTED_MODALITIES = ("video",)


def check_modality(modality: str) -> None:
    if modality not in KNOWN_MODALITIES:
        raise ValueError(
            f"modality='{modality}' không hợp lệ. Chọn một trong: {', '.join(KNOWN_MODALITIES)}"
        )
    if modality not in SUPPORTED_MODALITIES:
        raise NotImplementedError(
            f"modality='{modality}' chưa được triển khai trong Bài 1 "
            f"(hiện chỉ hỗ trợ: {', '.join(SUPPORTED_MODALITIES)}). "
            "Nhánh TEXT sẽ bổ sung ở các bài sau, xem README."
        )


# Giá trị duy nhất hiện được hỗ trợ của các điểm mở rộng
EXTENSION_DEFAULTS = {
    "model.representation.type": "direct",
    "model.representation.agnostic_dim": 128,
    "model.representation.specific_dim": 128,
    "model.alignment.type": "none",
    "model.alignment.temperature": 0.07,
    "model.fusion.type": "none",
    "model.fusion.num_heads": 4,
    "model.temporal.type": "none",
    "model.temporal.num_layers": 2,
    "model.temporal.num_heads": 4,
    "model.temporal.graph_k": 5,
    "distillation.enabled": False,
    "distillation.method": "none",
    "distillation.teacher_ckpt": None,
    "distillation.temperature": 4.0,
    "selection.method": "knapsack",
    "selection.min_budget": 0.10,
    "selection.max_budget": 0.20,
    "train.loss_weights.task": 1.0,
    "train.loss_weights.align": 0.0,
    "train.loss_weights.disentangle": 0.0,
    "train.loss_weights.kd": 0.0,
}
MODEL_EXTENSIONS = ("representation", "alignment", "fusion", "temporal")


def check_extensions(cfg) -> None:
    for key, default in EXTENSION_DEFAULTS.items():
        value = OmegaConf.select(cfg, key, default=default)
        if value != default:
            raise NotImplementedError(f"{key}={value} chưa được triển khai trong Bài 1")


def run_experiment(cfg) -> dict:
    check_modality(str(cfg.modality))
    check_extensions(cfg)
    overrides = list(HydraConfig.get().overrides.task) if HydraConfig.initialized() else []
    run_name = build_run_name(cfg.dataset.name, cfg.model.name, cfg.train.epochs, cfg.seed, overrides)
    run = RunManager(cfg.output.root, cfg.dataset.name, cfg.model.name, run_name)
    logger = get_logger("vsum", run.path("log.txt"))
    with run.track_status(logger):
        return _run(cfg, run, logger)


def _run(cfg, run: RunManager, logger) -> dict:
    run.save_config(cfg)
    logger.info(f"Thư mục kết quả: {run.run_dir}")
    logger.info(f"Cấu hình:\n{OmegaConf.to_yaml(cfg, resolve=True)}")

    device = _resolve_device(cfg.device)
    h5_path = resolve_path(cfg.dataset.h5_path)
    ds = VideoSummDataset(h5_path, cache=cfg.dataset.cache)
    feature_dim = ds.feature_dim
    if feature_dim != cfg.dataset.feature_dim:
        logger.warning(
            f"feature_dim trong config ({cfg.dataset.feature_dim}) khác dữ liệu ({feature_dim}); "
            "dùng giá trị của dữ liệu."
        )
    logger.info(f"Dữ liệu: {cfg.dataset.name}, {len(ds)} video, feature_dim={feature_dim}, device={device}")

    k = int(cfg.evaluation.folds)
    split_path = (
        resolve_path(cfg.dataset.split_file)
        if cfg.dataset.split_file
        else h5_path.parent / f"splits_{k}fold_seed{cfg.evaluation.split_seed}.json"
    )
    splits = load_or_create_splits(ds.keys, k, cfg.evaluation.split_seed, split_path)
    for warning in check_splits(splits, ds.keys, split_path.name):
        logger.warning(warning)
    fold_ids = list(range(len(splits))) if cfg.evaluation.fold < 0 else [int(cfg.evaluation.fold)]
    logger.info(f"Split: {split_path.name}; chạy các fold: {fold_ids}")
    run.update_status(folds_planned=fold_ids)

    model_cfg = {
        k_: v for k_, v in OmegaConf.to_container(cfg.model, resolve=True).items() if k_ not in MODEL_EXTENSIONS
    }
    preprocess_cfg = OmegaConf.to_container(cfg.preprocess, resolve=True)
    preprocess = build_preprocessor(preprocess_cfg)
    early_stopping = cfg.train.early_stopping
    logger.info(f"Tiền xử lý: {preprocess_cfg}")
    if early_stopping.enabled:
        logger.info(f"Early stopping: patience={early_stopping.patience}, val_ratio={early_stopping.val_ratio}")

    video_dir = resolve_path(cfg.dataset.video_dir) if cfg.dataset.video_dir else None
    budget, eval_metric = float(cfg.evaluation.budget), cfg.dataset.eval_metric

    export_video = cfg.output.save_videos and cfg.evaluation.export_video
    per_fold, all_predictions, histories = [], {}, {}
    train_time = infer_time = 0.0
    num_params = 0
    videos_written = 0

    for f in fold_ids:
        logger.info(f"=== Fold {f} ===")
        set_seed(int(cfg.seed) + f)
        model = build_model(model_cfg, input_dim=feature_dim)
        num_params = sum(p.numel() for p in model.parameters())
        trainer = Trainer(model, cfg.train, device, logger, seed=int(cfg.seed) + f)

        train_keys, val_keys = splits[f]["train"], []
        if early_stopping.enabled:
            train_keys, val_keys = split_validation(train_keys, early_stopping.val_ratio, int(cfg.seed) + f)
        train_samples, val_samples, test_samples = (
            ds.samples(keys) for keys in (train_keys, val_keys, splits[f]["test"])
        )
        info = trainer.fit([preprocess(s) for s in train_samples], [preprocess(s) for s in val_samples])
        train_time += info["train_time_sec"]
        histories[f"fold_{f}"] = info["loss"]

        t0 = time.time()
        preds = {
            s["video_key"]: preprocess.restore_scores(
                trainer.predict(preprocess(s)), len(s["segment_metadata"]["picks"])
            )
            for s in test_samples
        }
        fold_infer_time = time.time() - t0
        infer_time += fold_infer_time

        per_video, saved = [], 0
        for s in test_samples:
            res, summary = evaluate_video(preds[s["video_key"]], s["segment_metadata"], budget, eval_metric)
            res["video"] = s["video_name"]
            per_video.append(res)

            if export_video and saved < cfg.output.max_videos_per_fold:
                vpath = find_video_file(video_dir, s["video_name"])
                if vpath is not None:
                    out = run.path(f"summary_videos/{s['video_name']}_summary.mp4")
                    n = write_summary_video(vpath, summary, out)
                    saved += 1
                    videos_written += 1
                    logger.info(f"  video tóm tắt: {out.name} ({n} frame)")
        if export_video and video_dir is not None and saved == 0:
            logger.warning(f"  không tìm thấy video gốc trong {video_dir}, bỏ qua tạo video tóm tắt")

        avg = average_metrics(per_video)
        avg.update({"fold": f, "n_test_videos": len(test_samples)})
        per_fold.append(avg)
        all_predictions.update({f"{s['video_name']}": preds[s["video_key"]] for s in test_samples})
        logger.info(
            f"  Fold {f}: F1={avg['f1']*100:.2f}  Spearman={avg['spearman']:.4f}  Kendall={avg['kendall']:.4f}"
        )
        if cfg.output.save_checkpoint:
            trainer.save_checkpoint(run.path(f"checkpoint_fold{f}.pth"))
        run.save_json(
            f"metrics_fold{f}.json",
            {
                "run_id": run.run_id,
                "dataset": cfg.dataset.name,
                "model": cfg.model.name,
                "seed": int(cfg.seed),
                **avg,
                "finished_at": timestamp(),
                "train_time_sec": info["train_time_sec"],
                "inference_time_sec": fold_infer_time,
                "epochs_run": info["epochs_run"],
                "best_epoch": info["best_epoch"],
                "train_videos": [s["video_name"] for s in train_samples],
                "val_videos": [s["video_name"] for s in val_samples],
                "per_video": per_video,
                "loss": info["loss"],
                "val_loss": info.get("val_loss", []),
            },
        )
        run.update_status(folds_done=run.status["folds_done"] + [f])

    overall = {
        m: float(np.nanmean([p[m] for p in per_fold]))
        for m in ("f1", "spearman", "kendall", "summary_ratio")
    }
    f1_std = float(np.nanstd([p["f1"] for p in per_fold]))

    metrics = {
        "run_id": run.run_id,
        "status": "done",
        "dataset": cfg.dataset.name,
        "dataset_version": _data_version(h5_path),
        "model": cfg.model.name,
        "model_params": {k_: v for k_, v in model_cfg.items() if k_ != "name"},
        "preprocess": preprocess_cfg,
        "modality": str(cfg.modality),
        "seed": int(cfg.seed),
        "train": OmegaConf.to_container(cfg.train, resolve=True),
        "evaluation": OmegaConf.to_container(cfg.evaluation, resolve=True),
        "folds_run": fold_ids,
        "split_file": split_path.name,
        "f1": overall["f1"],
        "f1_std": f1_std,
        "spearman": overall["spearman"],
        "kendall": overall["kendall"],
        "coverage": overall["summary_ratio"],
        "per_fold": per_fold,
        "train_time_sec": train_time,
        "inference_time_sec": infer_time,
        "num_params": int(num_params),
        "summary_videos_written": videos_written,
    }
    run.save_json("metrics.json", metrics)
    run.save_json("train_history.json", histories)
    if cfg.output.save_predictions:
        np.savez(run.path("predictions.npz"), **all_predictions)

    logger.info(
        f"KẾT QUẢ ({cfg.dataset.name}/{cfg.model.name}): F1={overall['f1']*100:.2f} ± {f1_std*100:.2f}  "
        f"Spearman={overall['spearman']:.4f}  Kendall={overall['kendall']:.4f}  "
        f"Coverage={overall['summary_ratio']*100:.1f}%  "
        f"train={train_time:.1f}s  params={num_params}"
    )
    return metrics
