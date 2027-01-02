import logging

import numpy as np
import pytest
import torch
from omegaconf import OmegaConf

from src.models import build_model
from src.training.early_stopping import EarlyStopping
from src.training.trainer import Trainer


class FakeModel:
    def __init__(self):
        self.epoch = 0

    def state_dict(self):
        return {"epoch": self.epoch}


def _run(losses, patience, min_delta=0.0):
    model, stopper = FakeModel(), EarlyStopping(patience, min_delta)
    for epoch, loss in enumerate(losses, start=1):
        model.epoch = epoch
        stopper.update(epoch, loss, model)
        if stopper.should_stop:
            break
    return stopper, model.epoch


def test_stops_after_patience_and_keeps_best_weights():
    stopper, last_epoch = _run([0.5, 0.3, 0.4, 0.35, 0.31, 0.1], patience=3)
    assert last_epoch == 5
    assert stopper.best_epoch == 2 and stopper.best_state == {"epoch": 2}


def test_does_not_stop_while_improving():
    stopper, last_epoch = _run([0.5, 0.4, 0.3, 0.2], patience=1)
    assert last_epoch == 4 and not stopper.should_stop


def test_small_improvement_is_ignored_with_min_delta():
    stopper, last_epoch = _run([0.5, 0.499, 0.498], patience=2, min_delta=0.01)
    assert last_epoch == 3 and stopper.best_epoch == 1


def test_invalid_patience_is_rejected():
    with pytest.raises(ValueError, match="patience"):
        EarlyStopping(0)


def _samples(n, seed):
    rng = np.random.RandomState(seed)
    return [{"visual_features": torch.from_numpy(rng.rand(20, 8).astype(np.float32)),
             "segment_metadata": {"gtscore": rng.rand(20).astype(np.float32)}} for _ in range(n)]


def test_trainer_restores_best_epoch():
    cfg = OmegaConf.load("configs/default.yaml").train
    cfg.epochs, cfg.lr, cfg.batch_size = 60, 0.05, 2
    cfg.early_stopping.patience = 3
    torch.manual_seed(0)
    model = build_model({"name": "mlp", "hidden_dim": 16}, input_dim=8)
    trainer = Trainer(model, cfg, torch.device("cpu"), logging.getLogger("test_es"))
    val = _samples(3, seed=1)
    info = trainer.fit(_samples(6, seed=0), val)

    assert info["epochs_run"] == len(info["loss"]) == len(info["val_loss"]) < cfg.epochs
    assert info["epochs_run"] - info["best_epoch"] == 3
    assert trainer.validate(val) == pytest.approx(min(info["val_loss"]), rel=1e-5)
