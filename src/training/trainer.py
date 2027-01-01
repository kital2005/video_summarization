import time

import numpy as np
import torch

from .early_stopping import EarlyStopping
from .losses import build_loss, make_target


class Trainer:
    def __init__(self, model, train_cfg, device, logger, seed: int = 0):
        self.model = model.to(device)
        self.cfg = train_cfg
        self.device = device
        self.logger = logger
        self.loss_fn = build_loss(train_cfg.loss)
        self.optimizer = self._make_optimizer()
        self.rng = np.random.RandomState(seed)

    def _make_optimizer(self):
        c = self.cfg
        params = self.model.parameters()
        name = c.optimizer.lower()
        if name == "adam":
            return torch.optim.Adam(params, lr=c.lr, weight_decay=c.weight_decay)
        if name == "adamw":
            return torch.optim.AdamW(params, lr=c.lr, weight_decay=c.weight_decay)
        if name == "sgd":
            return torch.optim.SGD(params, lr=c.lr, momentum=0.9, weight_decay=c.weight_decay)
        raise ValueError(f"Optimizer không hỗ trợ: {c.optimizer}")

    def _step(self):
        if self.cfg.grad_clip and self.cfg.grad_clip > 0:
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.cfg.grad_clip)
        self.optimizer.step()
        self.optimizer.zero_grad()

    def _loss(self, sample: dict) -> torch.Tensor:
        x = sample["visual_features"].unsqueeze(0).to(self.device)
        y = make_target(sample["segment_metadata"]["gtscore"]).to(self.device)
        pred = self.model(x, sample.get("text_features")).squeeze(0)
        return self.loss_fn(pred, y)

    @torch.no_grad()
    def validate(self, samples: list) -> float:
        self.model.eval()
        loss = sum(float(self._loss(s).item()) for s in samples) / len(samples)
        self.model.train()
        return loss

    def fit(self, samples: list, val_samples: list = None) -> dict:
        c = self.cfg
        usable = [s for s in samples if s["segment_metadata"].get("gtscore") is not None]
        if not usable:
            raise ValueError("Không có video nào có gtscore để huấn luyện")
        stopper = EarlyStopping(c.early_stopping.patience, c.early_stopping.min_delta) if val_samples else None
        history, val_history = [], []
        t0 = time.time()
        self.model.train()
        self.optimizer.zero_grad()
        for epoch in range(1, c.epochs + 1):
            order = self.rng.permutation(len(usable))
            total, in_batch = 0.0, 0
            for idx in order:
                loss = self._loss(usable[idx])
                (loss / c.batch_size).backward()
                total += float(loss.item())
                in_batch += 1
                if in_batch == c.batch_size:
                    self._step()
                    in_batch = 0
            if in_batch > 0:
                self._step()
            avg = total / len(usable)
            history.append(avg)
            message = f"  epoch {epoch:>4}/{c.epochs}  loss={avg:.5f}"
            if stopper:
                val_history.append(self.validate(val_samples))
                message += f"  val_loss={val_history[-1]:.5f}"
                stopper.update(epoch, val_history[-1], self.model)
            stop = stopper is not None and stopper.should_stop
            if epoch == 1 or epoch % max(1, c.log_every) == 0 or epoch == c.epochs or stop:
                self.logger.info(message)
            if stop:
                self.logger.info(
                    f"  early stopping: dừng ở epoch {epoch}, val_loss không giảm sau {stopper.patience} epoch"
                )
                break

        info = {"loss": history, "epochs_run": len(history), "best_epoch": len(history)}
        if stopper:
            self.model.load_state_dict(stopper.best_state)
            info.update({"val_loss": val_history, "best_epoch": stopper.best_epoch})
            self.logger.info(f"  dùng trọng số epoch {stopper.best_epoch}, val_loss={stopper.best_loss:.5f}")
        info["train_time_sec"] = time.time() - t0
        return info

    @torch.no_grad()
    def predict(self, sample: dict) -> np.ndarray:
        self.model.eval()
        x = sample["visual_features"].unsqueeze(0).to(self.device)
        out = self.model(x, sample.get("text_features"))
        return out.squeeze(0).cpu().numpy()

    def save_checkpoint(self, path) -> None:
        torch.save({"model": self.model.state_dict()}, str(path))
