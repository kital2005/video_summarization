"""Vòng huấn luyện chung cho các model dự đoán điểm quan trọng (hồi quy điểm theo phân đoạn)."""
import time

import numpy as np
import torch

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

    def fit(self, samples: list) -> dict:
        """Huấn luyện trên danh sách mẫu. Trả về lịch sử loss và thời gian huấn luyện."""
        c = self.cfg
        usable = [s for s in samples if s["segment_metadata"].get("gtscore") is not None]
        if not usable:
            raise ValueError("Không có video nào có gtscore để huấn luyện")
        history = []
        t0 = time.time()
        self.model.train()
        self.optimizer.zero_grad()
        for epoch in range(1, c.epochs + 1):
            order = self.rng.permutation(len(usable))
            total, in_batch = 0.0, 0
            for idx in order:
                s = usable[idx]
                x = s["visual_features"].unsqueeze(0).to(self.device)
                y = make_target(s["segment_metadata"]["gtscore"]).to(self.device)
                pred = self.model(x, s.get("text_features")).squeeze(0)
                loss = self.loss_fn(pred, y)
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
            if epoch == 1 or epoch % max(1, c.log_every) == 0 or epoch == c.epochs:
                self.logger.info(f"  epoch {epoch:>4}/{c.epochs}  loss={avg:.5f}")
        return {"loss": history, "train_time_sec": time.time() - t0}

    @torch.no_grad()
    def predict(self, sample: dict) -> np.ndarray:
        self.model.eval()
        x = sample["visual_features"].unsqueeze(0).to(self.device)
        out = self.model(x, sample.get("text_features"))
        return out.squeeze(0).cpu().numpy()

    def save_checkpoint(self, path) -> None:
        torch.save({"model": self.model.state_dict()}, str(path))
