import copy
import math


class EarlyStopping:
    def __init__(self, patience: int, min_delta: float = 0.0):
        if patience < 1:
            raise ValueError(f"patience={patience} phải từ 1 trở lên")
        self.patience = patience
        self.min_delta = min_delta
        self.best_loss = math.inf
        self.best_epoch = 0
        self.best_state = None
        self.should_stop = False

    def update(self, epoch: int, loss: float, model) -> None:
        if self.best_state is None or loss < self.best_loss - self.min_delta:
            self.best_loss, self.best_epoch = loss, epoch
            self.best_state = copy.deepcopy(model.state_dict())
        self.should_stop = epoch - self.best_epoch >= self.patience
