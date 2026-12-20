"""Điểm vào duy nhất của khung thực nghiệm. Ví dụ:

    python main.py dataset=tvsum model=baseline seed=42
    python main.py dataset=tvsum model=baseline train.lr=0.0005 train.epochs=50
    python main.py --multirun dataset=tvsum train.lr=0.0001,0.001 model.hidden_dim=128,256
"""
import hydra
from omegaconf import DictConfig

from src.experiment import run_experiment
from src.utils.aggregate import aggregate


@hydra.main(version_base="1.3", config_path="configs", config_name="default")
def main(cfg: DictConfig) -> None:
    run_experiment(cfg)
    aggregate(cfg.output.root)  # cập nhật bảng tổng hợp sau mỗi lần chạy


if __name__ == "__main__":
    main()
