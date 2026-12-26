import hydra
from omegaconf import DictConfig

from src.experiment import run_experiment
from src.utils.aggregate import aggregate


@hydra.main(version_base="1.3", config_path="configs", config_name="default")
def main(cfg: DictConfig) -> None:
    run_experiment(cfg)
    aggregate(cfg.output.root)


if __name__ == "__main__":
    main()
