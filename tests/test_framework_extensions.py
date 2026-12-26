import pytest
from omegaconf import OmegaConf

from src.experiment import check_extensions


def test_default_extensions_pass():
    check_extensions(OmegaConf.load("configs/default.yaml"))


def test_enabled_extension_raises():
    cfg = OmegaConf.load("configs/default.yaml")
    cfg.model.fusion.type = "adaptive_fusion"
    with pytest.raises(NotImplementedError):
        check_extensions(cfg)
