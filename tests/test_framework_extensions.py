import pytest
from omegaconf import OmegaConf

from src.experiment import EXTENSION_DEFAULTS, check_extensions


def test_default_extensions_pass():
    check_extensions(OmegaConf.load("configs/default.yaml"))


def test_enabled_extension_raises():
    cfg = OmegaConf.load("configs/default.yaml")
    cfg.model.fusion.type = "adaptive_fusion"
    with pytest.raises(NotImplementedError):
        check_extensions(cfg)


@pytest.mark.parametrize("key", sorted(EXTENSION_DEFAULTS))
def test_every_extension_parameter_reports_its_name(key):
    cfg = OmegaConf.load("configs/default.yaml")
    OmegaConf.update(cfg, key, "khac")
    with pytest.raises(NotImplementedError, match=key):
        check_extensions(cfg)
