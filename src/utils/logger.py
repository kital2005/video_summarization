"""Logger ghi đồng thời ra màn hình và file log.txt của từng lần chạy."""
import logging
import sys


def get_logger(name: str = "vsum", log_file=None, level: int = logging.INFO) -> logging.Logger:
    logger = logging.getLogger(name)
    logger.setLevel(level)
    logger.propagate = False
    # Hydra (--multirun) cấu hình lại logging ở mỗi job và có thể tắt logger đã tạo trước đó
    logger.disabled = False
    for h in list(logger.handlers):  # tránh nhân đôi handler khi chạy --multirun
        h.close()
        logger.removeHandler(h)

    fmt = logging.Formatter("%(asctime)s | %(levelname)s | %(message)s", "%H:%M:%S")
    stream = logging.StreamHandler(sys.stdout)
    stream.setFormatter(fmt)
    logger.addHandler(stream)

    if log_file is not None:
        fh = logging.FileHandler(str(log_file), encoding="utf-8")
        fh.setFormatter(fmt)
        logger.addHandler(fh)
    return logger
