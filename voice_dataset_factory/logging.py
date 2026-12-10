from __future__ import annotations

import logging
from pathlib import Path


def configure_logging(root: str | Path, level: str = "INFO") -> logging.Logger:
    log_dir = Path(root) / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    logger = logging.getLogger("voice_dataset_factory")
    logger.setLevel(level.upper())
    logger.handlers.clear()
    formatter = logging.Formatter("%(asctime)s %(levelname)s %(message)s")
    stream = logging.StreamHandler()
    stream.setFormatter(formatter)
    logger.addHandler(stream)
    file_handler = logging.FileHandler(log_dir / "voice_factory.log")
    file_handler.setFormatter(formatter)
    logger.addHandler(file_handler)
    return logger
