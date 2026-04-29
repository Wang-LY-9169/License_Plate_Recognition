from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml


DEFAULT_PIPELINE_CONFIG = Path("configs/pipeline.yaml")


def load_pipeline_config(path: str | Path = DEFAULT_PIPELINE_CONFIG) -> dict[str, Any]:
    config_path = Path(path)
    if not config_path.exists():
        raise FileNotFoundError(f"Pipeline config not found: {config_path}")
    with config_path.open("r", encoding="utf-8") as f:
        data = yaml.safe_load(f) or {}
    return data


def get_config_path(key: str, default: str, config: dict[str, Any] | None = None) -> str:
    data = config if config is not None else load_pipeline_config()
    return str(data.get(key, default))


def get_config_float(key: str, default: float, config: dict[str, Any] | None = None) -> float:
    data = config if config is not None else load_pipeline_config()
    return float(data.get(key, default))
