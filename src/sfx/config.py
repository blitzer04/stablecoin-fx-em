from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Any

import yaml

ROOT = Path(__file__).resolve().parents[2]


@lru_cache
def load_config() -> dict[str, Any]:
    with (ROOT / "config.yaml").open(encoding="utf-8") as handle:
        config = yaml.safe_load(handle)
    if len(config["sample"]["countries"]) != 30:
        raise ValueError("config.yaml must define the 30-country sample")
    return config


def path(*parts: str) -> Path:
    result = ROOT.joinpath(*parts)
    result.parent.mkdir(parents=True, exist_ok=True)
    return result
