"""config.yaml 로드."""

import yaml


def load(path: str = "config.yaml") -> dict:
    with open(path, encoding="utf-8") as f:
        cfg = yaml.safe_load(f) or {}
    cfg.setdefault("crypto", {})
    cfg.setdefault("signal", {})
    return cfg
