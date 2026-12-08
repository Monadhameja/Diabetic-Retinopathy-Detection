"""YAML config loading with dotted command-line overrides."""
import argparse
from pathlib import Path

import yaml


def _set_dotted(cfg: dict, dotted: str, value):
    keys = dotted.split(".")
    node = cfg
    for k in keys[:-1]:
        if k not in node or not isinstance(node[k], dict):
            raise KeyError(f"Config override '{dotted}': '{k}' is not an existing section")
        node = node[k]
    if keys[-1] not in node:
        raise KeyError(f"Config override '{dotted}': unknown key '{keys[-1]}'")
    node[keys[-1]] = value


def load_config(path="config.yaml", overrides=None) -> dict:
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Config file not found: {path.resolve()}")
    with open(path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    for item in overrides or []:
        if "=" not in item:
            raise ValueError(f"Override must look like key.sub=value, got: {item}")
        key, val = item.split("=", 1)
        _set_dotted(cfg, key.strip(), yaml.safe_load(val))
    return cfg


def add_common_args(parser: argparse.ArgumentParser) -> argparse.ArgumentParser:
    parser.add_argument("--config", default="config.yaml", help="Path to config.yaml")
    parser.add_argument(
        "--set",
        dest="overrides",
        action="append",
        default=[],
        metavar="KEY=VALUE",
        help="Override a config value, e.g. --set data.aptos.root=/data/aptos",
    )
    return parser
