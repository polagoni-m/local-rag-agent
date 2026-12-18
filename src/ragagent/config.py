"""Configuration loading (TOML)."""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

if sys.version_info >= (3, 11):
    import tomllib
else:  # pragma: no cover
    import tomli as tomllib

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG = REPO_ROOT / "configs" / "default.toml"


class Config(dict):
    """A dict with helpers to resolve repo-relative and data-dir-relative paths."""

    @property
    def data_dir(self) -> Path:
        return Path(self["data_dir"]).expanduser()

    def repo_path(self, rel: str) -> Path:
        p = Path(rel).expanduser()
        return p if p.is_absolute() else REPO_ROOT / p

    def data_path(self, rel: str) -> Path:
        p = Path(rel).expanduser()
        return p if p.is_absolute() else self.data_dir / p


def load_config(path: str | Path | None = None, overrides: dict[str, Any] | None = None) -> Config:
    path = Path(path) if path else DEFAULT_CONFIG
    with open(path, "rb") as fh:
        cfg = Config(tomllib.load(fh))
    for dotted, value in (overrides or {}).items():
        node = cfg
        *parents, leaf = dotted.split(".")
        for p in parents:
            node = node.setdefault(p, {})
        node[leaf] = value
    return cfg
