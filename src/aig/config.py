"""Tiny YAML config loader with attribute access and CLI overrides (key.sub=value)."""
from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

import yaml


class Cfg(dict):
    def __getattr__(self, k: str) -> Any:
        try:
            v = self[k]
        except KeyError as e:
            raise AttributeError(k) from e
        return Cfg(v) if isinstance(v, dict) else v


def load_config(path: str | os.PathLike, overrides: list[str] | None = None) -> Cfg:
    cfg = yaml.safe_load(Path(path).read_text())
    if "base" in cfg:  # simple inheritance
        base = yaml.safe_load((Path(path).parent / cfg.pop("base")).read_text())
        cfg = _merge(base, cfg)
    for o in overrides or []:
        k, v = o.split("=", 1)
        node = cfg
        *parents, leaf = k.split(".")
        for p in parents:
            node = node.setdefault(p, {})
        node[leaf] = yaml.safe_load(v)
    return Cfg(cfg)


def _merge(a: dict, b: dict) -> dict:
    out = dict(a)
    for k, v in b.items():
        out[k] = _merge(out[k], v) if isinstance(v, dict) and isinstance(out.get(k), dict) else v
    return out


def dump_json(obj: Any, path: str | os.PathLike) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(obj, indent=2, default=str))


def read_jsonl(path: str | os.PathLike) -> list[dict]:
    return [json.loads(l) for l in Path(path).read_text().splitlines() if l.strip()]


def write_jsonl(rows: list[dict], path: str | os.PathLike) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
