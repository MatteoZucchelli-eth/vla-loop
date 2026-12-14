"""All run settings in one place: typed dataclasses + YAML presets + CLI overrides.

How a value is decided (later wins):
    1. the default written in the dataclass below
    2. the YAML file given with   --config configs/rollout/xxx.yaml
    3. command-line flags, e.g.   --policy.n-action-steps 4

Example:
    python scripts/run_rollout.py --config configs/rollout/libero_spatial.yaml \
        --rollout.episodes-per-task 5

The final config is saved next to every run (config.yaml) and sent to W&B.
"""

from __future__ import annotations

import argparse
import dataclasses
from dataclasses import dataclass, field
from pathlib import Path
import sys
import typing
from typing import Any, TypeVar

import tyro
import yaml


@dataclass
class SimConfig:
    host: str = "127.0.0.1"
    base_port: int = 6100
    """Env server i listens on base_port + i."""
    num_envs: int = 5
    """How many simulators run in parallel."""
    max_episode_steps: int = 720
    settle_steps: int = 10
    """No-op steps after reset so objects come to rest."""


@dataclass
class PolicyConfig:
    model_path: str = "/data/checkpoints/GR00T-N1.7-LIBERO/libero_spatial"
    embodiment_tag: str = "LIBERO_PANDA"
    device: str = "cuda:0"
    n_action_steps: int = 8
    """How many actions of each predicted chunk are executed before asking again."""


@dataclass
class RolloutConfig:
    suite: str = "libero_spatial"
    task_ids: list[int] | None = None
    """None = all tasks of the suite."""
    episodes_per_task: int = 50
    seed: int = 0
    """Base seed. Every episode gets its own seed derived from this (see episodes.py)."""
    output_dir: str = "/data/rollouts"
    run_name: str | None = None
    """None = generated from suite + time."""
    save_video: bool = True


@dataclass
class WandbConfig:
    enabled: bool = True
    project: str = "vla-loop"
    entity: str | None = None


@dataclass
class Config:
    sim: SimConfig = field(default_factory=SimConfig)
    policy: PolicyConfig = field(default_factory=PolicyConfig)
    rollout: RolloutConfig = field(default_factory=RolloutConfig)
    wandb: WandbConfig = field(default_factory=WandbConfig)


T = TypeVar("T")


def _from_dict(cls: type[T], data: dict[str, Any]) -> T:
    """Build a (nested) dataclass from a plain dict. Unknown keys are an error."""
    hints = typing.get_type_hints(cls)
    names = {f.name for f in dataclasses.fields(cls)}
    unknown = set(data) - names
    if unknown:
        raise ValueError(f"Unknown keys for {cls.__name__}: {sorted(unknown)}")
    kwargs = {}
    for key, value in data.items():
        typ = hints[key]
        if dataclasses.is_dataclass(typ) and isinstance(value, dict):
            value = _from_dict(typ, value)
        kwargs[key] = value
    return cls(**kwargs)


def load_config(cls: type[T] = Config, argv: list[str] | None = None) -> T:
    """Defaults -> optional YAML (--config) -> CLI overrides (tyro)."""
    argv = sys.argv[1:] if argv is None else argv
    pre = argparse.ArgumentParser(add_help=False)
    pre.add_argument("--config", type=Path, default=None)
    known, rest = pre.parse_known_args(argv)

    default = cls()
    if known.config is not None:
        data = yaml.safe_load(known.config.read_text()) or {}
        default = _from_dict(cls, data)
    return tyro.cli(cls, default=default, args=rest)


def save_config(cfg: Any, path: str | Path) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(yaml.safe_dump(dataclasses.asdict(cfg), sort_keys=False))

