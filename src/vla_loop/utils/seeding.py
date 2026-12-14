"""Seeding helpers for exact replay."""

from __future__ import annotations


def seed_everything(seed: int) -> None:
    """TODO(you): seed every random number generator the process uses.

    Which ones exist? (python `random`, numpy, torch CPU, torch CUDA ...)
    Also look up: torch.backends.cudnn.deterministic and
    torch.use_deterministic_algorithms -- what do they cost, do we need them?
    Must not crash in the sim container if torch is not wanted there.
    """
    raise NotImplementedError
