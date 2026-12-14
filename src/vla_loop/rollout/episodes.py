"""The episode plan: WHICH episodes to run, decided before anything runs.

Every episode is fully described by an Episode. Same Episode -> same result
(that is our "replay exactly" rule). The plan is saved with the run, so any
single episode can be re-run later on its own.
"""

from __future__ import annotations

from dataclasses import dataclass

from vla_loop.config import RolloutConfig


@dataclass(frozen=True)
class Episode:
    episode_id: int        # unique index inside the run (0, 1, 2, ...)
    suite: str             # e.g. "libero_spatial"
    task_index: int        # task inside the suite
    init_state_index: int  # which of LIBERO's fixed initial states
    seed: int              # env seed AND policy seed for this episode

    @property
    def task_id(self) -> str:
        return f"{self.suite}/{self.task_index}"


def num_tasks(suite: str) -> int:
    """Number of tasks in a LIBERO suite (10 for spatial/object/goal/10, 90 for libero_90)."""
    return 90 if suite == "libero_90" else 10


def make_episode_plan(cfg: RolloutConfig) -> list[Episode]:
    """TODO(you): build the list of episodes.

    Standard LIBERO protocol: for every task, `episodes_per_task` episodes, and
    episode k of a task uses LIBERO's initial state k.

    Decide:
      - task order and episode_id numbering
      - how each episode's seed is derived from cfg.seed
        (hint: it must not depend on how many envs run in parallel, or on
         the order episodes happen to finish)
      - what happens if cfg.task_ids is given
    """
    raise NotImplementedError
