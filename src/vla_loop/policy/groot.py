"""Thin wrapper around NVIDIA's Gr00tPolicy for BATCHED inference.

One call = one action chunk for every active env at once (one GPU forward pass).

Read first:
    third_party/Isaac-GR00T/gr00t/policy/gr00t_policy.py
      - Gr00tPolicy.__init__(embodiment_tag, model_path, device=...)
      - Gr00tPolicy.check_observation(...)  <- exact input shapes it wants
      - Gr00tPolicy._get_action(...)        <- what comes back
"""

from __future__ import annotations

import numpy as np

from vla_loop.config import PolicyConfig


class GrootPolicy:
    def __init__(self, cfg: PolicyConfig):
        from gr00t.policy.gr00t_policy import Gr00tPolicy

        self.cfg = cfg
        self.policy = Gr00tPolicy(
            embodiment_tag=cfg.embodiment_tag,
            model_path=cfg.model_path,
            device=cfg.device,
        )

    def act(self, observations: list[dict], seed: int | None = None) -> list[list[dict]]:
        """Observations of B envs -> for each env, a list of per-step actions.

        Input:  B obs dicts in the adapter format (video / state / language).
        Output: B lists, each with `chunk_len` dicts {"x": (1,), ..., "gripper": (1,)}.
                The runner later keeps only the first cfg.n_action_steps of each.

        TODO(you):
          1. stack the B observations into the batched format check_observation wants
             (think: batch dim, time dim, dtypes, language as nested list)
          2. if seed is given, seed torch before sampling: GR00T's action head
             starts from random noise, so this is needed for exact replay
          3. action, _ = self.policy.get_action(batched_obs)
          4. split the batched action back into B lists of per-step dicts
        """
        raise NotImplementedError

    def reset(self) -> None:
        self.policy.reset()


def split_chunk(action: dict[str, np.ndarray], b: int) -> list[dict]:
    """Helper you may want: batched {key: (B, T, D)} -> list over T of {key: (D,)} for env b."""
    t_len = next(iter(action.values())).shape[1]
    return [{k: v[b, t] for k, v in action.items()} for t in range(t_len)]
