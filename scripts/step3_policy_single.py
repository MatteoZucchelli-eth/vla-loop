"""Step 3 (policy container): GR00T alone on one fake/saved observation.

    python scripts/step3_policy_single.py

Goal: learn the model's input and output formats, chunk length, speed, memory.
"""

from dataclasses import dataclass

import tyro

from vla_loop.config import PolicyConfig


@dataclass
class Args:
    policy: PolicyConfig
    obs_file: str | None = None
    """Optional .npz saved from step 1; otherwise build a dummy observation."""


def main(args: Args) -> None:
    """TODO(you):
      1. policy = GrootPolicy(args.policy); print policy.policy.modality_configs
      2. build one observation (dummy 256x256 images, zero state, a task string)
      3. call policy.act([obs]); print each action key's shape -> chunk length?
      4. time 20 calls; print torch.cuda.max_memory_allocated()
    """
    raise NotImplementedError


if __name__ == "__main__":
    main(tyro.cli(Args))
