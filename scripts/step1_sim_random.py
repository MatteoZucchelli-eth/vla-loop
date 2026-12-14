"""Step 1 (sim container): LIBERO alone, random actions, save a video.

    python scripts/step1_sim_random.py --task-id libero_spatial/0 --steps 100

Goal: see with your own eyes what an observation and an action are.
"""

from dataclasses import dataclass

import tyro


@dataclass
class Args:
    task_id: str = "libero_spatial/0"
    steps: int = 100
    seed: int = 0
    out: str = "/data/rollouts/step1_random.mp4"


def main(args: Args) -> None:
    """TODO(you):
      1. adapter = LiberoAdapter(); obs, info = adapter.reset(args.task_id, args.seed, 0)
      2. print every key of obs with its shape / dtype / value range
      3. for each step: random action in [-1, 1] for each action key, adapter.step(...)
         keep obs["video"]["image"] (and wrist) frames
      4. write the frames to args.out (imageio / av, 20 fps)
    """
    raise NotImplementedError


if __name__ == "__main__":
    main(tyro.cli(Args))
