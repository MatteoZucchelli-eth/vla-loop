"""Step 2 (sim container): replay a human demo; the task must succeed.

    python scripts/step2_replay_demo.py \
        --dataset /data/datasets/libero_spatial_no_noops_1.0.0_lerobot --episode 0

If a replay fails, our env / action convention is wrong and the policy will fail too.
"""

from dataclasses import dataclass

import tyro


@dataclass
class Args:
    dataset: str = "/data/datasets/libero_spatial_no_noops_1.0.0_lerobot"
    episode: int = 0
    out: str = "/data/rollouts/step2_replay.mp4"


def main(args: Args) -> None:
    """TODO(you):
      1. read data/chunk-000/episode_{episode:06d}.parquet (pandas) and meta/tasks.jsonl
      2. find which LIBERO task this episode belongs to (match the language)
      3. reset the adapter on that task
         (question: which initial state did the demo start from? does it matter?)
      4. step through the recorded actions, report success, save a video
    Note: "no_noops" datasets had idle steps removed; does the replay still succeed?
    """
    raise NotImplementedError


if __name__ == "__main__":
    main(tyro.cli(Args))
