"""Save rollouts.

Two outputs per run (folder: <output_dir>/<run_name>/):
  results.jsonl   one line per episode: Episode fields + success + length  (done)
  dataset/        LeRobot v2.1 dataset of the episodes                     (TODO)

LeRobot v2.1 layout (the format GR00T trains on, e.g. the
IPEC-COMMUNITY/libero_*_no_noops_1.0.0_lerobot datasets):
  dataset/meta/info.json         fps, features (names, shapes, dtypes), counts
  dataset/meta/episodes.jsonl    {"episode_index", "tasks", "length"}
  dataset/meta/tasks.jsonl       {"task_index", "task"}
  dataset/meta/modality.json     GR00T extra: copy of examples/LIBERO/modality.json
  dataset/data/chunk-000/episode_000000.parquet
        columns: observation.state, action, timestamp, frame_index,
                 episode_index, index, task_index
  dataset/videos/chunk-000/observation.images.image/episode_000000.mp4
  dataset/videos/chunk-000/observation.images.wrist_image/episode_000000.mp4

Tip: download one IPEC dataset to /data/datasets and copy its exact structure.
"""

from __future__ import annotations

import dataclasses
import json
from pathlib import Path

import numpy as np

from vla_loop.rollout.episodes import Episode


class RunRecorder:
    def __init__(self, run_dir: str | Path, fps: int = 20, save_video: bool = True):
        self.run_dir = Path(run_dir)
        self.run_dir.mkdir(parents=True, exist_ok=True)
        self.fps = fps
        self.save_video = save_video
        self._results = (self.run_dir / "results.jsonl").open("a")

    def write_result(self, ep: Episode, success: bool, length: int) -> None:
        row = {**dataclasses.asdict(ep), "success": success, "length": length}
        self._results.write(json.dumps(row) + "\n")
        self._results.flush()

    def write_episode(
        self,
        ep: Episode,
        language: str,
        frames: dict[str, list[np.ndarray]],   # camera -> list of (H, W, 3) uint8
        states: list[np.ndarray],              # per step, flat float32 (8,)
        actions: list[np.ndarray],             # per step, flat float32 (7,)
    ) -> None:
        """TODO(you): append this episode to dataset/ in LeRobot v2.1 format."""
        raise NotImplementedError

    def close(self) -> None:
        """TODO(you): finish dataset/meta/*.json (counts known only at the end)."""
        self._results.close()
