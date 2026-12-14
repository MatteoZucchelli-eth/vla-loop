"""LIBERO adapter: the only file that knows LIBERO's details.

It turns LIBERO into a tiny interface the env server can use:
    reset(task_id, seed)  -> (obs, info)
    step(action)          -> (obs, info)

obs format (what GR00T's LIBERO_PANDA embodiment expects, see
third_party/Isaac-GR00T/examples/LIBERO/modality.json):
    {
      "video": {"image": uint8 (H, W, 3), "wrist_image": uint8 (H, W, 3)},
      "state": {"x": (1,), "y": (1,), "z": (1,), "roll": (1,), "pitch": (1,),
                "yaw": (1,), "gripper": (2,)},
      "language": "put the bowl on the plate",
    }
action format: {"x": (1,), "y": (1,), "z": (1,), "roll": (1,), "pitch": (1,),
                "yaw": (1,), "gripper": (1,)}

Read first:
    third_party/Isaac-GR00T/gr00t/eval/sim/LIBERO/libero_env.py   (LiberoEnv)
    ~/groot_ws/Isaac-GR00T/gr00t/rl/envs/libero.py                (your RL adapter)
"""

from __future__ import annotations

import os

import numpy as np


class LiberoAdapter:
    def __init__(self, settle_steps: int = 10):
        os.environ.setdefault("MUJOCO_GL", "egl")
        from libero.libero import benchmark, get_libero_path

        self._benchmark = benchmark
        self._bddl_root = get_libero_path("bddl_files")
        self.settle_steps = settle_steps
        self._env = None          # gr00t's LiberoEnv for the loaded task
        self._loaded = None       # (suite_name, task_index) currently loaded
        self._init_states = None  # the suite's fixed initial states for this task
        self._language = ""

    def spec(self) -> dict:
        """Static description the client can ask for once (cameras, state keys...)."""
        return {
            "camera_keys": ["image", "wrist_image"],
            "state_keys": ["x", "y", "z", "roll", "pitch", "yaw", "gripper"],
            "action_keys": ["x", "y", "z", "roll", "pitch", "yaw", "gripper"],
        }

    def _load(self, suite_name: str, task_index: int) -> None:
        """Create the LiberoEnv for one task (only when the task changes).

        TODO(you):
          1. suite = self._benchmark.get_benchmark_dict()[suite_name]()
          2. task = suite.get_task(task_index)
          3. build the bddl path from self._bddl_root, task.problem_folder, task.bddl_file
          4. close the old env if any; create gr00t's LiberoEnv(task_bddl_file, task_description)
          5. store suite.get_task_init_states(task_index), task.language, and self._loaded
        """
        raise NotImplementedError

    def reset(self, task_id: str, seed: int, init_state_index: int) -> tuple[dict, dict]:
        """Start an episode that can be replayed EXACTLY from (task_id, seed, init_state_index).

        task_id looks like "libero_spatial/3".

        TODO(you):
          1. parse task_id, call self._load(...) if it is not the loaded task
          2. self._env.reset(seed=seed)              -> seeds robosuite
          3. set the fixed initial state: self._env._env.set_init_state(...)
          4. settle: step the RAW robosuite env self.settle_steps times with
             the no-op [0, 0, 0, 0, 0, 0, -1] (no motion, gripper open)
          5. return (self._convert(processed_obs), {"success": ...})

        Think about: which of these steps uses randomness? What must be identical
        for two runs with the same arguments to give the same video?
        """
        raise NotImplementedError

    def step(self, action: dict[str, np.ndarray]) -> tuple[dict, dict]:
        """Apply one action.

        TODO(you): LiberoEnv.step wants keys "action.x", ..., "action.gripper".
        Return (self._convert(obs), {"success": bool(info["success"])}).
        """
        raise NotImplementedError

    def close(self) -> None:
        if self._env is not None:
            self._env.close()

    def _convert(self, obs: dict) -> dict:
        """LiberoEnv's flat obs ("video.image", "state.x", ...) -> the nested format above.

        TODO(you): split keys by their prefix, make images contiguous uint8 and
        state values float32 1-D arrays; add "language".
        """
        raise NotImplementedError
