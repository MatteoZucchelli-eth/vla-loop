"""ZMQ server around ONE simulator. Run many of them for parallel rollouts.

Request:  {"cmd": "ping" | "spec" | "reset" | "step_chunk" | "close", **kwargs}
Reply:    {"ok": True, ...}  or  {"ok": False, "error": "..."}

step_chunk executes a list of actions open-loop and stops early if the episode
ends (success or max_episode_steps). It returns one observation per executed step,
so the policy side can record every frame.

Design taken from gr00t.rl.envs.server in the Gr00t-rl fork.
"""

from __future__ import annotations

import traceback

import numpy as np
import zmq

from vla_loop.protocol import pack, unpack
from vla_loop.sim.libero_adapter import LiberoAdapter


class EnvServer:
    def __init__(self, port: int, max_episode_steps: int, settle_steps: int):
        self.port = port
        self.adapter = LiberoAdapter(settle_steps=settle_steps)
        self.max_episode_steps = max_episode_steps
        self.steps = 0
        self.done = True

    # ---- commands -------------------------------------------------------
    def reset(self, task_id: str, seed: int, init_state_index: int) -> dict:
        obs, info = self.adapter.reset(task_id, seed=seed, init_state_index=init_state_index)
        self.steps = 0
        self.done = False
        return {"obs": obs, "info": info}

    def step_chunk(self, actions: list[dict]) -> dict:
        """TODO(you): the episode bookkeeping.

        For each action in `actions`:
          - call self.adapter.step(action)
          - self.steps += 1
          - success   = info["success"]
          - truncated = not success and self.steps >= self.max_episode_steps
          - append obs / success / truncated to the output lists
          - if success or truncated: self.done = True and stop
        Return {"obs": [...], "success": [...], "truncated": [...]}.
        Raise if called when self.done is already True.
        """
        raise NotImplementedError

    # ---- loop (plumbing, already done) --------------------------------------
    def serve(self) -> None:
        ctx = zmq.Context()
        sock = ctx.socket(zmq.REP)
        sock.bind(f"tcp://127.0.0.1:{self.port}")
        print(f"[env-server] listening on {self.port}", flush=True)
        while True:
            req = unpack(sock.recv())
            cmd = req.pop("cmd")
            try:
                if cmd == "ping":
                    out = {}
                elif cmd == "spec":
                    out = {"spec": self.adapter.spec()}
                elif cmd == "reset":
                    out = self.reset(**req)
                elif cmd == "step_chunk":
                    out = self.step_chunk(
                        [{k: np.asarray(v, np.float32) for k, v in a.items()} for a in req["actions"]]
                    )
                elif cmd == "close":
                    sock.send(pack({"ok": True}))
                    break
                else:
                    raise ValueError(f"unknown cmd {cmd!r}")
                sock.send(pack({"ok": True, **out}))
            except Exception as e:  # send the error back instead of dying
                sock.send(pack({"ok": False, "error": f"{e}\n{traceback.format_exc()}"}))
        self.adapter.close()
        sock.close()
        ctx.term()
