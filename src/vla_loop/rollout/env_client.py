"""Client for one env server (plumbing, already done)."""

from __future__ import annotations

from typing import Any

import zmq

from vla_loop.protocol import pack, unpack


class EnvClient:
    def __init__(self, host: str, port: int, timeout_ms: int = 120_000):
        self.addr = f"tcp://{host}:{port}"
        self._ctx = zmq.Context.instance()
        self._sock = self._ctx.socket(zmq.REQ)
        self._sock.setsockopt(zmq.RCVTIMEO, timeout_ms)
        self._sock.setsockopt(zmq.SNDTIMEO, timeout_ms)
        self._sock.connect(self.addr)

    def _call(self, cmd: str, **kwargs: Any) -> dict:
        self._sock.send(pack({"cmd": cmd, **kwargs}))
        reply = unpack(self._sock.recv())
        if not reply.pop("ok"):
            raise RuntimeError(f"[{self.addr}] {cmd} failed:\n{reply['error']}")
        return reply

    def ping(self) -> None:
        self._call("ping")

    def spec(self) -> dict:
        return self._call("spec")["spec"]

    def reset(self, task_id: str, seed: int, init_state_index: int) -> dict:
        return self._call("reset", task_id=task_id, seed=seed, init_state_index=init_state_index)

    def step_chunk(self, actions: list[dict]) -> dict:
        return self._call("step_chunk", actions=actions)

    def close(self) -> None:
        self._call("close")
