"""The rollout loop: the heart of the project.

N env servers (sim container) + 1 GPU policy (here). Each env runs its own
episode; every "tick" we ask the policy for a chunk for ALL envs that are
waiting, in one batched call, and send each env its chunk.

        plan = [ep0, ep1, ep2, ...]            (episodes.py)
        env0: reset(ep0) -> obs ─┐
        env1: reset(ep1) -> obs ─┼─> policy.act([obs0, obs1, ...]) -> chunks
        ...                      ┘
        envI: step_chunk(chunk[:n_action_steps]) -> frames, success?, truncated?
              done -> record, take next episode from the plan
"""

from __future__ import annotations

from datetime import datetime
from pathlib import Path

from vla_loop.config import Config, save_config
from vla_loop.policy.groot import GrootPolicy
from vla_loop.rollout.env_client import EnvClient
from vla_loop.rollout.episodes import Episode, make_episode_plan
from vla_loop.rollout.recorder import RunRecorder


class RolloutRunner:
    def __init__(self, cfg: Config):
        self.cfg = cfg
        name = cfg.rollout.run_name or f"{cfg.rollout.suite}_{datetime.now():%Y%m%d_%H%M%S}"
        self.run_dir = Path(cfg.rollout.output_dir) / name
        save_config(cfg, self.run_dir / "config.yaml")

        self.envs = [
            EnvClient(cfg.sim.host, cfg.sim.base_port + i) for i in range(cfg.sim.num_envs)
        ]
        for env in self.envs:
            env.ping()
        self.policy = GrootPolicy(cfg.policy)
        self.recorder = RunRecorder(self.run_dir, save_video=cfg.rollout.save_video)
        self.plan: list[Episode] = make_episode_plan(cfg.rollout)

        self.wandb = None
        if cfg.wandb.enabled:
            import dataclasses

            import wandb

            self.wandb = wandb.init(
                project=cfg.wandb.project, entity=cfg.wandb.entity, name=name,
                config=dataclasses.asdict(cfg), dir="/data/wandb",
            )

    def run(self) -> None:
        """TODO(you): the loop described in the module docstring.

        Suggested structure:
          - queue = list(self.plan); state per env: current Episode, last obs,
            steps, buffers (frames, states, actions) for the recorder
          - start: give each env one episode (env.reset(...))
          - while some env is busy:
              1. collect obs of busy envs, policy.act(obs_list, seed=...)
                 (what seed makes the batched call replayable per episode?
                  -> this is subtle with batching; write down your answer)
              2. for each busy env: step_chunk(chunk[: n_action_steps])
                 append frames/states/actions; check success / truncated
              3. finished env -> recorder.write_result + write_episode,
                 W&B log, reset it with the next queued episode (or mark idle)
          - at the end: success rate per task and overall -> print + W&B
        """
        raise NotImplementedError

    def close(self) -> None:
        self.recorder.close()
        if self.wandb is not None:
            self.wandb.finish()
