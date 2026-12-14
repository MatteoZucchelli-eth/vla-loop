"""Start sim.num_envs env servers, one process each, on ports base_port + i.

Run in the SIM container:
    python -m vla_loop.sim.launch_servers --config configs/rollout/libero_spatial.yaml
"""

from __future__ import annotations

import multiprocessing as mp

from vla_loop.config import Config, load_config


def _run(port: int, max_episode_steps: int, settle_steps: int) -> None:
    from vla_loop.sim.env_server import EnvServer

    EnvServer(port, max_episode_steps, settle_steps).serve()


def main() -> None:
    cfg = load_config(Config)
    ctx = mp.get_context("spawn")  # fresh process per sim: no shared MuJoCo/EGL state
    procs = []
    for i in range(cfg.sim.num_envs):
        p = ctx.Process(
            target=_run,
            args=(cfg.sim.base_port + i, cfg.sim.max_episode_steps, cfg.sim.settle_steps),
            daemon=True,
        )
        p.start()
        procs.append(p)
    print(f"[launch] {len(procs)} env servers on ports "
          f"{cfg.sim.base_port}..{cfg.sim.base_port + len(procs) - 1}", flush=True)
    for p in procs:
        p.join()


if __name__ == "__main__":
    main()
