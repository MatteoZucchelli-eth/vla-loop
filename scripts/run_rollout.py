"""Steps 4-5 (policy container): run rollouts against the env servers.

First, in the sim container:
    python -m vla_loop.sim.launch_servers --config configs/rollout/smoke.yaml
Then here:
    python scripts/run_rollout.py --config configs/rollout/smoke.yaml
"""

from vla_loop.config import Config, load_config
from vla_loop.rollout.runner import RolloutRunner


def main() -> None:
    cfg = load_config(Config)
    runner = RolloutRunner(cfg)
    try:
        runner.run()
    finally:
        runner.close()


if __name__ == "__main__":
    main()
