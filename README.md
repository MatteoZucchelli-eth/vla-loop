# vla-loop

Roll out a VLA (GR00T N1.7) in many LIBERO scenarios, find where it fails,
turn the failures into SFT / RL training tasks, retrain, repeat.

## Architecture

```
 sim container (LIBERO, EGL)                policy container (GR00T, GPU)
 ┌──────────────────────────┐   ZMQ over    ┌──────────────────────────────┐
 │ env server :6100  ◄──────┼── 127.0.0.1 ──┼─► RolloutRunner               │
 │ env server :6101  ◄──────┼───────────────┼─►  - episode plan (seeds)    │
 │ ...                      │               │  - batched GrootPolicy.act() │
 └──────────────────────────┘               │  - recorder (LeRobot + W&B)  │
                                            └──────────────────────────────┘
 train container (later, AWS): SFT / RL with GR00T's training code
```

Each sim is a small server; the GPU side asks all waiting sims for actions in
one batched call (design from the Gr00t-rl fork's `gr00t/rl/envs`).

## Layout

| Path | What |
|---|---|
| `third_party/Isaac-GR00T` | NVIDIA's official GR00T (git submodule, pinned) |
| `docker/{sim,policy,train}` | the three images |
| `docker-compose.yml` | starts sim + policy (train via `--profile train`) |
| `configs/` | YAML presets for runs |
| `src/vla_loop/config.py` | all settings (dataclasses + tyro) |
| `src/vla_loop/protocol.py` | wire format (msgpack + numpy) |
| `src/vla_loop/sim/` | LIBERO adapter + env servers (sim container) |
| `src/vla_loop/policy/` | GR00T batched wrapper (policy container) |
| `src/vla_loop/rollout/` | episode plan, env client, runner, recorder |
| `scripts/step*.py` | the setup steps 0-3, one script each |
| `tests/` | test skeletons: names + what to check, bodies are yours |

Host data folder (`DATA_DIR` in `.env`) is mounted at `/data`:
`huggingface/ datasets/ checkpoints/ rollouts/ wandb/`.

## Use

```bash
git submodule update --init --recursive      # first time only (or the LIBERO one)
cp .env.example .env                         # fill in
docker compose up -d --build
docker compose exec policy bash              # or attach VS Code to the container
```

| Step | Where | Command |
|---|---|---|
| 0 GPU check | policy | `python scripts/step0_check_gpu.py` |
| downloads | policy | `bash scripts/download.sh` |
| 1 sim alone | sim | `python scripts/step1_sim_random.py` |
| 2 replay demo | sim | `python scripts/step2_replay_demo.py` |
| 3 policy alone | policy | `python scripts/step3_policy_single.py` |
| 4 smoke rollout | sim, then policy | `python -m vla_loop.sim.launch_servers --config configs/rollout/smoke.yaml` / `python scripts/run_rollout.py --config configs/rollout/smoke.yaml` |
| 5 baseline | same | `configs/rollout/libero_spatial.yaml` |

Tests: `pytest tests/test_config.py` (anywhere), `pytest -m sim` (sim), `pytest -m gpu` (policy).

## Status

`TODO(you)` marks the parts to write yourself: LIBERO adapter, env-server
bookkeeping, episode plan, seeding, batched policy call, rollout loop,
LeRobot recorder, step scripts, test bodies.
