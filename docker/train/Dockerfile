# syntax=docker/dockerfile:1.7
# ---------------------------------------------------------------------------
# TRAIN image: SFT (and later RL learner) with GR00T's training code.
# For now it has the same dependencies as the policy image. It is a separate
# image because it will run on AWS and will grow its own extras
# (multi-GPU launchers, deepspeed config, ...).
# ---------------------------------------------------------------------------
FROM nvidia/cuda:12.8.0-devel-ubuntu24.04

ENV DEBIAN_FRONTEND=noninteractive \
    NVIDIA_DRIVER_CAPABILITIES=compute,utility \
    UV_PROJECT_ENVIRONMENT=/opt/venv \
    UV_LINK_MODE=copy \
    UV_COMPILE_BYTECODE=1 \
    UV_PYTHON=/usr/bin/python3.12 \
    VIRTUAL_ENV=/opt/venv \
    PATH=/opt/venv/bin:/usr/local/cuda/bin:${PATH} \
    PYTHONPATH=/workspace/src:/workspace/third_party/Isaac-GR00T \
    HF_HOME=/data/huggingface \
    WANDB_DIR=/data/wandb \
    HOME=/home/dev

RUN apt-get update && apt-get install -y --no-install-recommends \
        python3.12 python3.12-dev python3.12-venv \
        build-essential git git-lfs curl ca-certificates \
        ffmpeg libavdevice-dev libavfilter-dev libavformat-dev \
        libavcodec-dev libavutil-dev libswresample-dev \
    && rm -rf /var/lib/apt/lists/* \
    && mkdir -p /home/dev && chmod 1777 /home/dev

COPY --from=ghcr.io/astral-sh/uv:0.9 /uv /uvx /bin/

WORKDIR /opt/build
COPY third_party/Isaac-GR00T/pyproject.toml third_party/Isaac-GR00T/uv.lock ./
RUN --mount=type=cache,target=/root/.cache/uv \
    uv sync --frozen --no-install-project

# Code is mounted, not copied. Uncomment to bake the code in (e.g. for AWS).
# COPY . /workspace

WORKDIR /workspace
CMD ["sleep", "infinity"]
