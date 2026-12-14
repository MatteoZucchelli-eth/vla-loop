# syntax=docker/dockerfile:1.7
# ---------------------------------------------------------------------------
# POLICY image: runs GR00T N1.7 on the GPU and drives the rollouts.
#
# Python deps = exactly GR00T's own uv.lock (third_party/Isaac-GR00T), so our
# numbers match NVIDIA's. Our code and GR00T's code are NOT copied: they are
# mounted at /workspace and found through PYTHONPATH.
# ---------------------------------------------------------------------------
FROM nvidia/cuda:12.8.0-devel-ubuntu24.04

ENV DEBIAN_FRONTEND=noninteractive \
    NVIDIA_DRIVER_CAPABILITIES=compute,utility \
    # uv: put the venv outside the mounted code folder
    UV_PROJECT_ENVIRONMENT=/opt/venv \
    UV_LINK_MODE=copy \
    UV_COMPILE_BYTECODE=1 \
    UV_PYTHON=/usr/bin/python3.12 \
    VIRTUAL_ENV=/opt/venv \
    PATH=/opt/venv/bin:/usr/local/cuda/bin:${PATH} \
    # our package + GR00T, both from the mounted repo
    PYTHONPATH=/workspace/src:/workspace/third_party/Isaac-GR00T \
    # everything heavy goes to the mounted data folder
    HF_HOME=/data/huggingface \
    WANDB_DIR=/data/wandb \
    # writable home for any user id (we run as the host user, see compose)
    HOME=/home/dev

RUN apt-get update && apt-get install -y --no-install-recommends \
        python3.12 python3.12-dev python3.12-venv \
        build-essential git git-lfs curl ca-certificates \
        ffmpeg libavdevice-dev libavfilter-dev libavformat-dev \
        libavcodec-dev libavutil-dev libswresample-dev \
    && rm -rf /var/lib/apt/lists/* \
    && mkdir -p /home/dev && chmod 1777 /home/dev

COPY --from=ghcr.io/astral-sh/uv:0.9 /uv /uvx /bin/

# Install GR00T's locked dependencies (only the dependency files are copied).
WORKDIR /opt/build
COPY third_party/Isaac-GR00T/pyproject.toml third_party/Isaac-GR00T/uv.lock ./
RUN --mount=type=cache,target=/root/.cache/uv \
    uv sync --frozen --no-install-project

# Code is mounted, not copied. Uncomment to bake the code in (e.g. for AWS).
# COPY . /workspace

WORKDIR /workspace
CMD ["sleep", "infinity"]
