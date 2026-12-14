# syntax=docker/dockerfile:1.7
# ---------------------------------------------------------------------------
# SIM image: LIBERO (robosuite + MuJoCo) running headless on the GPU (EGL).
# Runs N env servers; it never loads GR00T's model.
#
# The install steps mirror upstream's
#   third_party/Isaac-GR00T/gr00t/eval/sim/LIBERO/setup_libero.sh
# so the simulator matches NVIDIA's evaluation. If upstream changes its pins,
# update them here too.
# ---------------------------------------------------------------------------
FROM nvidia/cuda:12.8.0-devel-ubuntu24.04

ENV DEBIAN_FRONTEND=noninteractive \
    # "graphics" is needed for EGL rendering on the NVIDIA GPU
    NVIDIA_DRIVER_CAPABILITIES=all \
    MUJOCO_GL=egl \
    PYOPENGL_PLATFORM=egl \
    VIRTUAL_ENV=/opt/venv \
    PATH=/opt/venv/bin:${PATH} \
    UV_LINK_MODE=copy \
    UV_PYTHON=/usr/bin/python3.12 \
    PYTHONPATH=/workspace/src:/workspace/third_party/Isaac-GR00T \
    LIBERO_CONFIG_PATH=/opt/libero_config \
    HOME=/home/dev

RUN apt-get update && apt-get install -y --no-install-recommends \
        python3.12 python3.12-dev python3.12-venv \
        build-essential git curl ca-certificates ffmpeg \
        libegl1 libegl1-mesa-dev libgl1 libglu1-mesa libglvnd0 libgles2 \
    && rm -rf /var/lib/apt/lists/* \
    && mkdir -p /home/dev && chmod 1777 /home/dev \
    # tell libglvnd to use the NVIDIA EGL driver injected by the container runtime
    && mkdir -p /usr/share/glvnd/egl_vendor.d \
    && echo '{"file_format_version":"1.0.0","ICD":{"library_path":"libEGL_nvidia.so.0"}}' \
        > /usr/share/glvnd/egl_vendor.d/10_nvidia.json

COPY --from=ghcr.io/astral-sh/uv:0.9 /uv /uvx /bin/

RUN uv venv /opt/venv

# LIBERO is a dependency (not our code), so it is copied into the image.
COPY third_party/Isaac-GR00T/external_dependencies/LIBERO /opt/LIBERO
COPY docker/sim/patch_libero_requirements.py /opt/build/

RUN --mount=type=cache,target=/root/.cache/uv <<EOF
set -euxo pipefail
# egl-probe (robomimic dep) builds with CMake; CMake >= 4 rejects it
uv pip install "cmake<4"
python /opt/build/patch_libero_requirements.py /opt/LIBERO/requirements.txt /opt/build/requirements-py312.txt
uv pip install --requirements /opt/build/requirements-py312.txt
uv pip install -e /opt/LIBERO --config-settings editable_mode=compat
uv pip install torch==2.9.0 torchvision==0.24.0 pydantic av tianshou==0.5.1 \
    numba==0.65.1 llvmlite==0.47.0 tyro pandas dm_tree einops==0.8.1 \
    albumentations==1.4.18 zmq pyyaml
uv pip install transformers==4.57.3 msgpack==1.1.0 msgpack-numpy==0.4.8 gymnasium==0.29.1
# robosuite 1.4.0 breaks on mujoco >= 3.10
uv pip install numpy==1.26.4 mujoco==3.3.1
EOF

# LIBERO asks an interactive question on first import and writes a config.
# Answer "n" (use default paths) once at build time, readable by any user.
RUN mkdir -p /opt/libero_config \
    && printf 'n\n' | python -c "import libero.libero" \
    && chmod -R a+rX /opt/libero_config

# Code is mounted, not copied. Uncomment to bake the code in (e.g. for AWS).
# COPY . /workspace

WORKDIR /workspace
CMD ["sleep", "infinity"]
