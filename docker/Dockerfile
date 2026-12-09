# x86_64 workstation container — the complete Isaac Sim + Isaac Lab environment.
#
# Built from plain ubuntu:22.04 by running the README "Installation" steps
# as written, so a successful build doubles as a reproducibility check of the
# README. Nothing is taken from the host: Python, Isaac Sim, Isaac Lab and
# torch are all downloaded inside the image (see .dockerignore).
#
# Self-contained (same pattern as kist-gearsonic-inference): the repo source
# is baked in via COPY; `docker run` gives a ready environment with the venv
# already active. For iterative dev, see the bind-mount note in run.sh.
FROM ubuntu:22.04

ENV DEBIAN_FRONTEND=noninteractive
SHELL ["/bin/bash", "-o", "pipefail", "-c"]

# ─── README step 1–2: system packages ─────────────────────────────────────────
RUN apt-get update && apt-get install -y --no-install-recommends \
    git \
    build-essential \
    cmake \
    curl \
    ca-certificates \
    && rm -rf /var/lib/apt/lists/*

# ─── container-only: runtime libraries a desktop Ubuntu already ships ─────────
# The bare ubuntu:22.04 image has no X11/GL userland; Isaac Sim (Kit) loads
# these even when headless. Not in the README because every desktop install
# has them.
RUN apt-get update && apt-get install -y --no-install-recommends \
    libgl1 \
    libegl1 \
    libglu1-mesa \
    libglib2.0-0 \
    libx11-6 \
    libxext6 \
    libxt6 \
    libxrandr2 \
    libxi6 \
    libxcursor1 \
    libxinerama1 \
    libsm6 \
    libice6 \
    libvulkan1 \
    && rm -rf /var/lib/apt/lists/*

# ─── README step 2: uv ────────────────────────────────────────────────────────
RUN curl -LsSf https://astral.sh/uv/install.sh | sh
ENV PATH=/root/.local/bin:${PATH}

WORKDIR /workspace/drum_robot_RL3

# ─── README step 3: virtual environment (Python 3.11) ─────────────────────────
# VIRTUAL_ENV + PATH are the Dockerfile equivalent of `source .venv/bin/activate`
# and keep the venv active in every later RUN and in the running container.
# No pip/uv caches: they would only bloat the image layers.
ENV PIP_NO_CACHE_DIR=1 \
    UV_NO_CACHE=1
RUN uv venv --python 3.11 --seed .venv
ENV VIRTUAL_ENV=/workspace/drum_robot_RL3/.venv
ENV PATH=${VIRTUAL_ENV}/bin:${PATH}
RUN pip install --upgrade pip

# ─── README step 4: Isaac Sim ─────────────────────────────────────────────────
ARG ISAACSIM_VERSION=5.1.0
RUN pip install "isaacsim[all,extscache]==${ISAACSIM_VERSION}" \
        --extra-index-url https://pypi.nvidia.com

# Building or running this image accepts the NVIDIA Omniverse License
# Agreement (see README).
ENV OMNI_KIT_ACCEPT_EULA=YES

# ─── README step 5: Isaac Lab (also installs torch + RL libraries) ────────────
# setuptools is held below 81 for source builds: `flatdict` (an Isaac Lab
# dependency) imports pkg_resources, which newer setuptools removed. Without
# it the `isaaclab` package silently fails to install while the installer
# still exits 0 — hence the explicit version check at the end.
ARG ISAACLAB_VERSION=v2.3.2
ENV TERM=xterm
RUN git clone --depth 1 -b "${ISAACLAB_VERSION}" \
        https://github.com/isaac-sim/IsaacLab.git thirdparty/IsaacLab && \
    echo "setuptools<81" > /tmp/build-constraints.txt && \
    UV_BUILD_CONSTRAINT=/tmp/build-constraints.txt ./thirdparty/IsaacLab/isaaclab.sh --install && \
    python -c "import importlib.metadata as m; print('isaaclab', m.version('isaaclab'))"

# Vulkan / rendering through the NVIDIA Container Runtime.
ENV NVIDIA_VISIBLE_DEVICES=all \
    NVIDIA_DRIVER_CAPABILITIES=all

# ─── source ───────────────────────────────────────────────────────────────────
# Bake the repo in (build context = repo root, minus .git, .venv, thirdparty/
# and training outputs via .dockerignore). The dependency layers above stay
# cached; only this re-runs on a source change.
COPY . .

# ─── README step 6: this package ──────────────────────────────────────────────
RUN pip install -e .

CMD ["/bin/bash"]
