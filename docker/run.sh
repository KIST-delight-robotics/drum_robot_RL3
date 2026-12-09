#!/bin/bash
# Launch (or re-attach to) a persistent named container.
# Reuse across sessions so training logs, caches, and background processes
# survive until you explicitly `docker rm drum_robot_rl3`.
#
# The image is self-contained (Isaac Sim + Isaac Lab + source baked in, venv
# already active); no source mount — `run.sh` drops you into a shell at the
# repository root, ready to train. Flags:
#   --gpus all           GPU access (PhysX, rendering, torch) via the NVIDIA
#                        Container Toolkit
#   --network host       TensorBoard / livestream reachable from the host
#
# Headless only: no X11 forwarding is set up, so pass --headless to scripts.
#
# Iterative dev: add  -v "$(pwd)":/workspace/drum_robot_RL3  to shadow the
# baked source with your working copy — the bind mount also hides the baked
# .venv and thirdparty/, so the working copy needs its own (README steps 3–5).

set -e

CONTAINER=drum_robot_rl3

if [ "$(docker ps -q -f name=^${CONTAINER}$)" ]; then
    # Already running → attach a new shell to it
    docker exec -it "${CONTAINER}" /bin/bash
elif [ "$(docker ps -aq -f name=^${CONTAINER}$)" ]; then
    # Exists but stopped → start it back up
    docker start -ai "${CONTAINER}"
else
    # First run → create it
    docker run -it \
        --name "${CONTAINER}" \
        --gpus all \
        --network host \
        -w /workspace/drum_robot_RL3 \
        drum_robot_rl3
fi
