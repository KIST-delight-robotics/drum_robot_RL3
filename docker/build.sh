#!/bin/bash
# Build the container image (x86_64 workstation with an NVIDIA RTX GPU).
# The image downloads Isaac Sim (~17 GB), so the first build takes a while;
# later builds reuse the cached dependency layers.

set -e

REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
DOCKERFILE="${REPO_DIR}/docker/Dockerfile"
echo "Building with ${DOCKERFILE}"

docker build \
    -t drum_robot_rl3 \
    -f "${DOCKERFILE}" \
    "${REPO_DIR}"
