#!/usr/bin/env bash
set -euo pipefail
ROOT=$(cd "$(dirname "$0")/.." && pwd)
IMAGE=$(cat "$ROOT/docs/container-image-id.txt")
exec docker run --rm --gpus all --shm-size=8g --user "$(id -u):$(id -g)" \
  -e HOME=/tmp -e TORCH_HOME=/workspace/TrafficFuse/dert/checkpoints/torch \
  -e OMP_NUM_THREADS=8 \
  -v "$ROOT:/workspace/TrafficFuse/dert" \
  -v /data/datasets/COCO:/datasets/COCO:ro \
  -w /workspace/TrafficFuse/dert \
  "$IMAGE" .venv/bin/python "$@"
