#!/usr/bin/env bash
set -euo pipefail
ROOT=$(cd "$(dirname "$0")/.." && pwd)
IMAGE=$(cat "$ROOT/docs/container-image-id.txt")
docker run --rm --user "$(id -u):$(id -g)" -e HOME=/tmp \
  -v "$ROOT:/workspace/TrafficFuse/dert" -w /workspace/TrafficFuse/dert "$IMAGE" \
  bash -c 'set -euo pipefail
python -m venv --system-site-packages .venv
printf "%s\n" /opt/venvs/torch/lib/python3.10/site-packages > .venv/lib/python3.10/site-packages/trafficfuse-base.pth
.venv/bin/python -m pip install numpy==2.2.6 pycocotools==2.0.11
.venv/bin/python -m pip freeze > docs/environment-lock.txt
.venv/bin/python -c "import torch,torchvision,scipy,pycocotools; print(torch.__version__,torchvision.__version__)"'
mkdir -p "$ROOT/checkpoints/torch/hub/checkpoints"
fetch_verified() {
  local url=$1 target=$2 expected=$3
  if [[ -f "$target" ]] && printf '%s  %s\n' "$expected" "$target" | sha256sum -c - >/dev/null 2>&1; then
    echo "Verified existing asset: $target"
    return
  fi
  curl -fL --retry 5 -C - "$url" -o "$target"
  printf '%s  %s\n' "$expected" "$target" | sha256sum -c -
}
fetch_verified https://dl.fbaipublicfiles.com/detr/detr-r50-e632da11.pth \
  "$ROOT/checkpoints/detr-r50-e632da11.pth" \
  e632da11ec76ae67bac2f8579fbed3724e08dead7d200ca13e019b197784eadc
fetch_verified https://download.pytorch.org/models/resnet50-0676ba61.pth \
  "$ROOT/checkpoints/torch/hub/checkpoints/resnet50-0676ba61.pth" \
  0676ba61b6795bbe1773cffd859882e5e297624d384b6993f7c9e683e722fb8a
