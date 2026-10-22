#!/usr/bin/env bash
set -euo pipefail

script_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
project_dir="$(cd "${script_dir}/.." && pwd)"
workspace_dir="$(dirname "${project_dir}")"
container_project="/workspace/TrafficFuse/FastTracker"
image="${FASTTRACKER_IMAGE:-trafficfuse:torch2.11.0-cu130-py310-v1}"
dataset="${FASTTRACKER_DATASET:-/data/datasets/FastTracker-Benchmark}"
torch_wheels="${FASTTRACKER_TORCH_WHEELS:-/data/docker/artifacts/torch/torch-2.11.0-cu130-py310}"

dry_run=false
if [[ "${1:-}" == "--dry-run" ]]; then
    dry_run=true
    shift
fi

if [[ "$#" -eq 0 ]]; then
    set -- bash
fi

command=(
    docker run --rm -i
    --gpus all
    --ipc host
    --user "$(id -u):$(id -g)"
    -e "HOME=${container_project}/.container-home"
    -e "UV_CACHE_DIR=${container_project}/.uv-cache"
    -v "${workspace_dir}:/workspace/TrafficFuse"
    -v "${dataset}:/datasets/FastTracker-Benchmark:ro"
    -v "${torch_wheels}:/torch-wheels:ro"
    -w "${container_project}"
    "${image}"
    "$@"
)

if [[ "${dry_run}" == true ]]; then
    python3 -c 'import json, sys; print(json.dumps(sys.argv[1:]))' "${command[@]}"
elif [[ -f /.dockerenv ]]; then
    exec "$@"
else
    exec "${command[@]}"
fi
