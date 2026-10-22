#!/usr/bin/env bash
set -euo pipefail

script_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
project_dir="$(cd "${script_dir}/.." && pwd)"

args=(
    .venv/bin/python -m tools.train
    --exp_file exps/example/fasttrack/yolox_s.py
    --devices 1
    --batch-size 32
)

if [[ -n "${FASTTRACKER_CKPT:-}" ]]; then
    args+=(--ckpt "${FASTTRACKER_CKPT}")
fi

exec "${project_dir}/scripts/fasttracker_container.sh" "${args[@]}" "$@"
