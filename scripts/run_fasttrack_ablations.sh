#!/usr/bin/env bash
set -euo pipefail

script_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
project_dir="$(cd "${script_dir}/.." && pwd)"
runner="${project_dir}/scripts/fasttracker_container.sh"
checkpoint="${1:-YOLOX_outputs/yolox_s/best_ckpt.pth.tar}"
gt_root="data/fasttrack/val_gt"
split_manifest="data/fasttrack/manifest.json"
evidence_root="YOLOX_outputs/fasttrack_ablations"

if [[ ! -f "${project_dir}/${checkpoint}" ]]; then
    echo "Checkpoint not found: ${project_dir}/${checkpoint}" >&2
    exit 1
fi

run_mode() {
    local mode="$1"
    local config="$2"
    local slug="${mode//-/_}"
    local experiment="fasttrack_${slug}"

    "${runner}" .venv/bin/python -m tools.track \
        --exp_file exps/example/fasttrack/yolox_s.py \
        --experiment-name "${experiment}" \
        --ckpt "${checkpoint}" \
        --devices 1 \
        --batch-size 1 \
        --fp16 \
        --tracker "${mode}" \
        --config "${config}" \
        --gt-folder "${gt_root}"

    local results_dir
    results_dir="$("${runner}" .venv/bin/python tools/get_latest_run.py "YOLOX_outputs/${experiment}")"
    "${runner}" .venv/bin/python -m tools.evaluate_fasttrack \
        --gt-root "${gt_root}" \
        --results "${results_dir}" \
        --output "${evidence_root}/${slug}" \
        --tracker-name "${mode}" \
        --checkpoint "${checkpoint}" \
        --split-manifest "${split_manifest}" \
        --config "${config}"
}

run_mode byte configs/fasttrack/byte.json
run_mode fast configs/fasttrack/fast.json
run_mode fast-cls configs/fasttrack/fast_cls.json

fast_results="$("${runner}" .venv/bin/python tools/get_latest_run.py YOLOX_outputs/fasttrack_fast)"
gsi_results="${evidence_root}/fast_gsi/results"
"${runner}" mkdir -p "${gsi_results}"
"${runner}" .venv/bin/python -m tools.GSI \
    --loadpath "${fast_results}" \
    --savepath "${gsi_results}"
"${runner}" .venv/bin/python -m tools.evaluate_fasttrack \
    --gt-root "${gt_root}" \
    --results "${gsi_results}" \
    --output "${evidence_root}/fast_gsi" \
    --tracker-name fast-gsi \
    --checkpoint "${checkpoint}" \
    --split-manifest "${split_manifest}" \
    --config configs/fasttrack/fast.json
