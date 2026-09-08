#!/usr/bin/env bash
set -Eeuo pipefail

DATA_ROOT="/data/datasets/V2X-Radar-I"
ARCHIVE_DIR="${DATA_ROOT}/archives"
ARCHIVE="${ARCHIVE_DIR}/V2X-Radar-I.tar.gz"
PROJECT_ROOT="/data/projects/TrafficFuse"
STATUS="${PROJECT_ROOT}/outputs/v2x-radar-i-download-status.json"
CHECKSUMS="${PROJECT_ROOT}/outputs/v2x-radar-i-archive.sha256"
MEMBERS="${PROJECT_ROOT}/outputs/v2x-radar-i-archive-members.txt"
URL="https://huggingface.co/datasets/yanglei18/V2X-Radar/resolve/main/V2X-Radar-I/V2X-Radar-I.tar.gz?download=true"
EXPECTED_SIZE="27104025676"
EXPECTED_SHA256="7629c36f072b749ef318a08f1d02d0d728f99762e91ef4e4da894fd056f32f53"

# User-level systemd services do not inherit the interactive proxy settings.
export http_proxy="${http_proxy:-http://127.0.0.1:17890}"
export https_proxy="${https_proxy:-http://127.0.0.1:17890}"
export HTTP_PROXY="${HTTP_PROXY:-${http_proxy}}"
export HTTPS_PROXY="${HTTPS_PROXY:-${https_proxy}}"

mkdir -p "${ARCHIVE_DIR}" "${PROJECT_ROOT}/outputs"

failure_status() {
  code=$?
  printf '{"status":"failed","exit_code":%d,"finished_at":"%s"}\n' \
    "${code}" "$(date --iso-8601=seconds)" > "${STATUS}"
  exit "${code}"
}
trap failure_status ERR

printf '{"status":"downloading","expected_bytes":%s,"started_at":"%s"}\n' \
  "${EXPECTED_SIZE}" "$(date --iso-8601=seconds)" > "${STATUS}"

if test "${V2X_RADAR_USE_PARALLEL_RANGE:-0}" = "1"; then
  parts_dir="${ARCHIVE}.parts"
  wget_partial="${ARCHIVE}.wget-partial"
  mkdir -p "${parts_dir}"
  if test -f "${wget_partial}" && ! test -e "${parts_dir}/000000.part"; then
    mv "${wget_partial}" "${parts_dir}/000000.part"
  fi
  python3 "${PROJECT_ROOT}/scripts/parallel_range_download.py" \
    "${URL}" \
    "${ARCHIVE}" \
    "${EXPECTED_SIZE}" \
    --workers "${V2X_RADAR_DOWNLOAD_WORKERS:-48}" \
    --status "${STATUS}"
elif test "${V2X_RADAR_USE_HF_XET:-0}" = "1"; then
  HF_LOCAL_DIR="${DATA_ROOT}/.hf-download"
  mkdir -p "${HF_LOCAL_DIR}"
  downloaded=$(python -c '
import sys
from huggingface_hub import hf_hub_download

print(hf_hub_download(
    repo_id="yanglei18/V2X-Radar",
    filename="V2X-Radar-I/V2X-Radar-I.tar.gz",
    repo_type="dataset",
    local_dir=sys.argv[1],
))
' "${HF_LOCAL_DIR}")
  mv -f "${downloaded}" "${ARCHIVE}"
else
  wget \
    --continue \
    --progress=dot:giga \
    --timeout=300 \
    --read-timeout=300 \
    --tries=0 \
    --output-document="${ARCHIVE}" \
    "${URL}"
fi

actual_size=$(stat --format='%s' "${ARCHIVE}")
test "${actual_size}" -eq "${EXPECTED_SIZE}"
printf '%s  %s\n' "${EXPECTED_SHA256}" "${ARCHIVE}" | sha256sum --check
sha256sum "${ARCHIVE}" > "${CHECKSUMS}"

printf '{"status":"verifying","archive_bytes":%s,"updated_at":"%s"}\n' \
  "${actual_size}" "$(date --iso-8601=seconds)" > "${STATUS}"

tar -tzf "${ARCHIVE}" > "${MEMBERS}"
if awk '$0 ~ /^\// || $0 ~ /(^|\/)\.\.(\/|$)/ { bad=1 } END { exit bad ? 0 : 1 }' "${MEMBERS}"; then
  echo "Refusing to extract archive containing absolute or path traversal entries" >&2
  exit 1
fi

printf '{"status":"extracting","archive_bytes":%s,"updated_at":"%s"}\n' \
  "${actual_size}" "$(date --iso-8601=seconds)" > "${STATUS}"

# Normalize either archive layout so training/ and ImageSets/ live directly
# below /data/datasets/V2X-Radar-I.
if awk -F/ 'NF && $1 != "V2X-Radar-I" { different=1 } END { exit different ? 1 : 0 }' "${MEMBERS}"; then
  tar -xzf "${ARCHIVE}" --strip-components=1 -C "${DATA_ROOT}"
else
  tar -xzf "${ARCHIVE}" -C "${DATA_ROOT}"
fi

test -d "${DATA_ROOT}/training"
test -d "${DATA_ROOT}/ImageSets"
file_count=$(find "${DATA_ROOT}/training" "${DATA_ROOT}/ImageSets" -type f | wc -l)

printf '{"status":"complete","archive_bytes":%s,"files":%s,"finished_at":"%s"}\n' \
  "${actual_size}" "${file_count}" "$(date --iso-8601=seconds)" > "${STATUS}"
trap - ERR
