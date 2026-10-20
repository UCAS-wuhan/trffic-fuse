#!/usr/bin/env bash
# Source-only transfer package; checkpoints and datasets remain separate.
set -euo pipefail
cd "$(dirname "$0")/.."
destination="${1:-outputs/internal-transfer}"
mkdir -p "$destination"
git archive --format=tar.gz -o "$destination/trafficfuse-source.tar.gz" HEAD \
  src tests configs docs scripts README.md pyproject.toml requirements-internal.txt
git rev-parse HEAD
printf 'Source archive: %s/trafficfuse-source.tar.gz\n' "$destination"
