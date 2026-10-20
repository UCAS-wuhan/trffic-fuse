#!/usr/bin/env bash
set -euo pipefail
cd /workspace/TrafficFuse/trafficfuse
export PYTHONPATH=src
export OMP_NUM_THREADS=2
python -m pytest -q
python -m trafficfuse.tracking train --dim 64 --epochs 60 --wait 12 --device cuda:0 --max-seconds 180 --checkpoint outputs/recurrent-tracker-smoke/full.pt
python -m trafficfuse.tracking train --dim 64 --epochs 60 --wait 12 --device cuda:0 --max-seconds 180 --no-relations --checkpoint outputs/recurrent-tracker-smoke/no-relation.pt
python -m trafficfuse.tracking evaluate --device cuda:0 --wait 120 --checkpoint outputs/recurrent-tracker-smoke/full.pt --no-relation-checkpoint outputs/recurrent-tracker-smoke/no-relation.pt --output outputs/recurrent-tracker-smoke/long
