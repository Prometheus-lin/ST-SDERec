#!/usr/bin/env bash
# Example training / evaluation pipeline for one dataset.
#
# Usage: bash scripts/train_all.sh <dataset> [extra --set overrides ...]
# Example: bash scripts/train_all.sh kuairec
set -euo pipefail
cd "$(dirname "$0")/.."

PYTHON="${PYTHON:-python3}"

DATASET="${1:-kuairec}"
shift || true

"${PYTHON}" -m st_sderec.train --config "configs/${DATASET}.yaml" --set "$@"
"${PYTHON}" -m st_sderec.evaluate --config "configs/${DATASET}.yaml" --set "$@" \
    --checkpoint "outputs/${DATASET}/best.pt" --split test
"${PYTHON}" -m st_sderec.offline_transport --config "configs/${DATASET}.yaml" --set "$@" \
    --checkpoint "outputs/${DATASET}/best.pt" \
    --out "outputs/${DATASET}/base_states.pt"
"${PYTHON}" -m st_sderec.infer --config "configs/${DATASET}.yaml" --set "$@" \
    --checkpoint "outputs/${DATASET}/best.pt" \
    --base_cache "outputs/${DATASET}/base_states.pt" --num_users 5 --top_k 10
