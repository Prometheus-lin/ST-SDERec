#!/usr/bin/env bash
# End-to-end CPU smoke test on synthetic data (no GPU / external dataset required).
set -euo pipefail
cd "$(dirname "$0")/.."

OUT="${OUT:-/tmp/st_sderec_smoke}"
mkdir -p "${OUT}"

PYTHON="${PYTHON:-python3}"

"${PYTHON}" -m st_sderec.data.synthetic --out_dir "${OUT}/data" --name synthetic \
    --num_users 32 --num_items 64 --seq_len 10

COMMON=(
  --config configs/default.yaml
  --set
    data.dataset=synthetic
    data.processed_dir="${OUT}/data"
    experiment.output_dir="${OUT}/out"
    model.embed_dim=16
    model.hidden_dim=32
    model.num_layers=1
    data.num_meso_clusters=4
    optim.batch_size=16
    optim.epochs=2
    optim.warmup_ratio=0.1
    loss.use_watch_time_head=true
)

"${PYTHON}" -m st_sderec.train "${COMMON[@]}"
"${PYTHON}" -m st_sderec.evaluate "${COMMON[@]}" \
    --checkpoint "${OUT}/out/synthetic/best.pt" --split test
"${PYTHON}" -m st_sderec.offline_transport "${COMMON[@]}" \
    --checkpoint "${OUT}/out/synthetic/best.pt" \
    --out "${OUT}/out/synthetic/base_states.pt"
"${PYTHON}" -m st_sderec.infer "${COMMON[@]}" \
    --checkpoint "${OUT}/out/synthetic/best.pt" \
    --base_cache "${OUT}/out/synthetic/base_states.pt" \
    --num_users 3 --top_k 5
