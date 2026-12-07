#!/bin/bash
# =============================================================================
# run_all.sh  --  Run ViT-B/16 Tiny ImageNet experiments (baseline + straggler)
#
# Run this on EACH node simultaneously:
#   NODE_RANK=0 MASTER_ADDR=192.168.0.11 bash run_all.sh   # node 0
#   NODE_RANK=1 MASTER_ADDR=192.168.0.11 bash run_all.sh   # node 1
#   NODE_RANK=2 MASTER_ADDR=192.168.0.11 bash run_all.sh   # node 2
#   NODE_RANK=3 MASTER_ADDR=192.168.0.11 bash run_all.sh   # node 3
#
# Experiments run sequentially — start all nodes at the same time for each.
# =============================================================================
set -euo pipefail

: "${NODE_RANK:?ERROR: NODE_RANK is required}"
: "${MASTER_ADDR:?ERROR: MASTER_ADDR is required}"

DATA_DIR="${DATA_DIR:-/home/dnclab/data_cache}"
RESULTS_DIR="${RESULTS_DIR:-/home/dnclab/results}"
TORCH_CACHE="${TORCH_CACHE:-/home/dnclab/torch_cache}"
HF_CACHE="${HF_CACHE:-/home/dnclab/hf_cache}"

mkdir -p "${TORCH_CACHE}" "${HF_CACHE}"

echo "============================================================"
echo " run_all.sh — ViT-B/16 Tiny ImageNet (batch=128)"
echo " NODE_RANK   : ${NODE_RANK}"
echo " MASTER_ADDR : ${MASTER_ADDR}"
echo "============================================================"

# ── 1. ViT baseline (no straggler) ───────────────────────────────────────────
# echo ""
# echo ">>> [1/2] ViT-B/16 — BASELINE"
# docker run --rm --gpus all --network host --cap-add NET_ADMIN --shm-size=4g \
#     -e NODE_RANK="${NODE_RANK}" \
#     -e MASTER_ADDR="${MASTER_ADDR}" \
#     -e MODE=baseline \
#     -e BATCH_SIZE=128 \
#     -v "${DATA_DIR}":/app/data_cache \
#     -v "${RESULTS_DIR}":/app/results \
#     adapcc_vit:latest

# ── 2. ViT straggler (tc + comp sleep) ───────────────────────────────────────
echo ""
echo ">>> [2/2] ViT-B/16 — STRAGGLER (tc + comp sleep, batch=128)"
docker run --rm --gpus all --network host --cap-add NET_ADMIN --shm-size=4g \
    -e NODE_RANK="${NODE_RANK}" \
    -e MASTER_ADDR="${MASTER_ADDR}" \
    -e MODE=straggler \
    -e BATCH_SIZE=128 \
    -v "${DATA_DIR}":/app/data_cache \
    -v "${RESULTS_DIR}":/app/results \
    -v "${TORCH_CACHE}":/root/.cache/torch \
    -v "${HF_CACHE}":/root/.cache/huggingface \
    adapcc_vit:latest

echo ""
echo "============================================================"
echo " All experiments complete."
echo " Results on node 0:"
echo "   ${RESULTS_DIR}/baseline/adapcc_vit_metrics.json"
echo "   ${RESULTS_DIR}/straggler/adapcc_vit_metrics.json"
echo "============================================================"
