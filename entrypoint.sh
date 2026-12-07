#!/bin/bash
# =============================================================================
# entrypoint.sh  --  ViT-B/16 on Tiny ImageNet with straggler injection
# =============================================================================
# Required:
#   NODE_RANK    -- this node's rank (0-3)
#   MASTER_ADDR  -- IP of world rank 0
#
# Optional:
#   MASTER_PORT  (default: 20015)
#   MODE         straggler | baseline  (default: straggler)
#   NCCL_SOCKET_IFNAME  (default: enp8s0)
#   All training params read from config.py defaults if not set.
# =============================================================================
set -euo pipefail

: "${NODE_RANK:?ERROR: NODE_RANK is required (0-3)}"
: "${MASTER_ADDR:?ERROR: MASTER_ADDR is required}"

export MASTER_PORT="${MASTER_PORT:-20015}"
export NNODES=4
export NPROC_PER_NODE=1
export WORLD_SIZE=$((NNODES * NPROC_PER_NODE))
MODE="${MODE:-straggler}"

export NCCL_SOCKET_IFNAME="${NCCL_SOCKET_IFNAME:-enp8s0}"
export NCCL_IB_DISABLE="${NCCL_IB_DISABLE:-1}"
export NCCL_P2P_DISABLE="${NCCL_P2P_DISABLE:-0}"
export NCCL_TIMEOUT="${NCCL_TIMEOUT:-7200}"

export DATA_ROOT="${DATA_ROOT:-/app/data_cache}"
export RESULTS_DIR="/app/results/${MODE}"

if [ "${MODE}" = "straggler" ]; then
    export INJECT_TC="${INJECT_TC:-1}"
    export INJECT_SLEEP="${INJECT_SLEEP:-0}"
    export SLEEP_TARGET_RANK="${SLEEP_TARGET_RANK:-0}"
    export SLEEP_PROB_ON="${SLEEP_PROB_ON:-0.30}"
    export SLEEP_PROB_OFF="${SLEEP_PROB_OFF:-0.20}"
    export SLEEP_CHECK_INTERVAL="${SLEEP_CHECK_INTERVAL:-10}"
    export SLEEP_START_AFTER="${SLEEP_START_AFTER:-15}"
    export TC_BANDWIDTH_MAX="${TC_BANDWIDTH_MAX:-1000mbit}"
    export COMP_INJECT_SLEEP="${COMP_INJECT_SLEEP:-1}"
    export COMP_SLEEP_TARGET_RANK="${COMP_SLEEP_TARGET_RANK:--1}"
    export COMP_SLEEP_PROB_ON="${COMP_SLEEP_PROB_ON:-0.20}"
    export COMP_SLEEP_PROB_OFF="${COMP_SLEEP_PROB_OFF:-0.20}"
    export COMP_SLEEP_DURATION_RATIO="${COMP_SLEEP_DURATION_RATIO:-0.4}"
else
    export INJECT_TC=0
    export INJECT_SLEEP=0
    export COMP_INJECT_SLEEP=0
fi

echo "============================================================"
echo " NODE_RANK   : ${NODE_RANK}"
echo " MASTER_ADDR : ${MASTER_ADDR}:${MASTER_PORT}"
echo " WORLD_SIZE  : ${WORLD_SIZE}"
echo " MODE        : ${MODE}"
echo " NIC         : ${NCCL_SOCKET_IFNAME}"
echo " RESULTS_DIR : ${RESULTS_DIR}"
echo "============================================================"

mkdir -p "${RESULTS_DIR}"

exec torchrun \
    --nproc_per_node="${NPROC_PER_NODE}" \
    --nnodes="${NNODES}" \
    --node_rank="${NODE_RANK}" \
    --master_addr="${MASTER_ADDR}" \
    --master_port="${MASTER_PORT}" \
    --rdzv_backend=static \
    --rdzv_endpoint="${MASTER_ADDR}:${MASTER_PORT}" \
    /app/train_vit_ddp.py
