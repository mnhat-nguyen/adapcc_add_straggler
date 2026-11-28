#!/bin/bash
# =============================================================================
# entrypoint.sh  --  Docker entry point for AdapCC CIFAR-10 benchmark
# =============================================================================
# Required:
#   NODE_RANK    -- this node's rank (0, 1, 2, or 3)
#   MASTER_ADDR  -- IP of world rank 0
#
# Optional:
#   MASTER_PORT          (default: 20015)
#   MODE                 straggler | baseline  (default: straggler)
#   NCCL_SOCKET_IFNAME   (default: enp8s0)
#   NCCL_IB_DISABLE      (default: 1)
#   NCCL_P2P_DISABLE     (default: 0)
#   NCCL_TIMEOUT         (default: 7200)
#   MODEL_NAME           (default: resnet101)
#   DATASET              (default: cifar10)
#   EPOCHS               (default: 100)
#   BATCH_SIZE           (default: 256)
#   LR                   (default: 0.05)
#   TC_INTERFACE         (default: enp8s0)
# =============================================================================
set -euo pipefail

: "${NODE_RANK:?ERROR: NODE_RANK is required (0-3)}"
: "${MASTER_ADDR:?ERROR: MASTER_ADDR is required}"

export MASTER_PORT="${MASTER_PORT:-20015}"
export NNODES=4
export NPROC_PER_NODE=1
export WORLD_SIZE=$((NNODES * NPROC_PER_NODE))
MODE="${MODE:-straggler}"

# ── NCCL settings (match Tinker) ─────────────────────────────────────────────
export NCCL_SOCKET_IFNAME="${NCCL_SOCKET_IFNAME:-enp8s0}"
export NCCL_IB_DISABLE="${NCCL_IB_DISABLE:-1}"
export NCCL_P2P_DISABLE="${NCCL_P2P_DISABLE:-0}"
export NCCL_TIMEOUT="${NCCL_TIMEOUT:-7200}"

# ── Training config ───────────────────────────────────────────────────────────
export MODEL_NAME="${MODEL_NAME:-resnet101}"
export DATASET="${DATASET:-cifar10}"
export DATA_ROOT="${DATA_ROOT:-/app/data_cache}"
export EPOCHS="${EPOCHS:-100}"
export BATCH_SIZE="${BATCH_SIZE:-256}"
export LR="${LR:-0.05}"
export TC_INTERFACE="${TC_INTERFACE:-enp8s0}"
export RESULTS_DIR="/app/results/${MODE}"
export LOG_INTERVAL="${LOG_INTERVAL:-20}"

# ── AdapCC backend (no detect/profile in Docker — use pre-shipped strategy) ──
export SOCKET_PORT="${SOCKET_PORT:-5000}"
export ENTRY_POINT="${ENTRY_POINT:--1}"
export STRATEGY_FILE="${STRATEGY_FILE:-./strategy/4.xml}"
export LOGICAL_GRAPH="${LOGICAL_GRAPH:-./topology/logical_graph_4n.xml}"
export PARALLEL_DEGREE="${PARALLEL_DEGREE:-4}"
export PROFILE_FREQ="${PROFILE_FREQ:-500}"

# ── Straggler config ──────────────────────────────────────────────────────────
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

# ── Generate ip_table.txt ─────────────────────────────────────────────────────
# entry_point=-1 (Docker default) only uses ip_table[0] for the gRPC
# coordinator address (= MASTER_ADDR). Fill all 4 lines with MASTER_ADDR;
# the scp-based dispatcher is not called in this mode.
mkdir -p ./topology
python3 -c "
with open('./topology/ip_table.txt', 'w') as f:
    for _ in range(4):
        f.write('${MASTER_ADDR}\n')
"

echo "============================================================"
echo " NODE_RANK   : ${NODE_RANK}"
echo " MASTER_ADDR : ${MASTER_ADDR}:${MASTER_PORT}"
echo " WORLD_SIZE  : ${WORLD_SIZE}"
echo " MODE        : ${MODE}"
echo " MODEL       : ${MODEL_NAME}  DATASET=${DATASET}  EPOCHS=${EPOCHS}"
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
    /app/train_cifar10.py
