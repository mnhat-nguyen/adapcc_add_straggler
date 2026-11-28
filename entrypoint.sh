#!/bin/bash
# =============================================================================
# entrypoint.sh  --  Docker entry point for AdapCC CIFAR-10 benchmark
# =============================================================================
# Required:
#   NODE_RANK    -- this node's rank (0, 1, 2, or 3)
#   MASTER_ADDR  -- IP of world rank 0
#
# Optional (all map to AdapCCConfig fields via env vars):
#   MASTER_PORT          (default: 20015)
#   MODE                 straggler | baseline  (default: straggler)
#   MODEL_NAME           (default: resnet101)
#   DATASET              (default: cifar10)
#   EPOCHS               (default: 100)
#   BATCH_SIZE           (default: 256)
#   LR                   (default: 0.05)
#   TC_INTERFACE         (default: enp8s0)
#   INJECT_TC            straggler mode only (default: 1)
#   SLEEP_TARGET_RANK    (default: 0)
#   SLEEP_PROB_ON        (default: 0.30)
#   SLEEP_PROB_OFF       (default: 0.20)
#   TC_BANDWIDTH_MAX     (default: 1000mbit)
#   COMP_INJECT_SLEEP    straggler mode only (default: 1)
#   COMP_SLEEP_TARGET_RANK (default: -1, all ranks)
# =============================================================================
set -euo pipefail

: "${NODE_RANK:?ERROR: NODE_RANK is required (0-3)}"
: "${MASTER_ADDR:?ERROR: MASTER_ADDR is required}"

MASTER_PORT="${MASTER_PORT:-20015}"
NNODES=4
NPROC_PER_NODE=1
MODE="${MODE:-straggler}"

export MODEL_NAME="${MODEL_NAME:-resnet101}"
export DATASET="${DATASET:-cifar10}"
export DATA_ROOT="${DATA_ROOT:-/app/data_cache}"
export EPOCHS="${EPOCHS:-100}"
export BATCH_SIZE="${BATCH_SIZE:-256}"
export LR="${LR:-0.05}"
export TC_INTERFACE="${TC_INTERFACE:-enp8s0}"
export RESULTS_DIR="/app/results/${MODE}"
export LOG_INTERVAL="${LOG_INTERVAL:-20}"

# AdapCC backend — use pre-shipped strategy, no detection/profiling in Docker
export SOCKET_PORT="${SOCKET_PORT:-5000}"
export ENTRY_POINT="${ENTRY_POINT:--1}"
export STRATEGY_FILE="${STRATEGY_FILE:-./strategy/4.xml}"
export LOGICAL_GRAPH="${LOGICAL_GRAPH:-./topology/logical_graph_4n.xml}"
export PARALLEL_DEGREE="${PARALLEL_DEGREE:-4}"
export PROFILE_FREQ="${PROFILE_FREQ:-500}"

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
echo " MODE        : ${MODE}"
echo " MODEL       : ${MODEL_NAME}  DATASET=${DATASET}  EPOCHS=${EPOCHS}"
echo " RESULTS_DIR : ${RESULTS_DIR}"
echo "============================================================"

# AdapCC uses mpirun. The launcher.py generates the mpirun command and
# writes the ip_table.txt needed by CudaCommu. Run it from the MASTER node.
# On non-master nodes, torchrun is used as a simpler alternative if mpirun
# is not available.
if [ "${NODE_RANK}" = "0" ]; then
    exec python launcher.py \
        --num-process $((NNODES * NPROC_PER_NODE)) \
        --ips "${MASTER_ADDR}:${NNODES}" \
        --master "${MASTER_ADDR}" \
        --mpi-path "$(which mpirun)" \
        --net-device "${TC_INTERFACE}:1" \
        --exec-file train_cifar10.py \
        --socket_port "${SOCKET_PORT}" \
        --entry_point "${ENTRY_POINT}" \
        --strategy_file "${STRATEGY_FILE}" \
        --logical_graph "${LOGICAL_GRAPH}" \
        --parallel_degree "${PARALLEL_DEGREE}" \
        --profile_freq "${PROFILE_FREQ}"
else
    # Non-master nodes: wait for mpirun from master to connect
    exec python train_cifar10.py
fi
