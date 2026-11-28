#!/bin/bash
# =============================================================================
# launch_cifar10.sh  --  Launch ResNet101/CIFAR-10 with AdapCC + straggler
# =============================================================================
# Required:
#   MASTER    -- IP of world rank 0 node
#   MPI_PATH  -- path to mpirun binary
#
# Optional (all map to AdapCCConfig fields via env vars):
#   NUM_PROCESS      (default: 4)
#   IPS              (default: same host x4)
#   NET_DEVICE       (default: mlx5_0:1)
#   SOCKET_PORT      (default: 5000)
#   ENTRY_POINT      (default: -1  no detect/profile)
#   STRATEGY_FILE    (default: ./strategy/4.xml)
#   LOGICAL_GRAPH    (default: ./topology/logical_graph_4n.xml)
#   PARALLEL_DEGREE  (default: 4)
#   PROFILE_FREQ     (default: 500)
#   MODEL_NAME       (default: resnet101)
#   DATASET          (default: cifar10)
#   DATA_ROOT        (default: ./data_cache)
#   EPOCHS           (default: 100)
#   BATCH_SIZE       (default: 256)
#   LR               (default: 0.05)
#   INJECT_TC        (default: 1)
#   INJECT_SLEEP     (default: 0)
#   SLEEP_TARGET_RANK (default: 0)
#   SLEEP_PROB_ON    (default: 0.30)
#   SLEEP_PROB_OFF   (default: 0.20)
#   TC_INTERFACE     (default: enp8s0)
#   TC_BANDWIDTH_MAX (default: 1000mbit)
#   COMP_INJECT_SLEEP (default: 1)
#   COMP_SLEEP_TARGET_RANK (default: -1, all ranks)
#   RESULTS_DIR      (default: ./results/straggler)
# =============================================================================

set -euo pipefail

MASTER="${MASTER:?ERROR: MASTER (rank-0 IP) is required}"
MPI_PATH="${MPI_PATH:-/home/xyzhao/openmpi/bin/mpirun}"
NUM_PROCESS="${NUM_PROCESS:-4}"
IPS="${IPS:-${MASTER}:${NUM_PROCESS}}"
NET_DEVICE="${NET_DEVICE:-mlx5_0:1}"

export SOCKET_PORT="${SOCKET_PORT:-5000}"
export ENTRY_POINT="${ENTRY_POINT:--1}"
export STRATEGY_FILE="${STRATEGY_FILE:-./strategy/4.xml}"
export LOGICAL_GRAPH="${LOGICAL_GRAPH:-./topology/logical_graph_4n.xml}"
export PARALLEL_DEGREE="${PARALLEL_DEGREE:-4}"
export PROFILE_FREQ="${PROFILE_FREQ:-500}"

export MODEL_NAME="${MODEL_NAME:-resnet101}"
export DATASET="${DATASET:-cifar10}"
export DATA_ROOT="${DATA_ROOT:-./data_cache}"
export EPOCHS="${EPOCHS:-100}"
export BATCH_SIZE="${BATCH_SIZE:-256}"
export LR="${LR:-0.05}"

export INJECT_TC="${INJECT_TC:-1}"
export INJECT_SLEEP="${INJECT_SLEEP:-0}"
export SLEEP_TARGET_RANK="${SLEEP_TARGET_RANK:-0}"
export SLEEP_PROB_ON="${SLEEP_PROB_ON:-0.30}"
export SLEEP_PROB_OFF="${SLEEP_PROB_OFF:-0.20}"
export SLEEP_CHECK_INTERVAL="${SLEEP_CHECK_INTERVAL:-10}"
export SLEEP_START_AFTER="${SLEEP_START_AFTER:-15}"
export TC_INTERFACE="${TC_INTERFACE:-enp8s0}"
export TC_BANDWIDTH_MAX="${TC_BANDWIDTH_MAX:-1000mbit}"

export COMP_INJECT_SLEEP="${COMP_INJECT_SLEEP:-1}"
export COMP_SLEEP_TARGET_RANK="${COMP_SLEEP_TARGET_RANK:--1}"
export COMP_SLEEP_PROB_ON="${COMP_SLEEP_PROB_ON:-0.20}"
export COMP_SLEEP_PROB_OFF="${COMP_SLEEP_PROB_OFF:-0.20}"
export COMP_SLEEP_DURATION_RATIO="${COMP_SLEEP_DURATION_RATIO:-0.4}"

export RESULTS_DIR="${RESULTS_DIR:-./results/straggler}"
export LOG_INTERVAL="${LOG_INTERVAL:-20}"

echo "============================================================"
echo " AdapCC CIFAR-10 benchmark"
echo " MASTER       : ${MASTER}"
echo " NUM_PROCESS  : ${NUM_PROCESS}  IPS: ${IPS}"
echo " MODEL        : ${MODEL_NAME}  EPOCHS=${EPOCHS}  BATCH=${BATCH_SIZE}"
echo " INJECT_TC    : ${INJECT_TC}   COMP_INJECT_SLEEP: ${COMP_INJECT_SLEEP}"
echo " RESULTS_DIR  : ${RESULTS_DIR}"
echo "============================================================"

python launcher.py \
    --num-process "${NUM_PROCESS}" \
    --ips "${IPS}" \
    --master "${MASTER}" \
    --mpi-path "${MPI_PATH}" \
    --net-device "${NET_DEVICE}" \
    --exec-file train_cifar10.py \
    --socket_port "${SOCKET_PORT}" \
    --entry_point "${ENTRY_POINT}" \
    --strategy_file "${STRATEGY_FILE}" \
    --logical_graph "${LOGICAL_GRAPH}" \
    --parallel_degree "${PARALLEL_DEGREE}" \
    --profile_freq "${PROFILE_FREQ}"
