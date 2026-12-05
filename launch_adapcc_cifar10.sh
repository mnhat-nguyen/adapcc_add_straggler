#!/bin/bash
# =============================================================================
# launch_adapcc_cifar10.sh  --  Launch train_cifar10_adapcc.py with mpirun
#
# Uses original AdapCC communicator.so backend (IB/UCX, relay mechanism).
# Requires passwordless SSH between nodes.
#
# Required:
#   MASTER    -- IP of world rank 0 (also used for MASTER_ADDR)
#   MPI_PATH  -- path to mpirun binary
#   IPS       -- mpirun hostfile format: ip1:1,ip2:1,ip3:1,ip4:1
#
# Optional (all map to AdapCCConfig via env vars):
#   NET_DEVICE       (default: mlx5_0:1)
#   MODE             straggler | baseline  (default: straggler)
#   MODEL_NAME       (default: resnet101)
#   EPOCHS           (default: 100)
#   BATCH_SIZE       (default: 256)
#   INJECT_TC        (default: 1)
#   COMP_INJECT_SLEEP (default: 1)
#   RESULTS_DIR      (default: ./results/adapcc_straggler)
# =============================================================================
set -euo pipefail

MASTER="${MASTER:?ERROR: MASTER (rank-0 IP) is required}"
MPI_PATH="${MPI_PATH:-/home/xyzhao/openmpi/bin/mpirun}"
IPS="${IPS:-${MASTER}:4}"
NET_DEVICE="${NET_DEVICE:-mlx5_0:1}"
MODE="${MODE:-straggler}"

# ── Training config ───────────────────────────────────────────────────────────
export MODEL_NAME="${MODEL_NAME:-resnet101}"
export DATASET="${DATASET:-cifar10}"
export DATA_ROOT="${DATA_ROOT:-./data_cache}"
export EPOCHS="${EPOCHS:-100}"
export BATCH_SIZE="${BATCH_SIZE:-256}"
export LR="${LR:-0.05}"
export MASTER_ADDR="${MASTER}"
export MASTER_PORT="${MASTER_PORT:-20015}"

# ── AdapCC backend ────────────────────────────────────────────────────────────
export SOCKET_PORT="${SOCKET_PORT:-5000}"
export ENTRY_POINT="${ENTRY_POINT:--1}"
export STRATEGY_FILE="${STRATEGY_FILE:-./strategy/4.xml}"
export LOGICAL_GRAPH="${LOGICAL_GRAPH:-./topology/logical_graph_4n.xml}"
export PARALLEL_DEGREE="${PARALLEL_DEGREE:-4}"
export PROFILE_FREQ="${PROFILE_FREQ:-0}"

# ── Straggler config ──────────────────────────────────────────────────────────
if [ "${MODE}" = "straggler" ]; then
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
    export RESULTS_DIR="${RESULTS_DIR:-./results/adapcc_straggler}"
else
    export INJECT_TC=0
    export INJECT_SLEEP=0
    export COMP_INJECT_SLEEP=0
    export RESULTS_DIR="${RESULTS_DIR:-./results/adapcc_baseline}"
fi

# ── Generate ip_table.txt ─────────────────────────────────────────────────────
python3 -c "
ips = '${IPS}'.split(',')
with open('./topology/ip_table.txt', 'w') as f:
    for item in ips:
        host = item.strip().split(':')[0]
        count = int(item.strip().split(':')[1]) if ':' in item else 1
        for _ in range(count):
            f.write(host + '\n')
print('ip_table.txt written')
"

# Distribute ip_table.txt to all nodes via scp
python3 -c "
ips = set()
for item in '${IPS}'.split(','):
    ips.add(item.strip().split(':')[0])
import os
work_dir = os.path.dirname(os.path.abspath('${0}'))
for ip in ips:
    os.system(f'scp ./topology/ip_table.txt {ip}:{work_dir}/topology/ip_table.txt')
print('ip_table.txt distributed')
"

echo "============================================================"
echo " MASTER      : ${MASTER}"
echo " IPS         : ${IPS}"
echo " MODE        : ${MODE}"
echo " MODEL       : ${MODEL_NAME}  EPOCHS=${EPOCHS}  BATCH=${BATCH_SIZE}"
echo " INJECT_TC   : ${INJECT_TC}   COMP_INJECT_SLEEP: ${COMP_INJECT_SLEEP}"
echo " RESULTS_DIR : ${RESULTS_DIR}"
echo "============================================================"

mkdir -p "${RESULTS_DIR}"

# ── Run mpirun directly with all env vars forwarded via -x ────────────────────
${MPI_PATH} -np 4 \
    -H "${IPS}" \
    -mca pml ucx \
    -x UCX_NET_DEVICES="${NET_DEVICE}" \
    -x MASTER_ADDR \
    -x MASTER_PORT \
    -x PATH \
    -x LD_LIBRARY_PATH \
    -x MODEL_NAME \
    -x DATASET \
    -x DATA_ROOT \
    -x EPOCHS \
    -x BATCH_SIZE \
    -x LR \
    -x SOCKET_PORT \
    -x ENTRY_POINT \
    -x STRATEGY_FILE \
    -x LOGICAL_GRAPH \
    -x PARALLEL_DEGREE \
    -x PROFILE_FREQ \
    -x INJECT_TC \
    -x INJECT_SLEEP \
    -x SLEEP_TARGET_RANK \
    -x SLEEP_PROB_ON \
    -x SLEEP_PROB_OFF \
    -x SLEEP_CHECK_INTERVAL \
    -x SLEEP_START_AFTER \
    -x TC_INTERFACE \
    -x TC_BANDWIDTH_MAX \
    -x COMP_INJECT_SLEEP \
    -x COMP_SLEEP_TARGET_RANK \
    -x RESULTS_DIR \
    python train_cifar10_adapcc.py
