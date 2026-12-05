#!/bin/bash
# =============================================================================
# launch_adapcc_bert.sh  --  BERT/SQuAD 1.1 with AdapCC backend + straggler
# =============================================================================
set -euo pipefail

MASTER="${MASTER:?ERROR: MASTER (rank-0 IP) is required}"
MPI_PATH="${MPI_PATH:-/home/xyzhao/openmpi/bin/mpirun}"
IPS="${IPS:-${MASTER}:4}"
NET_DEVICE="${NET_DEVICE:-mlx5_0:1}"
MODE="${MODE:-straggler}"

export MODEL_NAME="${MODEL_NAME:-bert-base-uncased}"
export DATASET="${DATASET:-squad}"
export DATA_ROOT="${DATA_ROOT:-./data_cache}"
export EPOCHS="${EPOCHS:-2}"
export BATCH_SIZE="${BATCH_SIZE:-64}"
export LR="${LR:-2e-5}"
export MAX_SEQ_LENGTH="${MAX_SEQ_LENGTH:-384}"
export WARMUP_RATIO="${WARMUP_RATIO:-0.06}"
export GRAD_CLIP="${GRAD_CLIP:-1.0}"
export EVAL_INTERVAL="${EVAL_INTERVAL:-5}"
export MASTER_ADDR="${MASTER}"
export MASTER_PORT="${MASTER_PORT:-20015}"

export SOCKET_PORT="${SOCKET_PORT:-5000}"
export ENTRY_POINT="${ENTRY_POINT:--1}"
export STRATEGY_FILE="${STRATEGY_FILE:-./strategy/4.xml}"
export LOGICAL_GRAPH="${LOGICAL_GRAPH:-./topology/logical_graph_4n.xml}"
export PARALLEL_DEGREE="${PARALLEL_DEGREE:-4}"
export PROFILE_FREQ="${PROFILE_FREQ:-0}"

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
    export RESULTS_DIR="${RESULTS_DIR:-./results/adapcc_bert_straggler}"
else
    export INJECT_TC=0
    export INJECT_SLEEP=0
    export COMP_INJECT_SLEEP=0
    export RESULTS_DIR="${RESULTS_DIR:-./results/adapcc_bert_baseline}"
fi

# Generate and distribute ip_table.txt
python3 -c "
ips = '${IPS}'.split(',')
with open('./topology/ip_table.txt', 'w') as f:
    for item in ips:
        host = item.strip().split(':')[0]
        count = int(item.strip().split(':')[1]) if ':' in item else 1
        for _ in range(count):
            f.write(host + '\n')
"
python3 -c "
import os
ips = set(item.strip().split(':')[0] for item in '${IPS}'.split(','))
work_dir = os.path.abspath('.')
for ip in ips:
    os.system(f'scp ./topology/ip_table.txt {ip}:{work_dir}/topology/ip_table.txt')
"

echo "============================================================"
echo " MASTER      : ${MASTER}  MODE: ${MODE}"
echo " MODEL       : ${MODEL_NAME}  DATASET=${DATASET}  EPOCHS=${EPOCHS}  BATCH=${BATCH_SIZE}"
echo " INJECT_TC   : ${INJECT_TC}   COMP_INJECT_SLEEP: ${COMP_INJECT_SLEEP}"
echo " RESULTS_DIR : ${RESULTS_DIR}"
echo "============================================================"
mkdir -p "${RESULTS_DIR}"

${MPI_PATH} -np 4 -H "${IPS}" \
    -mca pml ucx -x UCX_NET_DEVICES="${NET_DEVICE}" \
    -x MASTER_ADDR -x MASTER_PORT -x PATH -x LD_LIBRARY_PATH \
    -x MODEL_NAME -x DATASET -x DATA_ROOT -x EPOCHS -x BATCH_SIZE -x LR \
    -x MAX_SEQ_LENGTH -x WARMUP_RATIO -x GRAD_CLIP -x EVAL_INTERVAL \
    -x SOCKET_PORT -x ENTRY_POINT -x STRATEGY_FILE -x LOGICAL_GRAPH \
    -x PARALLEL_DEGREE -x PROFILE_FREQ \
    -x INJECT_TC -x INJECT_SLEEP -x SLEEP_TARGET_RANK \
    -x SLEEP_PROB_ON -x SLEEP_PROB_OFF -x SLEEP_CHECK_INTERVAL \
    -x SLEEP_START_AFTER -x TC_INTERFACE -x TC_BANDWIDTH_MAX \
    -x COMP_INJECT_SLEEP -x COMP_SLEEP_TARGET_RANK -x RESULTS_DIR \
    python train_bert_adapcc.py
