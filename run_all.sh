#!/bin/bash
# =============================================================================
# run_all.sh  --  Run all AdapCC experiments sequentially
#
# Runs 4 experiments using the original AdapCC communicator.so backend:
#   1. AdapCC CIFAR-10  baseline  (no straggler)
#   2. AdapCC CIFAR-10  straggler (tc + comp sleep)
#   3. AdapCC BERT/SQuAD baseline  (no straggler)
#   4. AdapCC BERT/SQuAD straggler (tc + comp sleep)
#
# Required:
#   MASTER    -- IP of world rank 0
#   MPI_PATH  -- path to mpirun binary
#   IPS       -- mpirun hostfile: ip1:1,ip2:1,ip3:1,ip4:1
# =============================================================================
set -euo pipefail

export MASTER="${MASTER:?ERROR: MASTER is required}"
export MPI_PATH="${MPI_PATH:-/home/xyzhao/openmpi/bin/mpirun}"
export IPS="${IPS:-${MASTER}:4}"
export NET_DEVICE="${NET_DEVICE:-mlx5_0:1}"

echo "============================================================"
echo " run_all.sh — AdapCC experiments"
echo " MASTER  : ${MASTER}"
echo " IPS     : ${IPS}"
echo "============================================================"

# ── 1. CIFAR-10 baseline ─────────────────────────────────────────────────────
echo ""
echo ">>> [1/4] AdapCC CIFAR-10 — BASELINE"
MODE=baseline \
MODEL_NAME=resnet101 \
DATASET=cifar10 \
EPOCHS=100 \
BATCH_SIZE=256 \
LR=0.05 \
RESULTS_DIR=./results/adapcc_cifar10_baseline \
bash launch_adapcc_cifar10.sh

# ── 2. CIFAR-10 straggler ────────────────────────────────────────────────────
echo ""
echo ">>> [2/4] AdapCC CIFAR-10 — STRAGGLER (tc + comp sleep)"
MODE=straggler \
MODEL_NAME=resnet101 \
DATASET=cifar10 \
EPOCHS=100 \
BATCH_SIZE=256 \
LR=0.05 \
INJECT_TC=1 \
COMP_INJECT_SLEEP=1 \
RESULTS_DIR=./results/adapcc_cifar10_straggler \
bash launch_adapcc_cifar10.sh

# ── 3. BERT/SQuAD baseline ───────────────────────────────────────────────────
echo ""
echo ">>> [3/4] AdapCC BERT/SQuAD 1.1 — BASELINE"
MODE=baseline \
MODEL_NAME=bert-base-uncased \
DATASET=squad \
EPOCHS=2 \
BATCH_SIZE=64 \
LR=2e-5 \
RESULTS_DIR=./results/adapcc_bert_baseline \
bash launch_adapcc_bert.sh

# ── 4. BERT/SQuAD straggler ──────────────────────────────────────────────────
echo ""
echo ">>> [4/4] AdapCC BERT/SQuAD 1.1 — STRAGGLER (tc + comp sleep)"
MODE=straggler \
MODEL_NAME=bert-base-uncased \
DATASET=squad \
EPOCHS=2 \
BATCH_SIZE=64 \
LR=2e-5 \
INJECT_TC=1 \
COMP_INJECT_SLEEP=1 \
RESULTS_DIR=./results/adapcc_bert_straggler \
bash launch_adapcc_bert.sh

echo ""
echo "============================================================"
echo " All AdapCC experiments complete."
echo " Results:"
echo "   ./results/adapcc_cifar10_baseline/adapcc_metrics.json"
echo "   ./results/adapcc_cifar10_straggler/adapcc_metrics.json"
echo "   ./results/adapcc_bert_baseline/adapcc_bert_metrics.json"
echo "   ./results/adapcc_bert_straggler/adapcc_bert_metrics.json"
echo "============================================================"
