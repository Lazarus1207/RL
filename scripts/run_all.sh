#!/usr/bin/env bash
# One-click end-to-end run of the whole pipeline.
#
# The script does the four stages in the right order and stops at the first
# failure, so it is safe to run on a fresh machine:
#
#   1. build the dataset (and self-verify every reference)
#   2. the SFT stage, producing the merged SFT-base
#   3. the GRPO stage
#   4. the evaluation on the frozen test set
#
# The checkpoint relationship of section 3.3 is respected: the GRPO stage
# starts from the *merged* SFT-base, and that same directory is the frozen
# KL reference.
#
# Usage:
#   bash scripts/run_all.sh                 # the defaults
#   SEED=13 INSTANCES=50 bash scripts/run_all.sh
#
# On a machine with several GPUs, the policy update runs on DEVICE and the
# sampler may use a separate set of cards:
#   DEVICE=cuda:0 VLLM_TENSOR_PARALLEL=4 bash scripts/run_all.sh
#
# On a machine without a GPU, add DRY=1: the pipeline runs with the
# deterministic echo generator, so the scheduling, the verification, the
# reward and the accounting are all exercised.

set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

SEED="${SEED:-13}"
INSTANCES="${INSTANCES:-200}"
BASE_MODEL="${BASE_MODEL:-Qwen/Qwen2.5-7B-Instruct}"
DATA="${DATA:-data/dataset}"
RUNS="${RUNS:-runs}"
EXPORT_DIR="${EXPORT_DIR:-exports}"
DRY="${DRY:-0}"
MAX_STEPS="${MAX_STEPS:-600}"
NUM_GENERATIONS="${NUM_GENERATIONS:-4}"
BATCH_SIZE="${BATCH_SIZE:-6}"

# Which GPU runs the policy update.  The training path is single-GPU by
# design; the sampler may use several other GPUs.
DEVICE="${DEVICE:-cuda:0}"
VLLM_TENSOR_PARALLEL="${VLLM_TENSOR_PARALLEL:-0}"
VLLM_GPU_MEMORY="${VLLM_GPU_MEMORY:-0}"

if [ "$VLLM_TENSOR_PARALLEL" != "0" ]; then
    SAMPLER_EXTRA="--vllm-tensor-parallel $VLLM_TENSOR_PARALLEL --vllm-gpu-memory $VLLM_GPU_MEMORY"
else
    SAMPLER_EXTRA=""
fi

if [ "$DRY" = "1" ]; then
    GENERATOR="echo"
    EXTRA="--dry-run"
    EVAL_GENERATOR="echo"
    echo "### DRY RUN: the model forward is replaced by the deterministic generator"
else
    GENERATOR="${GENERATOR:-vllm}"
    EXTRA=""
    EVAL_GENERATOR="hf"
fi

echo "=============================================================="
echo " 1/4  build the dataset"
echo "=============================================================="
python -m scripts.build_data \
    --output "$DATA" \
    --instances "$INSTANCES" \
    --seed "$SEED"

echo
echo "=============================================================="
echo " 2/4  the SFT stage"
echo "=============================================================="
python -m scripts.train_sft \
    --data "$DATA" \
    --split train \
    --base-model "$BASE_MODEL" \
    --output "$RUNS/sft" \
    --merge-output "$RUNS/sft_base" \
    --seed "$SEED"

echo
echo "=============================================================="
echo " 3/4  the GRPO stage"
echo "=============================================================="
python -m scripts.train_grpo \
    --data "$DATA" \
    --split train \
    --model "$RUNS/sft_base" \
    --output "$RUNS/grpo" \
    --num-generations "$NUM_GENERATIONS" \
    --batch-size "$BATCH_SIZE" \
    --max-steps "$MAX_STEPS" \
    --quotas LP=2,ODE=2,PDE=2 \
    --loss-type dr_grpo \
    --generator "$GENERATOR" \
    --seed "$SEED" \
    --device "$DEVICE" \
    $SAMPLER_EXTRA \
    $EXTRA

echo
echo "=============================================================="
echo " 4/4  the evaluation on the frozen test set"
echo "=============================================================="
# Both models are evaluated: the SFT-base is the starting point, so the
# difference between the two is what the RL stage actually bought.
python -m scripts.evaluate \
    --model "$RUNS/sft_base" \
    --data "$DATA" \
    --split test \
    --output "$RUNS/eval" \
    --run-name "sft-base-seed$SEED" \
    --num-samples 1 \
    --temperature 0.0 \
    --generator "$EVAL_GENERATOR" \
    --seed "$SEED"

# The GRPO checkpoint is a LoRA adapter; it is loaded on top of the SFT-base
# it was trained from.
python -m scripts.evaluate \
    --model "$RUNS/sft_base" \
    --adapter "$RUNS/grpo" \
    --data "$DATA" \
    --split test \
    --output "$RUNS/eval" \
    --run-name "grpo-seed$SEED" \
    --num-samples 1 \
    --temperature 0.0 \
    --generator "$EVAL_GENERATOR" \
    --seed "$SEED"

echo
echo "--- the exports ---"
python -m scripts.export \
    --data "$DATA" \
    --split dev \
    --output "$EXPORT_DIR"

echo
echo "=============================================================="
echo " done."
echo "   dataset : $DATA"
echo "   sft     : $RUNS/sft"
echo "   sft-base: $RUNS/sft_base   <- the GRPO start point and the KL reference"
echo "   grpo    : $RUNS/grpo"
echo "   eval    : $RUNS/eval"
echo "   exports : $EXPORT_DIR"
echo "=============================================================="
