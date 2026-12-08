#!/usr/bin/env bash
# A fast smoke test: only the GRPO stage, with the smallest settings that
# still exercise the whole path (rollout -> verify -> reward -> update).
#
# It deliberately does NOT use scripts/run_all.sh, because that script also
# runs the SFT stage and the two evaluations, which takes far longer than a
# smoke test may take.
#
# Usage:
#   bash scripts/smoke_fast.sh
#
# Environment:
#   BASE_MODEL   the model to start from            (default: Qwen/Qwen2.5-1.5B-Instruct)
#   STEPS        how many rollout steps              (default: 2)
#   MAX_TOKENS   the generation length               (default: 512)
#   DEVICE       which GPU to use                    (default: cuda:0)

set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

BASE_MODEL="${BASE_MODEL:-Qwen/Qwen2.5-1.5B-Instruct}"
STEPS="${STEPS:-2}"
MAX_TOKENS="${MAX_TOKENS:-512}"
DEVICE="${DEVICE:-cuda:0}"
DATA="${DATA:-data/dataset}"
SFT_BASE="${SFT_BASE:-runs/sft_base}"

echo "=============================================================="
echo " fast smoke: $STEPS steps, max_new_tokens=$MAX_TOKENS"
echo "=============================================================="

if [ ! -d "$SFT_BASE" ]; then
    echo "The SFT-base is missing. Run the SFT stage first:"
    echo "  python -m scripts.train_sft --data $DATA --split train \\"
    echo "      --base-model $BASE_MODEL --output runs/sft \\"
    echo "      --merge-output $SFT_BASE --seed 13 --device $DEVICE"
    exit 1
fi

echo
echo "--- the config of the checkpoint ---"
python - "$SFT_BASE" <<'PY'
import json
import os
import sys

path = sys.argv[1]
with open(os.path.join(path, "config.json"), "r", encoding="utf-8") as handle:
    config = json.load(handle)
print("architectures :", config.get("architectures"))
print("hidden_size   :", config.get("hidden_size"))
print("dtype         :", config.get("dtype") or config.get("torch_dtype"))
index = os.path.join(path, "model.safetensors.index.json")
if os.path.exists(index):
    with open(index, "r", encoding="utf-8") as handle:
        shards = sorted(set(json.load(handle)["weight_map"].values()))
    total = sum(os.path.getsize(os.path.join(path, s)) for s in shards)
    print(f"shards        : {len(shards)} ({total / 1e9:.2f} GB)")
PY

echo
echo "--- the GRPO stage ---"
python -m scripts.train_grpo \
    --data "$DATA" \
    --split train \
    --model "$SFT_BASE" \
    --output runs/smoke_grpo \
    --num-generations 4 \
    --batch-size 2 \
    --quotas LP=1,ODE=1,PDE=0 \
    --max-steps "$STEPS" \
    --max-new-tokens "$MAX_TOKENS" \
    --loss-type dr_grpo \
    --generator hf \
    --seed 13 \
    --device "$DEVICE"

echo
echo "--- the log ---"
python - <<'PY'
import json
import os

path = os.path.join("runs", "smoke_grpo", "train_log.json")
if not os.path.exists(path):
    print("no train_log.json was written")
    raise SystemExit(0)
with open(path, "r", encoding="utf-8") as handle:
    log = json.load(handle)
rows = log.get("step_records") or log.get("history") or []
print(f"steps         : {len(rows)}")
for row in rows:
    print(
        "  step {step}: reward={reward} accepted={accepted} "
        "quarantined={quarantined} seconds={seconds}".format(
            step=row.get("step"),
            reward=row.get("mean_reward"),
            accepted=row.get("accepted_groups"),
            quarantined=row.get("quarantined_groups"),
            seconds=row.get("wall_time_seconds"),
        )
    )
PY

echo
echo "=============================================================="
echo " smoke done."
echo "=============================================================="
