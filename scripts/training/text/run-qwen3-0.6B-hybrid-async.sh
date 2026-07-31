#!/bin/bash

# Copyright (c) 2026 Relax Authors. All Rights Reserved.
#
# Qwen3-0.6B Hybrid-async GRPO development recipe on 2, 3, or 4 GPUs.
#
# GPU layouts:
#   HYBRID_NUM_GPUS=2: actor=1 GPU, rollout=1 GPU (minimum smoke/profile layout)
#   HYBRID_NUM_GPUS=3: actor=2 GPUs, rollout=1 GPU (default; minimum practical profile)
#   HYBRID_NUM_GPUS=4: actor=2 GPUs, rollout=2 GPUs (symmetric primary benchmark)
#
# The actor and rollout always use separate placement groups. This script is
# intended for Task 22 smoke tests and profiling; it does not replace the
# official Qwen3-4B benchmark unless the task Issue explicitly approves it.
#
# Usage:
#   HYBRID_NUM_GPUS=2 bash scripts/training/text/run-qwen3-0.6B-hybrid-async.sh
#   HYBRID_NUM_GPUS=3 bash scripts/training/text/run-qwen3-0.6B-hybrid-async.sh
#   HYBRID_NUM_GPUS=4 bash scripts/training/text/run-qwen3-0.6B-hybrid-async.sh
#
# Optional path overrides:
#   MODEL_DIR=/path/containing/Qwen3-0.6B
#   DATA_DIR=/path/containing/dapo-math-17k-and-aime-2024

set -ex
set -o pipefail

now=$(date "+%Y%m%d-%H%M%S")
echo "Current time: ${now}"

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" &>/dev/null && pwd)"
WORKSPACE_ROOT="$(cd -- "${SCRIPT_DIR}/../../../.." &>/dev/null && pwd)"

HYBRID_NUM_GPUS="${HYBRID_NUM_GPUS:-${NUM_GPUS:-3}}"
case "${HYBRID_NUM_GPUS}" in
    2)
        ACTOR_GPUS=1
        ROLLOUT_GPUS=1
        ;;
    3)
        ACTOR_GPUS=2
        ROLLOUT_GPUS=1
        ;;
    4)
        ACTOR_GPUS=2
        ROLLOUT_GPUS=2
        ;;
    *)
        echo "ERROR: HYBRID_NUM_GPUS must be 2, 3, or 4, got ${HYBRID_NUM_GPUS}." >&2
        exit 2
        ;;
esac
export NUM_GPUS="${HYBRID_NUM_GPUS}"

MODEL_DIR="${MODEL_DIR:-${WORKSPACE_ROOT}/model}"
DATA_DIR="${DATA_DIR:-${WORKSPACE_ROOT}/data}"
MODEL_PATH="${MODEL_DIR}/Qwen3-0.6B"
PROMPT_SET="${DATA_DIR}/dapo-math-17k/dapo-math-17k.jsonl"
EVAL_PROMPT_SET="${DATA_DIR}/aime-2024/aime-2024.jsonl"

test -f "${MODEL_PATH}/config.json" || {
    echo "ERROR: model not found at ${MODEL_PATH}." >&2
    exit 2
}
test -f "${PROMPT_SET}" || {
    echo "ERROR: DAPO-Math-17K data not found at ${PROMPT_SET}." >&2
    exit 2
}
test -f "${EVAL_PROMPT_SET}" || {
    echo "ERROR: AIME-2024 data not found at ${EVAL_PROMPT_SET}." >&2
    exit 2
}

# Auto-source the local environment only when no external Ray/Slurm entrypoint
# has prepared the runtime.
if [ -z "${RELAX_ENTRYPOINT_MODE:-}" ]; then
    source "${SCRIPT_DIR}/../../entrypoint/local.sh"
fi
source "${MODEL_CONFIG_DIR}/qwen3-0.6B.sh"

PROJECT_NAME="${PROJECT_NAME:=Relax/dev/task-22-hybrid-async-dapo}"
NUM_ROLLOUT="${NUM_ROLLOUT:-200}"
ROLLOUT_BATCH_SIZE="${ROLLOUT_BATCH_SIZE:-8}"
N_SAMPLES_PER_PROMPT="${N_SAMPLES_PER_PROMPT:-8}"
GLOBAL_BATCH_SIZE="${GLOBAL_BATCH_SIZE:-64}"
MAX_STALENESS="${MAX_STALENESS:-2}"

ROLLOUT_SAMPLES_PER_STEP=$((ROLLOUT_BATCH_SIZE * N_SAMPLES_PER_PROMPT))
if (( ROLLOUT_SAMPLES_PER_STEP != GLOBAL_BATCH_SIZE )); then
    echo "ERROR: ROLLOUT_BATCH_SIZE*N_SAMPLES_PER_PROMPT must equal GLOBAL_BATCH_SIZE." >&2
    echo "       got ${ROLLOUT_SAMPLES_PER_STEP} != ${GLOBAL_BATCH_SIZE}." >&2
    exit 2
fi
if (( GLOBAL_BATCH_SIZE % ACTOR_GPUS != 0 )); then
    echo "ERROR: GLOBAL_BATCH_SIZE must be divisible by ACTOR_GPUS." >&2
    exit 2
fi

RESOURCE_JSON="{\"actor\": [1, ${ACTOR_GPUS}], \"rollout\": [1, ${ROLLOUT_GPUS}]}"
echo "Hybrid layout: total=${HYBRID_NUM_GPUS}, actor=${ACTOR_GPUS}, rollout=${ROLLOUT_GPUS}"
echo "Ray resources: ${RESOURCE_JSON}"
echo "Workload: rollout_samples=${ROLLOUT_SAMPLES_PER_STEP}, global_batch=${GLOBAL_BATCH_SIZE}"

CKPT_ARGS=(
    --hf-checkpoint "${MODEL_PATH}"
    --ref-load "${MODEL_PATH}"
    --megatron-to-hf-mode bridge
    --warm-hf-checkpoint-page-cache
)
if [ -n "${SAVE_DIR:-}" ]; then
    CKPT_ARGS+=(
        --save "${SAVE_DIR}"
        --save-interval "${SAVE_INTERVAL:-100}"
    )
fi

ROLLOUT_ARGS=(
    --prompt-data "${PROMPT_SET}"
    --input-key prompt
    --label-key label
    --apply-chat-template
    --rollout-shuffle
    --rm-type dapo
    --reward-key score
    --num-rollout "${NUM_ROLLOUT}"
    --rollout-batch-size "${ROLLOUT_BATCH_SIZE}"
    --n-samples-per-prompt "${N_SAMPLES_PER_PROMPT}"
    --rollout-max-response-len "${ROLLOUT_MAX_RESPONSE_LEN:-8192}"
    --rollout-temperature "${ROLLOUT_TEMPERATURE:-1}"
    --global-batch-size "${GLOBAL_BATCH_SIZE}"
    --balance-data
    --use-fault-tolerance
)

REWARD_ARGS=(
    --reward-max-concurrency "${REWARD_MAX_CONCURRENCY:-64}"
    --reward-num-workers "${REWARD_NUM_WORKERS:-16}"
)

EVAL_ARGS=(
    --skip-eval-before-train
    --log-passrate
    --eval-interval "${EVAL_INTERVAL:-20}"
    --eval-prompt-data aime "${EVAL_PROMPT_SET}"
    --n-samples-per-eval-prompt "${N_SAMPLES_PER_EVAL_PROMPT:-8}"
    --eval-max-response-len "${EVAL_MAX_RESPONSE_LEN:-16384}"
    --eval-top-p "${EVAL_TOP_P:-0.7}"
)

PERF_ARGS=(
    --tensor-model-parallel-size 1
    --pipeline-model-parallel-size 1
    --context-parallel-size 1
    --expert-model-parallel-size 1
    --expert-tensor-parallel-size 1
    --calculate-per-token-loss
    --use-dynamic-batch-size
    --max-tokens-per-gpu "${MAX_TOKENS_PER_GPU:-9216}"
    --log-probs-max-tokens-per-gpu "${LOGPROBS_MAX_TOKENS_PER_GPU:-9216}"
)

GRPO_ARGS=(
    --advantage-estimator grpo
    --use-kl-loss
    --kl-loss-coef 0.00
    --kl-loss-type low_var_kl
    --entropy-coef 0.00
    --eps-clip 0.2
    --eps-clip-high 0.28
    --use-tis
)

OPTIMIZER_ARGS=(
    --optimizer adam
    --lr "${LR:-1e-6}"
    --lr-decay-style constant
    --weight-decay 0.1
    --adam-beta1 0.9
    --adam-beta2 0.98
)

SGLANG_ARGS=(
    --rollout-num-gpus-per-engine 1
    --sglang-mem-fraction-static "${SGLANG_MEM_FRACTION_STATIC:-0.8}"
)

LOG_DIR="${LOG_DIR:-log}"
TIMELINE_DUMP_DIR="${TIMELINE_DUMP_DIR:-${LOG_DIR}/timeline-qwen3-0.6b-hybrid-${HYBRID_NUM_GPUS}gpu-${now}}"
WANDB_ARGS=(
    --use-tensorboard
    --use-metrics-service
    --timeline-dump-dir "${TIMELINE_DUMP_DIR}"
    --timeline-max-dumps "${TIMELINE_MAX_DUMPS:-20}"
    --tb-project-name "${PROJECT_NAME}"
    --tb-experiment-name "${EXPERIMENT_NAME:-qwen3-0.6b-DAPO-GRPO-hybrid-${HYBRID_NUM_GPUS}gpu-${now}}"
)
if [ "${USE_CLEARML:-0}" = "1" ]; then
    WANDB_ARGS+=(--use-clearml)
fi

MISC_ARGS=(
    --attention-dropout 0.0
    --hidden-dropout 0.0
    --accumulate-allreduce-grads-in-fp32
    --attention-softmax-in-fp32
    --attention-backend flash
)

set +x
if [ -z "${RUNTIME_ENV_JSON:-}" ]; then
    RUNTIME_ENV_JSON='{}'
fi
if ! printf '%s' "${RUNTIME_ENV_JSON}" | python3 -c 'import json, sys; json.load(sys.stdin)' 2>/dev/null; then
    echo "ERROR: RUNTIME_ENV_JSON must contain valid JSON." >&2
    exit 2
fi

mkdir -p "${LOG_DIR}" "${TIMELINE_DUMP_DIR}"
TRAIN_COMMAND=(
    python3 -m relax.entrypoints.train
    --resource "${RESOURCE_JSON}"
    --max-staleness "${MAX_STALENESS}"
    --num-data-storage-units "${NUM_DATA_STORAGE_UNITS:-1}"
    --num-iters-per-train-update 1
    --hybrid
    --use-health-check
    "${MODEL_ARGS[@]}"
    "${CKPT_ARGS[@]}"
    "${ROLLOUT_ARGS[@]}"
    "${REWARD_ARGS[@]}"
    "${OPTIMIZER_ARGS[@]}"
    "${GRPO_ARGS[@]}"
    "${WANDB_ARGS[@]}"
    "${PERF_ARGS[@]}"
    "${EVAL_ARGS[@]}"
    "${SGLANG_ARGS[@]}"
    "${MISC_ARGS[@]}"
)

if [ "${RELAX_DIRECT_LAUNCH:-0}" = "1" ]; then
    echo "Launch mode: direct Ray driver (${RAY_ADDRESS:?RAY_ADDRESS is required})"
    "${TRAIN_COMMAND[@]}" 2>&1 | tee \
        "${LOG_DIR}/qwen3-0.6b-DAPO-GRPO-hybrid-${HYBRID_NUM_GPUS}gpu-${now}.log"
else
    ray job submit ${RAY_NO_WAIT:+--no-wait} --address="${RAY_ADDRESS:-http://127.0.0.1:8265}" \
        ${WORKING_DIR:+--working-dir "${WORKING_DIR}"} \
        --runtime-env-json="${RUNTIME_ENV_JSON}" \
        -- "${TRAIN_COMMAND[@]}" 2>&1 | tee \
        "${LOG_DIR}/qwen3-0.6b-DAPO-GRPO-hybrid-${HYBRID_NUM_GPUS}gpu-${now}.log"
fi
