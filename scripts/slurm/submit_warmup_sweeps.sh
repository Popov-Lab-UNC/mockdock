#!/bin/bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SBATCH_SCRIPT="${SCRIPT_DIR}/run_model_sweep.sbatch"
DATA_ROOT="/hickory/users/s/h/shuhang/devel/mockdock_data"
LOG_DIR="${DATA_ROOT}/logs_warmup_sweeps"
mkdir -p "${LOG_DIR}"

MODELS=(
    "acegen-a2c"
    "acegen-ahc"
    "acegen-ppo"
    "acegen-ppod"
    "acegen-reinforce"
    "acegen-reinvent"
    "libinvent"
    "genmol"
    "invirtuogen"
)

echo "=== Submitting 9 back-to-back model sweep jobs ==="
for MODEL in "${MODELS[@]}"; do
    case "${MODEL}" in
        genmol)
            PARTITION="volta-gpu,l40-gpu,a100-gpu"
            ;;
        *)
            PARTITION="l40-gpu,a100-gpu"
            ;;
    esac

    JOB_NAME="md_all_${MODEL}"
    echo "Submitting ${MODEL} on --partition=${PARTITION}"
    sbatch \
        --job-name="${JOB_NAME}" \
        --partition="${PARTITION}" \
        --output="${LOG_DIR}/${MODEL}_%j.log" \
        --error="${LOG_DIR}/${MODEL}_%j.err" \
        --export="ALL,MODEL_NAME=${MODEL}" \
        "${SBATCH_SCRIPT}"
done
