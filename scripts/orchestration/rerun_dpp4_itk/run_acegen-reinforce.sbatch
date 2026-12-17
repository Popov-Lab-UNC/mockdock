#!/bin/bash
#SBATCH --job-name=md_reinforce
#SBATCH --partition=l40-gpu,a100-gpu
#SBATCH --qos=gpu_access
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=2
#SBATCH --mem=16G
#SBATCH --time=24:00:00
#SBATCH --output=/hickory/users/s/h/shuhang/devel/mockdock/logs/rerun_dpp4_itk/acegen-reinforce_%j.log
#SBATCH --error=/hickory/users/s/h/shuhang/devel/mockdock/logs/rerun_dpp4_itk/acegen-reinforce_%j.err
#SBATCH --mail-type=END,FAIL
#SBATCH --mail-user=shuhang@unc.edu

set -euo pipefail

export MPLCONFIGDIR="/tmp/mpl_${SLURM_JOB_ID:-$$}"
mkdir -p "${MPLCONFIGDIR}"

module load autodock-gpu
module load autogrid

source /hickory/users/s/h/shuhang/utils/acegen-open/.venv/bin/activate
export PATH="/hickory/users/s/h/shuhang/utils/acegen-open/.venv/bin:$PATH"

SCRIPT_DIR=/hickory/users/s/h/shuhang/devel/mockdock/exps/acegen-reinforce
ACEGEN_ROOT=/hickory/users/s/h/shuhang/utils/acegen-open
STAGE_ROOT="${SCRIPT_DIR}/rerun_dpp4_itk"

BUDGET=1000
SEED=0
N_WARMUP=25
NUM_RUNS=5

cd "${SCRIPT_DIR}"

SUITES=("capped" "uncapped" "capped_no_rmsd")
BASE_TS="$(date +%Y%m%d_%H%M%S)"

for SUITE in "${SUITES[@]}"; do
    case "${SUITE}" in
        capped)
            CLIP_FLAG="--clip-reward-upper-bound"
            RMSD_FLAG="--require-pose-rmsd"
            ;;
        uncapped)
            CLIP_FLAG="--no-clip-reward-upper-bound"
            RMSD_FLAG="--require-pose-rmsd"
            ;;
        capped_no_rmsd)
            CLIP_FLAG="--clip-reward-upper-bound"
            RMSD_FLAG="--no-require-pose-rmsd"
            ;;
    esac

    OUT_DIR="${STAGE_ROOT}/${SUITE}/outputs"
    mkdir -p "${OUT_DIR}"

    echo "========================================================"
    echo " Model: acegen-reinforce | Suite: ${SUITE} | $(date)"
    echo "========================================================"

    for RUN_IDX in $(seq 1 "${NUM_RUNS}"); do
        RUN_TAG=$(printf "r%02d" "${RUN_IDX}")
        RUN_SEED=$((SEED + RUN_IDX - 1))
        RUN_PARENT="${STAGE_ROOT}/${SUITE}/run_${BASE_TS}_${RUN_TAG}"
        mkdir -p "${RUN_PARENT}"

        echo "──────────────────────────────────────────────────────"
        echo " Suite: ${SUITE} | Run: ${RUN_IDX}/${NUM_RUNS} | Seed: ${RUN_SEED}"
        echo " Run parent: ${RUN_PARENT}"
        echo " $(date)"
        echo "──────────────────────────────────────────────────────"

        python -u run.py \
            --benchmark DPP4 \
            --benchmark ITK \
            --budget "${BUDGET}" \
            --seed "${RUN_SEED}" \
            --out "${OUT_DIR}" \
            --acegen-root "${ACEGEN_ROOT}" \
            --n-warmup "${N_WARMUP}" \
            ${CLIP_FLAG} \
            ${RMSD_FLAG} \
            --run-dir "${RUN_PARENT}" 

        echo ""
    done
done

echo "========================================================"
echo " All 3 suites (capped, uncapped, capped_no_rmsd) complete for acegen-reinforce!"
echo "========================================================"
