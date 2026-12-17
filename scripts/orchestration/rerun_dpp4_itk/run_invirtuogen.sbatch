#!/bin/bash
#SBATCH --job-name=md_invgen
#SBATCH --partition=l40-gpu,a100-gpu
#SBATCH --qos=gpu_access
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH --time=2-00:00:00
#SBATCH --output=/hickory/users/s/h/shuhang/devel/mockdock/logs/rerun_dpp4_itk/invirtuogen_%j.log
#SBATCH --error=/hickory/users/s/h/shuhang/devel/mockdock/logs/rerun_dpp4_itk/invirtuogen_%j.err
#SBATCH --mail-type=END,FAIL
#SBATCH --mail-user=shuhang@unc.edu

set -euo pipefail

export MPLCONFIGDIR="/tmp/mpl_${SLURM_JOB_ID:-$$}"
mkdir -p "${MPLCONFIGDIR}"

module load autodock-gpu

WORKDIR=/hickory/users/s/h/shuhang/devel/mockdock
INVGEN_DIR=/hickory/users/s/h/shuhang/utils/invirtuogen
INVGEN_PYTHON="$INVGEN_DIR/.venv/bin/python"
SCRIPT_DIR="$WORKDIR/exps/invirtuogen"
CKPT="$INVGEN_DIR/checkpoints/invirtuo_gen_big.ckpt"
STAGE_ROOT="${SCRIPT_DIR}/rerun_dpp4_itk"

BUDGET=1000
SEED=0
NUM_RUNS=5

source /hickory/users/s/h/shuhang/devel/mockdock/.venv/bin/activate
cd "$WORKDIR"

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
    echo " Model: invirtuogen | Suite: ${SUITE} | $(date)"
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

        python -u "$SCRIPT_DIR/run.py" \
            --benchmark DPP4 \
            --benchmark ITK \
            --budget "${BUDGET}" \
            --seed "${RUN_SEED}" \
            --out "${OUT_DIR}" \
            --run-dir "${RUN_PARENT}" \
            ${CLIP_FLAG} \
            ${RMSD_FLAG} \
            --batch-size 64 \
            --ckpt "${CKPT}" \
            --invgen-python "${INVGEN_PYTHON}" \
            --invgen-dir "${INVGEN_DIR}" 

        echo ""
    done
done

echo "========================================================"
echo " All 3 suites (capped, uncapped, capped_no_rmsd) complete for invirtuogen!"
echo "========================================================"
