#!/bin/bash
#SBATCH --job-name=md_libinv
#SBATCH --partition=l40-gpu,a100-gpu
#SBATCH --qos=gpu_access
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=2
#SBATCH --mem=16G
#SBATCH --time=2-00:00:00
#SBATCH --output=/hickory/users/s/h/shuhang/devel/mockdock/logs/rerun_dpp4_itk/libinvent_%j.log
#SBATCH --error=/hickory/users/s/h/shuhang/devel/mockdock/logs/rerun_dpp4_itk/libinvent_%j.err
#SBATCH --mail-type=END,FAIL
#SBATCH --mail-user=shuhang@unc.edu

set -euo pipefail

export MPLCONFIGDIR="/tmp/mpl_${SLURM_JOB_ID:-$$}"
mkdir -p "${MPLCONFIGDIR}"

module load autodock-gpu
module load autogrid

source /hickory/users/s/h/shuhang/utils/REINVENT4/.venv/bin/activate
export PATH="/hickory/users/s/h/shuhang/utils/REINVENT4/.venv/bin:$PATH"

SCRIPT_DIR=/hickory/users/s/h/shuhang/devel/mockdock/exps/libinvent
STAGE_ROOT="${SCRIPT_DIR}/rerun_dpp4_itk"
LIBINVENT_PRIOR=/hickory/users/s/h/shuhang/utils/REINVENT4/priors/libinvent.prior

BUDGET=1000
SEED=1
N_WARMUP=25
NUM_RUNS=5
DEVICE="cuda:0"
DOCKING_BACKEND="auto"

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
    echo " Model: libinvent | Suite: ${SUITE} | $(date)"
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
            --run-dir "${RUN_PARENT}" \
            --prior-file "${LIBINVENT_PRIOR}" \
            --n-warmup "${N_WARMUP}" \
            --device "${DEVICE}" \
            --docking-backend "${DOCKING_BACKEND}" \
            ${CLIP_FLAG} \
            ${RMSD_FLAG} 

        echo ""
    done
done

echo "========================================================"
echo " All 3 suites (capped, uncapped, capped_no_rmsd) complete for libinvent!"
echo "========================================================"
