#!/bin/bash
#SBATCH --qos=gpu_access
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH --time=6-00:00:00
#SBATCH --mail-type=BEGIN,END,FAIL
#SBATCH --mail-user=shuhang@unc.edu

set -euo pipefail

# Runs all three sweeps (exps_capped_warmup, exps_uncapped_warmup, exps_capped_no_rmsd_warmup)
# back-to-back for a single MODEL_NAME.
#
# Required env var passed via sbatch --export:
#   MODEL_NAME : acegen-a2c | acegen-ahc | acegen-ppo | acegen-ppod | acegen-reinforce | acegen-reinvent | libinvent | genmol | invirtuogen

: "${MODEL_NAME:?MODEL_NAME is required}"

BUDGET="${BUDGET:-1000}"
SEED_START="${SEED_START:-0}"
NUM_RUNS="${NUM_RUNS:-5}"
N_WARMUP="${N_WARMUP:-25}"
WARMUP_EPOCHS="${WARMUP_EPOCHS:-5}"
WARMUP_LR="${WARMUP_LR:-1e-4}"

MOCKDOCK_DIR="/hickory/users/s/h/shuhang/devel/mockdock"
DATA_ROOT="/hickory/users/s/h/shuhang/devel/mockdock_data"
UTILS_DIR="/hickory/users/s/h/shuhang/utils"

export MPLCONFIGDIR="/tmp/mpl_${SLURM_JOB_ID:-$$}"
mkdir -p "${MPLCONFIGDIR}"
export PYTHONPATH="${MOCKDOCK_DIR}/src:${PYTHONPATH:-}"

module load autodock-gpu
if [ "${MODEL_NAME}" = "genmol" ]; then
    module load apptainer
fi

RUNNER_SCRIPT="${MOCKDOCK_DIR}/exps/${MODEL_NAME}/run.py"

SWEEPS=(
    "exps_capped_warmup|--clip-reward-upper-bound|--require-pose-rmsd"
    "exps_uncapped_warmup|--no-clip-reward-upper-bound|--require-pose-rmsd"
    "exps_capped_no_rmsd_warmup|--clip-reward-upper-bound|--no-require-pose-rmsd"
)

echo "========================================================"
echo " MOCKDOCK Back-to-Back Warm-Up Sweeps"
echo "========================================================"
echo " Model         : ${MODEL_NAME}"
echo " Budget        : ${BUDGET}"
echo " Replicates    : ${NUM_RUNS} (seeds ${SEED_START}..$((SEED_START + NUM_RUNS - 1)))"
echo " n_warmup      : ${N_WARMUP} (epochs=${WARMUP_EPOCHS}, lr=${WARMUP_LR})"
echo " Host          : $(hostname)"
echo " GPU           : $(nvidia-smi --query-gpu=name --format=csv,noheader 2>/dev/null || echo unknown)"
echo " SLURM Job ID  : ${SLURM_JOB_ID:-local}"
echo "========================================================"

cd "${MOCKDOCK_DIR}"

for SWEEP_DEF in "${SWEEPS[@]}"; do
    IFS='|' read -r SWEEP_NAME CLIP_FLAG RMSD_FLAG <<< "${SWEEP_DEF}"
    MODEL_ROOT="${DATA_ROOT}/${SWEEP_NAME}/${MODEL_NAME}"
    OUT_DIR="${MODEL_ROOT}/outputs"
    mkdir -p "${OUT_DIR}"

    echo ""
    echo "========================================================"
    echo " Starting Sweep: ${SWEEP_NAME} (${CLIP_FLAG} ${RMSD_FLAG})"
    echo " Output root   : ${MODEL_ROOT}"
    echo " Started at    : $(date)"
    echo "========================================================"

    BASE_TS="$(date +%Y%m%d_%H%M%S)"

    for RUN_IDX in $(seq 1 "${NUM_RUNS}"); do
        RUN_TAG=$(printf "r%02d" "${RUN_IDX}")
        RUN_SEED=$((SEED_START + RUN_IDX - 1))
        RUN_PARENT="${MODEL_ROOT}/run_${BASE_TS}_${RUN_TAG}"
        mkdir -p "${RUN_PARENT}"

        echo "--------------------------------------------------------"
        echo " ${SWEEP_NAME} | ${MODEL_NAME} | Replicate ${RUN_IDX}/${NUM_RUNS} | seed=${RUN_SEED} | $(date)"
        echo " Run parent: ${RUN_PARENT}"
        echo "--------------------------------------------------------"

        case "${MODEL_NAME}" in
            acegen-*)
                PYTHON_BIN="${UTILS_DIR}/acegen-open/.venv/bin/python"
                "${PYTHON_BIN}" "${RUNNER_SCRIPT}" \
                    --budget "${BUDGET}" \
                    --seed "${RUN_SEED}" \
                    --out "${OUT_DIR}" \
                    --run-dir "${RUN_PARENT}" \
                    --acegen-root "${UTILS_DIR}/acegen-open" \
                    --n-warmup "${N_WARMUP}" \
                    --warmup-epochs "${WARMUP_EPOCHS}" \
                    --warmup-lr "${WARMUP_LR}" \
                    ${CLIP_FLAG} \
                    ${RMSD_FLAG}
                ;;
            libinvent)
                export PATH="${UTILS_DIR}/REINVENT4/.venv_r4/bin:${PATH}"
                PYTHON_BIN="${UTILS_DIR}/REINVENT4/.venv_r4/bin/python"
                "${PYTHON_BIN}" "${RUNNER_SCRIPT}" \
                    --budget "${BUDGET}" \
                    --seed "${RUN_SEED}" \
                    --out "${OUT_DIR}" \
                    --run-dir "${RUN_PARENT}" \
                    --prior-file "${UTILS_DIR}/REINVENT4/priors/libinvent.prior" \
                    --n-warmup "${N_WARMUP}" \
                    --warmup-epochs "${WARMUP_EPOCHS}" \
                    --warmup-lr "${WARMUP_LR}" \
                    ${CLIP_FLAG} \
                    ${RMSD_FLAG}
                ;;
            genmol)
                PYTHON_BIN="${MOCKDOCK_DIR}/.venv/bin/python"
                "${PYTHON_BIN}" "${RUNNER_SCRIPT}" \
                    --budget "${BUDGET}" \
                    --seed "${RUN_SEED}" \
                    --out "${OUT_DIR}" \
                    --run-dir "${RUN_PARENT}" \
                    --model-path "${UTILS_DIR}/genmol/model_v2.ckpt" \
                    --container-image "${UTILS_DIR}/genmol/genmol.sif" \
                    --genmol-dir "${UTILS_DIR}/genmol" \
                    --workdir "${MOCKDOCK_DIR}" \
                    --batch-size 64 \
                    --n-warmup "${N_WARMUP}" \
                    ${CLIP_FLAG} \
                    ${RMSD_FLAG}
                ;;
            invirtuogen)
                PYTHON_BIN="${MOCKDOCK_DIR}/.venv/bin/python"
                "${PYTHON_BIN}" "${RUNNER_SCRIPT}" \
                    --budget "${BUDGET}" \
                    --seed "${RUN_SEED}" \
                    --out "${OUT_DIR}" \
                    --run-dir "${RUN_PARENT}" \
                    --ckpt "${UTILS_DIR}/invirtuogen/checkpoints/invirtuo_gen_big.ckpt" \
                    --invgen-python "${UTILS_DIR}/invirtuogen/.venv/bin/python" \
                    --invgen-dir "${UTILS_DIR}/invirtuogen" \
                    --batch-size 64 \
                    --n-warmup "${N_WARMUP}" \
                    ${CLIP_FLAG} \
                    ${RMSD_FLAG}
                ;;
            *)
                echo "Unknown MODEL_NAME: ${MODEL_NAME}" >&2
                exit 1
                ;;
        esac
    done

    echo "Finished Sweep ${SWEEP_NAME} for ${MODEL_NAME} at $(date)"
done

echo "========================================================"
echo " All 3 sweeps completed for ${MODEL_NAME} at $(date)"
echo "========================================================"
