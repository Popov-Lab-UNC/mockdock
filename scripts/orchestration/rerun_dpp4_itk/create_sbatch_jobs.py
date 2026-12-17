#!/usr/bin/env python3
"""Generate 9 consolidated Slurm sbatch scripts (1 per model) for DPP4 & ITK re-runs."""

from pathlib import Path

MOCKDOCK_DIR = Path("/hickory/users/s/h/shuhang/devel/mockdock")
SBATCH_DIR = Path(__file__).resolve().parent
LOG_DIR = MOCKDOCK_DIR / "logs" / "rerun_dpp4_itk"
LOG_DIR.mkdir(parents=True, exist_ok=True)

ACEGEN_MODELS = [
    "acegen-a2c",
    "acegen-ahc",
    "acegen-ppo",
    "acegen-ppod",
    "acegen-reinforce",
    "acegen-reinvent",
]

HEADER_TEMPLATE = """#!/bin/bash
#SBATCH --job-name=md_{job_tag}
#SBATCH --partition={partition}
#SBATCH --qos=gpu_access
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task={cpus}
#SBATCH --mem={mem}
#SBATCH --time={time}
#SBATCH --output={log_dir}/{model}_%j.log
#SBATCH --error={log_dir}/{model}_%j.err
#SBATCH --mail-type=END,FAIL
#SBATCH --mail-user=shuhang@unc.edu

set -euo pipefail

export MPLCONFIGDIR="/tmp/mpl_${{SLURM_JOB_ID:-$$}}"
mkdir -p "${{MPLCONFIGDIR}}"
"""

SUITE_LOOP_TEMPLATE = """
SUITES=("capped" "uncapped" "capped_no_rmsd")
BASE_TS="$(date +%Y%m%d_%H%M%S)"

for SUITE in "${{SUITES[@]}}"; do
    case "${{SUITE}}" in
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

    OUT_DIR="${{STAGE_ROOT}}/${{SUITE}}/outputs"
    mkdir -p "${{OUT_DIR}}"

    echo "========================================================"
    echo " Model: {model} | Suite: ${{SUITE}} | $(date)"
    echo "========================================================"

    for RUN_IDX in $(seq 1 "${{NUM_RUNS}}"); do
        RUN_TAG=$(printf "r%02d" "${{RUN_IDX}}")
        RUN_SEED=$((SEED + RUN_IDX - 1))
        RUN_PARENT="${{STAGE_ROOT}}/${{SUITE}}/run_${{BASE_TS}}_${{RUN_TAG}}"
        mkdir -p "${{RUN_PARENT}}"

        echo "──────────────────────────────────────────────────────"
        echo " Suite: ${{SUITE}} | Run: ${{RUN_IDX}}/${{NUM_RUNS}} | Seed: ${{RUN_SEED}}"
        echo " Run parent: ${{RUN_PARENT}}"
        echo " $(date)"
        echo "──────────────────────────────────────────────────────"

{run_cmd}

        echo ""
    done
done

echo "========================================================"
echo " All 3 suites (capped, uncapped, capped_no_rmsd) complete for {model}!"
echo "========================================================"
"""


def write_sbatch(filename: str, content: str) -> Path:
    path = SBATCH_DIR / filename
    path.write_text(content, encoding="utf-8")
    path.chmod(0o755)
    return path


def main() -> None:
    sbatch_files = []

    # 1. Six ACEGEN models
    for model in ACEGEN_MODELS:
        job_tag = model.replace("acegen-", "")
        header = HEADER_TEMPLATE.format(
            job_tag=job_tag,
            partition="l40-gpu,a100-gpu",
            cpus=2,
            mem="16G",
            time="24:00:00",
            log_dir=LOG_DIR,
            model=model,
        )
        env_block = f"""
module load autodock-gpu
module load autogrid

source /hickory/users/s/h/shuhang/utils/acegen-open/.venv/bin/activate
export PATH="/hickory/users/s/h/shuhang/utils/acegen-open/.venv/bin:$PATH"

SCRIPT_DIR=/hickory/users/s/h/shuhang/devel/mockdock/exps/{model}
ACEGEN_ROOT=/hickory/users/s/h/shuhang/utils/acegen-open
STAGE_ROOT="${{SCRIPT_DIR}}/rerun_dpp4_itk"

BUDGET=1000
SEED=0
N_WARMUP=25
NUM_RUNS=5

cd "${{SCRIPT_DIR}}"
"""
        run_cmd = """        python -u run.py \\
            --benchmark DPP4 \\
            --benchmark ITK \\
            --budget "${BUDGET}" \\
            --seed "${RUN_SEED}" \\
            --out "${OUT_DIR}" \\
            --acegen-root "${ACEGEN_ROOT}" \\
            --n-warmup "${N_WARMUP}" \\
            ${CLIP_FLAG} \\
            ${RMSD_FLAG} \\
            --run-dir "${RUN_PARENT}" """
        body = SUITE_LOOP_TEMPLATE.format(model=model, run_cmd=run_cmd)
        sbatch_files.append(write_sbatch(f"run_{model}.sbatch", header + env_block + body))

    # 2. GenMol (V100-compatible Apptainer container)
    header = HEADER_TEMPLATE.format(
        job_tag="genmol",
        partition="volta-gpu,l40-gpu",
        cpus=2,
        mem="32G",
        time="2-00:00:00",
        log_dir=LOG_DIR,
        model="genmol",
    )
    env_block = """
module load apptainer
module load autodock-gpu

WORKDIR=/hickory/users/s/h/shuhang/devel/mockdock
GENMOL_DIR=/hickory/users/s/h/shuhang/utils/genmol
IMAGE="$GENMOL_DIR/genmol.sif"
SCRIPT_DIR="$WORKDIR/exps/genmol"
STAGE_ROOT="${SCRIPT_DIR}/rerun_dpp4_itk"

BUDGET=1000
SEED=0
NUM_RUNS=5

source /hickory/users/s/h/shuhang/devel/mockdock/.venv/bin/activate
cd "$WORKDIR"
"""
    run_cmd = """        python -u "$SCRIPT_DIR/run.py" \\
            --benchmark DPP4 \\
            --benchmark ITK \\
            --budget "${BUDGET}" \\
            --seed "${RUN_SEED}" \\
            --out "${OUT_DIR}" \\
            --run-dir "${RUN_PARENT}" \\
            ${CLIP_FLAG} \\
            ${RMSD_FLAG} \\
            --batch-size 64 \\
            --container-image "${IMAGE}" \\
            --genmol-dir "${GENMOL_DIR}" \\
            --workdir "${WORKDIR}" """
    sbatch_files.append(write_sbatch("run_genmol.sbatch", header + env_block + SUITE_LOOP_TEMPLATE.format(model="genmol", run_cmd=run_cmd)))

    # 3. InVirtuoGen
    header = HEADER_TEMPLATE.format(
        job_tag="invgen",
        partition="l40-gpu,a100-gpu",
        cpus=4,
        mem="48G",
        time="2-00:00:00",
        log_dir=LOG_DIR,
        model="invirtuogen",
    )
    env_block = """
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
"""
    run_cmd = """        python -u "$SCRIPT_DIR/run.py" \\
            --benchmark DPP4 \\
            --benchmark ITK \\
            --budget "${BUDGET}" \\
            --seed "${RUN_SEED}" \\
            --out "${OUT_DIR}" \\
            --run-dir "${RUN_PARENT}" \\
            ${CLIP_FLAG} \\
            ${RMSD_FLAG} \\
            --batch-size 64 \\
            --ckpt "${CKPT}" \\
            --invgen-python "${INVGEN_PYTHON}" \\
            --invgen-dir "${INVGEN_DIR}" """
    sbatch_files.append(write_sbatch("run_invirtuogen.sbatch", header + env_block + SUITE_LOOP_TEMPLATE.format(model="invirtuogen", run_cmd=run_cmd)))

    # 4. LibINVENT
    header = HEADER_TEMPLATE.format(
        job_tag="libinv",
        partition="l40-gpu,a100-gpu",
        cpus=2,
        mem="16G",
        time="2-00:00:00",
        log_dir=LOG_DIR,
        model="libinvent",
    )
    env_block = """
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
"""
    run_cmd = """        python -u run.py \\
            --benchmark DPP4 \\
            --benchmark ITK \\
            --budget "${BUDGET}" \\
            --seed "${RUN_SEED}" \\
            --out "${OUT_DIR}" \\
            --run-dir "${RUN_PARENT}" \\
            --prior-file "${LIBINVENT_PRIOR}" \\
            --n-warmup "${N_WARMUP}" \\
            --device "${DEVICE}" \\
            --docking-backend "${DOCKING_BACKEND}" \\
            ${CLIP_FLAG} \\
            ${RMSD_FLAG} """
    sbatch_files.append(write_sbatch("run_libinvent.sbatch", header + env_block + SUITE_LOOP_TEMPLATE.format(model="libinvent", run_cmd=run_cmd)))

    print(f"Generated {len(sbatch_files)} sbatch scripts in {SBATCH_DIR}:")
    for p in sbatch_files:
        print(f"  - {p.name}")


if __name__ == "__main__":
    main()
