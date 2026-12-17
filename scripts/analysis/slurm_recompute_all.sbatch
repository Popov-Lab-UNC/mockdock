#!/bin/bash
#SBATCH --job-name=mockdock_recompute
#SBATCH --partition=general
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=32
#SBATCH --mem=64G
#SBATCH --time=04:00:00
#SBATCH --output=logs/recompute_%j.log
#SBATCH --error=logs/recompute_%j.err

set -euo pipefail
BENCHMARK_DIR="${SLURM_SUBMIT_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)}"
source "${BENCHMARK_DIR}/scripts/common/env.sh"
source "${BENCHMARK_DIR}/scripts/common/slurm.sh"
mockdock_setup_root
mockdock_activate_venv
mockdock_slurm_header "MockDock Full Metrics and Paper Recomputation"

export MPLCONFIGDIR="/tmp/mpl_${SLURM_JOB_ID:-$$}"
mkdir -p "${MPLCONFIGDIR}"

echo "Executing recompute_all_metrics_and_paper.py with 32 workers on ${SLURM_NODENAME:-local}..."
python scripts/analysis/recompute_all_metrics_and_paper.py --workers 32 "$@"

mockdock_slurm_footer "MockDock Full Metrics and Paper Recomputation"
