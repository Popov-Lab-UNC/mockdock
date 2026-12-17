#!/bin/bash
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
mkdir -p /hickory/users/s/h/shuhang/devel/mockdock/logs/rerun_dpp4_itk

for sbatch_file in "${SCRIPT_DIR}"/run_*.sbatch; do
    echo -n "Submitting $(basename "${sbatch_file}"): "
    sbatch "${sbatch_file}"
done
