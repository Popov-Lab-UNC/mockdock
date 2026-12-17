#!/usr/bin/env bash
# =============================================================================
# ChEMBL -> PDB -> Docking Benchmark Pipeline (Local Sequential Runner)
# =============================================================================
#
# USAGE:
#   bash scripts/dataset/run_dataset_pipeline.sh [all|step1|step2|step3|step4|step4b|step5]
#
# Optional:
#   export CHEMBL_SQLITE_PATH=/path/to/chembl_36.db
# =============================================================================

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
cd "${REPO_ROOT}"

export PYTHONPATH="${REPO_ROOT}/src:${PYTHONPATH:-}"
mkdir -p data generated_configs

STEP="${1:-all}"

run_step1() {
    echo "Running Step 1: Fetch ChEMBL targets..."
    if [[ -n "${CHEMBL_SQLITE_PATH:-}" ]]; then
        python scripts/dataset/fetch_chembl_targets.py --chembl-sqlite "${CHEMBL_SQLITE_PATH}"
    else
        python scripts/dataset/fetch_chembl_targets.py
    fi
}

run_step2() {
    echo "Running Step 2: Map targets to PDB ligands..."
    python scripts/dataset/map_pdb_ligands.py
}

run_step3() {
    echo "Running Step 3: Filter drug-like ligands..."
    python scripts/dataset/filter_druglike.py
}

run_step4() {
    echo "Running Step 4: Find matching ChEMBL documents/assays..."
    if [[ -n "${CHEMBL_SQLITE_PATH:-}" ]]; then
        python scripts/dataset/find_matching_documents.py --chembl-sqlite "${CHEMBL_SQLITE_PATH}"
    else
        python scripts/dataset/find_matching_documents.py
    fi
}

run_step4b() {
    echo "Running Step 4b: Compute MCS fragment constraints..."
    python scripts/dataset/compute_mcs.py
}

run_step5() {
    echo "Running Step 5: Generate benchmark configs..."
    python scripts/dataset/generate_benchmark_configs.py
}

case "${STEP}" in
    all|sequential)
        run_step1
        run_step2
        run_step3
        run_step4
        run_step4b
        run_step5
        echo "Done!"
        ;;
    step1)  run_step1 ;;
    step2)  run_step2 ;;
    step3)  run_step3 ;;
    step4)  run_step4 ;;
    step4b) run_step4b ;;
    step5)  run_step5 ;;
    *)
        echo "Usage: $0 [all|step1|step2|step3|step4|step4b|step5]"
        exit 1
        ;;
esac
