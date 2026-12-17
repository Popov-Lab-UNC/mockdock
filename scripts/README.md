# Benchmark Creation & Calibration Scripts

Scripts for mining new benchmark systems from ChEMBL + PDB, running standalone docking workflows, and calibrating 5-replicate docking variance bounds. Run commands from the repository root after installing `mockdock` (`pip install -e ".[dataset,receptor]"`).

| Directory | Purpose |
| --- | --- |
| `scripts/dataset/` | Data mining pipeline from ChEMBL (SQLite or API) and PDB to build candidate benchmarks and MCS constraints. |
| `scripts/docking/` | Standalone AutoDock-GPU docking workflow (`run_workflow.py`) for candidate configs. |
| `scripts/variance/` | Multi-replicate docking variance calibration and baseline scoring (`run_variance.py`, `add_docking_baselines.py`). |

> **Evaluating generative model runs:** Use the built-in `mockdock` CLI (`mockdock eval`, `mockdock score-quality`, `mockdock aggregate`) or the `MDEvaluator` Python API directly.

## Common Workflows

### 1. Dataset Generation Pipeline
```bash
export CHEMBL_SQLITE_PATH=/path/to/chembl_36.db
bash scripts/dataset/run_dataset_pipeline.sh all
```

### 2. Standalone Docking Workflow
```bash
python scripts/docking/run_workflow.py --config src/mockdock/configs/CHK1.toml
```

### 3. Variance Calibration
```bash
python scripts/variance/run_variance.py \
    --config src/mockdock/configs/CHK1.toml \
    --run-dir variance_runs/CHK1 \
    --output-dir variance_analysis/CHK1 \
    --n-iters 5
```
