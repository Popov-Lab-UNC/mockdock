# mockdock Dataset Generation Pipeline

This pipeline mines ChEMBL and PDB for co-crystallized protein-ligand series with associated bioactivity data and computes Maximum Common Substructure (MCS) fragment constraints for new benchmark tasks.

## Prerequisites

Install dataset-generation extras:
```bash
pip install -e ".[dataset]"
```

Optionally point to a local ChEMBL SQLite database for fast offline queries:
```bash
export CHEMBL_SQLITE_PATH=/path/to/chembl_36.db
```

## Usage

Run from the repository root:

```bash
bash scripts/dataset/run_dataset_pipeline.sh all
```

Or run individual stages:
```bash
python scripts/dataset/fetch_chembl_targets.py --chembl-sqlite "${CHEMBL_SQLITE_PATH}"
python scripts/dataset/map_pdb_ligands.py
python scripts/dataset/filter_druglike.py
python scripts/dataset/find_matching_documents.py --chembl-sqlite "${CHEMBL_SQLITE_PATH}"
python scripts/dataset/compute_mcs.py
python scripts/dataset/generate_benchmark_configs.py
```

## Pipeline Steps

1. `fetch_chembl_targets.py`: Fetch human single-protein ChEMBL targets.
2. `map_pdb_ligands.py`: Map ChEMBL targets to PDB structures and ligands.
3. `filter_druglike.py`: Retain drug-like co-crystallized ligands.
4. `find_matching_documents.py`: Match ChEMBL direct-binding assays to PDB crystal ligands.
5. `compute_mcs.py`: Compute conserved MCS fragment constraints across each series.
6. `generate_benchmark_configs.py`: Emit candidate benchmark configuration files under `generated_configs/`.
