# MOCKDOCK

<p align="center">
  <img src="assets/Mock_Dock_Duck.svg" alt="MockDock banner" width="800" />
</p>

**mockdock** is a docking-based benchmarking package for chemical language models (CLMs) and generative algorithms performing fragment-constrained molecular design. Each benchmark pairs a curated PDB crystal structure with bioactivity-annotated compounds, evaluating models on their ability to decorate core fragments into high-scoring molecules while preserving the crystallographic binding mode. Illustration by luna eve.

**Documentation:** [https://popov-lab-unc.github.io/mockdock/](https://popov-lab-unc.github.io/mockdock/) &nbsp;|&nbsp; **License:** [MIT](./LICENSE)

## Installation

### 1. Install AutoDock-GPU

Install [AutoDock-GPU](https://github.com/ccsb-scripps/AutoDock-GPU) (tested with **v1.6**) by downloading a pre-compiled binary from [GitHub Releases](https://github.com/ccsb-scripps/AutoDock-GPU/releases) or building from source.

Ensure `adgpu` is in your `PATH`, or set its location via:
```bash
export ADGPU_EXECUTABLE=/path/to/adgpu
```

### 2. Install mockdock

```bash
git clone https://github.com/Popov-Lab-UNC/mockdock.git
cd mockdock
pip install -e .
```

Or using [uv](https://github.com/astral-sh/uv):

```bash
git clone https://github.com/Popov-Lab-UNC/mockdock.git
cd mockdock
uv venv && uv sync
```

#### Optional Extras

- **AiZynthFinder retrosynthesis scorer** (Python 3.11–3.12): `pip install -e ".[aizynthfinder]"` (then run `download_public_data ~/.mockdock/aizynthfinder` once to fetch model weights and stock data).
- **Receptor preparation** (creating custom benchmarks from raw PDB/mmCIF): `pip install -e ".[receptor]"`.
- **Dataset mining pipeline** (`scripts/dataset/`): `pip install -e ".[dataset]"`.
- **MolSkill & STOPLIGHT**: Because neither package is on PyPI (and MolSkill pins legacy PyTorch Lightning), `mockdock` supports them via isolated environments (`MOCKDOCK_MOLSKILL_PYTHON`, `MOCKDOCK_STOPLIGHT_DIR` / `MOCKDOCK_STOPLIGHT_PYTHON`) or pre-computed `scores_*.csv` files. Full-series reference scores for all 7 targets are bundled inside the package.

## Quickstart

`mockdock` exposes two core classes—`MDOracle` (runs docking and writes a self-describing run directory) and `MDEvaluator` (computes all paper metrics, chemical quality distributions, Cliff's Delta vs. experimental reference series, and multi-replicate aggregations)—plus a unified `mockdock` CLI.

### 1. Scoring with `MDOracle`

```python
from mockdock import MDOracle

# Initialize oracle for a benchmark target
oracle = MDOracle("CHK1", budget=1000, run_dir="./my_run")

# Seed compounds (bottom 25% bioactivity) & required 2D core fragment
initial_df = oracle.get_initial_compounds()
fragment_smiles = oracle.fragment_smiles

# Score candidate molecules (returns {smiles: reward_score in [0.0, 1.0]})
scores = oracle.score(["CCO", "c1ccccc1"])

# Inspect live state (automatically flushed to ./my_run/results.csv and ./my_run/status.json)
print(oracle.results_df)
print(oracle.budget_remaining)

# In-process evaluation directly from the session
metrics = oracle.evaluate()
print(f"Top 100 Mean Reward: {metrics['avg_top_100']:.3f}")
print(f"Effective Yield Rate: {metrics['effective_yield_rate']:.1%}")
```

### 2. Post-hoc Evaluation & Multi-Run Aggregation with `MDEvaluator`

```python
from mockdock import MDEvaluator

# Single-run paper evaluation (sampling + optimization + chemical quality + Cliff's Delta vs. reference)
ev = MDEvaluator("./my_run")
report = ev.evaluate(compare_reference=True)
print(report.summary())

# Access categorized results
print(report.sampling["effective_yield_rate"])
print(report.optimization["avg_top_100"])
print(report.reference_comparison)  # Cliff's Delta, W1, KS, MWU vs. full reference series

# Optional: compute MolSkill / STOPLIGHT / AiZynthFinder on EYR molecules and cache sidecar CSVs
mol_df = ev.compute_chemical_quality(scorers=["aizynthfinder"], save_scores=True)

# Running top-10 optimization curve over cumulative oracle calls
traj_df = ev.compute_trajectory(k=10)

# Aggregate replicates across targets/models (reproduces Paper Tables 3, 4, and 5)
suite = MDEvaluator.aggregate(["./runs/"], compare_reference=True)
print(suite["summary_by_target"])
print(suite["quality_vs_reference"])
```

### 3. Command-Line Interface (`mockdock`)

```bash
mockdock list                                          # List all 7 benchmarks
mockdock info CHK1                                     # Inspect config, fragments & reference medians
mockdock eval ./my_run --compare-ref                   # Full single-run evaluation + Cliff's Delta
mockdock eval ./my_run --budget 500 --output eval.json # Sub-budget cutoff
mockdock score-quality ./my_run --scorers aizynthfinder
mockdock aggregate ./runs/ --compare-ref --output-dir ./summary
```

> **Evaluating external CSVs:** Use `MDEvaluator.from_csv("results.csv", benchmark="CHK1", budget=1000)` or `mockdock eval results.csv --benchmark CHK1 --budget 1000`.

## Evaluation Metrics

`MDEvaluator` computes all three metric families from the MOCKDOCK paper:

| Category | Metric | Description |
| --- | --- | --- |
| **Sampling** | `validity` | Fraction of generated SMILES that parse into valid RDKit molecules. |
|  | `uniqueness` | Fraction of valid molecules that are structurally unique (canonical SMILES). |
|  | `fragment_adherence` | Fraction of unique valid molecules containing the required 2D core fragment. |
|  | `novelty` | Fraction of unique valid molecules absent from the model-visible seed set. |
|  | `effective_yield_rate` | Fraction of all generated molecules that are valid, unique, novel, and fragment-adherent (EYR). |
|  | `effective_medchem_pass` | Fraction of EYR molecules passing PAINS/BMS alerts and physchem bounds. |
|  | `internal_diversity`, `scaffold_diversity`, `snn` | Pairwise Morgan Tanimoto distance, unique Murcko scaffold fraction, and nearest-neighbor similarity to seeds. |
| **Optimization** | `avg_top_1`, `avg_top_10`, `avg_top_100` | Mean bounded reward of the top-$k$ unique molecules (zero-padded to $k$; `null` if budget $< k$). |
|  | `avg_top_*_uncapped`, `auc_top_10_uncapped` | Uncapped normalized score equivalents (`max(norm_score, 0.0)`). |
|  | `auc_top_10`, `auc_top_100` | Area under the running top-$k$ reward curve over cumulative oracle calls. |
|  | `valid_pose_rate`, `best_docking_score` | Fraction of docked molecules passing the core RMSD threshold ($\le 2.0$ Å) and best valid energy (kcal/mol). |
| **Chemical Quality** | `qed`, `sa`, `mw`, `clogp` | EYR drug-likeness, synthetic accessibility, molecular weight, and cLogP distributions. |
|  | `molskill_score`, `stoplight_score`, `aizynthfinder_state_score` | Optional medicinal-chemist preference, structural liability, and retrosynthetic feasibility scores. |
|  | `reference_comparison` | Cliff's Delta ($\delta$), Wasserstein $W_1$, KS test, and Mann-Whitney U vs. the full experimental reference series. |

## Available Benchmarks

| Benchmark | Target ID | PDB ID | Reference Ligand | # Cmpds | Calibration Bounds `[high, low]` (kcal/mol) |
| --- | --- | --- | --- | ---: | --- |
| **CHK1** | CHEMBL4630 | 2R0U | M54 | 44 | `[-11.79, -6.44]` |
| **DPP4** | CHEMBL284 | 2HHA | 3TP | 36 | `[-11.29, -8.78]` |
| **ITK** | CHEMBL2959 | 3QGW | L7A | 22 | `[-10.09, -7.67]` |
| **PEPCK** | CHEMBL2911 | 2GMV | UN8 | 21 | `[-11.79, -9.26]` |
| **PptT** | CHEMBL5465373 | 8GKF | D16 | 60 | `[-18.15, -9.25]` |
| **TTK** | CHEMBL3983 | 3WZJ | O43 | 25 | `[-11.81, -7.87]` |
| **VEGFR2** | CHEMBL279 | 3VHE | 42Q | 24 | `[-12.41, -9.56]` |

*See the [documentation](https://popov-lab-unc.github.io/mockdock/) for scoring mechanics, optional quality scorers, creating custom targets, and full API reference.*
