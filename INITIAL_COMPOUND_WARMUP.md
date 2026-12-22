# Initial-Compound Warm-Up Protocol for MOCKDOCK Baselines

> **Paper Note:** Include this protocol in the Methods / Experimental Setup section (and Supporting Information) to document how lowest-quartile initial compounds from `MDOracle.get_initial_compounds()` are provided fairly to all nine baseline generative models.

## 1. Motivation

Each MOCKDOCK benchmark provides a small set of lowest-quartile bioactivity compounds from the target's ChEMBL/literature congeneric series (`oracle.get_initial_compounds()`) alongside pre-computed docking rewards (`reward_score` / `score`). These represent the realistic early-stage hit-to-lead starting information available to a medicinal chemist before prospective optimization begins.

To ensure fair cross-model comparison across all four model families (9 baselines total), every runner uses the **exact same initial-compound selection policy** (`exps/common/warmup.py`) and incorporates those compounds via the native warm-start/context mechanism appropriate to its architecture, **without consuming oracle evaluation budget** (since pre-computed docking rewards are bundled with the benchmark).

## 2. Unified Initial-Compound Selection Policy

Implemented in [`exps/common/warmup.py`](exps/common/warmup.py) (`select_initial_compounds`):

1. **Budget neutrality:** Reads pre-computed `reward_score` (or `score`) directly from `oracle.get_initial_compounds()` so `oracle.budget_remaining` remains at the full 1,000-call budget for generated molecules. (Falls back to `oracle.score()` only if a custom benchmark lacks pre-computed scores.)
2. **Filtering & deterministic ordering:** Keeps compounds with finite `score > 0`, deduplicates by `canonical_smiles` (keeping max score), sorts descending by score (tie-broken deterministically by SMILES), and takes up to `--n-warmup` compounds (default `25`).
3. **Zero-shot toggle:** Passing `--n-warmup 0` cleanly disables initial-compound warm-up across all 9 runners.
4. **Auditability:** Writes `initial_compounds_warmup.csv` (`smiles,score`) into each benchmark output directory.

### Initial Compound Counts by Benchmark

| Benchmark | Total Initial Compounds (Lowest Quartile) | Positive-Scoring (`score > 0`) | Standard LibINVENT R-Group Matches |
| :--- | :---: | :---: | :---: |
| **CHK1** | 11 | 10 | 8 / 10 (unmatched: ring/substitution mismatch) |
| **DPP4** | 9 | 9 | 0 / 9 (2 attachments on same atom; rejected by REINVENT4 TL) |
| **ITK** | 6 | 5 | 5 / 5 |
| **PEPCK** | 6 | 5 | 5 / 5 |
| **PptT** | 15 | 14 | 12 / 14 (unique TL pairs) |
| **TTK** | 7 | 6 | 0 / 6 (fused bicyclic ring across attachment points) |
| **VEGFR2** | 6 | 5 | 5 / 5 |

## 3. Model-Specific Warm-Up Mechanisms

| Model Family | Models Covered | Mechanism | Key Hyperparameters |
| :--- | :--- | :--- | :--- |
| **ACEGEN** | `acegen-a2c`, `acegen-ahc`, `acegen-ppo`, `acegen-ppod`, `acegen-reinforce`, `acegen-reinvent` | Supervised NLL transfer-learning warm-start (`exps/common/acegen_warmup.py`) on canonical + 5× randomized SMILES of the selected initial compounds; registered via `acegen.models.register_model()` so **both `prior` and `actor`** initialize from the warm-started GRU checkpoint. | `--n-warmup 25`, `--warmup-epochs 5`, `--warmup-lr 1e-4`, `n_augment=5`, grad-clip `1.0` |
| **LibINVENT** | `libinvent` (REINVENT4) | Standard RDKit `RGroupDecompose` against the benchmark's LibINVENT scaffold (`[*]...` + `R1\|R2\|...`) followed by REINVENT4 `run_type = "transfer_learning"` (`exps/libinvent/templates/libinvent_tl.toml`). **Both `prior_file` and `agent_file`** in `staged_learning` are initialized from the TL-warmed checkpoint (matching ACEGEN). | `--n-warmup 25`, `--warmup-epochs 5`, `--warmup-lr 1e-4` |
| **GenMol** | `genmol` | Seeds the evolutionary `population` with the selected initial compounds (up to `min(n_warmup, batch_size)`). Round 1 runs `scaffold` (`fragment_completion`) for initial exploration; Round 2+ samples `base_smiles` from `population` and runs `evolve` (`mask_modification`). | `--n-warmup 25`, `--batch-size 64` |
| **InVirtuoGen** | `invirtuogen` | Serves the selected initial compounds via TCP `get_initial_compounds`; `MockDockInVirtuoOptimizer.initialize_population()` adds them to `mol_buffer`, updates the crossover `prompter` and length `bandit`, and includes them in the initial PPO `reinforce()` + `add_experience()` step. | `--n-warmup 25`, `--batch-size 64` |

### Note on Model Limitations (LibINVENT on TTK)

For **LibINVENT**, initial compounds are decomposed onto the benchmark scaffold using standard RDKit `RGroupDecompose` without ad-hoc workarounds. On **TTK**, the two imidazole attachment points in the benchmark scaffold (`*NC(=O)c1ccc(-c2cnc(*)n2*)cc1`) are fused into an imidazo[1,2-*a*]pyrazine ring in the initial compounds, so standard R-group decomposition yields `0` valid `(scaffold, R1|R2)` pairs. In this case, LibINVENT logs a warning and proceeds from the base `libinvent.prior` without TL warm-up. This reflects an inherent architectural limitation of disconnected R-group scaffold decoration models on ring-fused series rather than a benchmark artifact.
