Running Benchmarks
==================

The primary interface for running benchmarks and integrating **mockdock** into generative model workflows is :class:`~mockdock.MDOracle`.

Overview
--------

.. code-block:: text

   ┌───────────────────────────────────────────────────────────┐
   │                     Your Model / Loop                     │
   │   (e.g., REINVENT, PromptSMILES, Diffusion, Flow, GA)     │
   └───────────────┬───────────────────────────▲───────────────┘
                   │ Candidate SMILES          │ Reward Scores
                   ▼                           │ [0.0 - 1.0]
   ┌───────────────────────────────────────────┴───────────────┐
   │                    mockdock.MDOracle                      │
   │                                                           │
   │  1. SMILES Standardization & 2D Fragment Match            │
   │  2. Medicinal Chemistry Filters (PAINS, BMS, Physchem)    │
   │  3. 3D Conformer Prep (MolScrub / ETKDGv3 / Meeko)        │
   │  4. Docking Engine (AutoDock-GPU) & 3D Pose RMSD Check    │
   │  5. Score Normalization & Clipping                        │
   │                                                           │
   │  ► Auto-saves live history to run_dir/results.csv         │
   └───────────────────────────────────────────────────────────┘

1. Listing Available Benchmarks
-------------------------------

.. code-block:: python

   from mockdock import MDOracle

   print(MDOracle.list_benchmarks())
   # ['CHK1', 'DPP4', 'ITK', 'PEPCK', 'PptT', 'TTK', 'VEGFR2']

Or from the terminal:

.. code-block:: bash

   mockdock list
   mockdock info CHK1

2. Initializing the Oracle
--------------------------

.. code-block:: python

   from mockdock import MDOracle

   oracle = MDOracle(
       benchmark_name="CHK1",
       budget=1000,             # Total allowed molecule scoring calls
       run_dir="./my_run",      # Directory where results.csv and status.json are stored
       model="my_clm",          # Optional model label recorded in status.json
   )

3. Accessing Initial Starting Compounds & Fragment Constraints
--------------------------------------------------------------

.. code-block:: python

   # Bottom-quartile (<= 25th percentile) bioactivity seed compounds
   initial_df = oracle.get_initial_compounds()

   # Required 2D core fragment SMILES (and exit-vector dummy notation)
   print("Required fragment:", oracle.fragment_smiles)
   print("Fragment with dummies:", oracle.fragment_smiles_with_dummies)

4. Scoring Molecule Batches
---------------------------

.. code-block:: python

   smiles_batch = [
       "O=c1[nH]ccc2ccc3ccc(Cl)cc3c12",
       "CCO",  # Lacks the core fragment -> fails 2D check -> reward = 0.0
   ]

   rewards = oracle.score(smiles_batch)
   for smi, reward in rewards.items():
       print(f"{smi} -> Reward: {reward:.4f}")

Scoring & Budget Accounting Behavior:
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

* **Strict Per-Emission Budget**: Every SMILES submitted to :meth:`~mockdock.MDOracle.score`—including invalid strings, duplicates, and fragment/filter failures—consumes one oracle call toward ``max_budget``.
* **Pre-Dock Filtering**: Invalid SMILES, molecules lacking the 2D core fragment, or molecules failing MedChem filters receive ``0.0`` immediately without invoking AutoDock-GPU.
* **Pose Validation**: Docked molecules with no pose within the core heavy-atom RMSD threshold (default ``2.0 Å``) receive ``0.0``.
* **Valid Poses**: Assigned a linearly normalized reward in ``[0.0, 1.0]`` (or uncapped ``>= 0.0`` when ``clip_reward_upper_bound=False``).

5. Inspecting Session Results & State
-------------------------------------

.. code-block:: python

   df = oracle.results_df
   print(f"Calls made: {oracle.budget_used} / {oracle.max_budget}")
   print(f"Budget remaining: {oracle.budget_remaining}")

Results DataFrame Schema
------------------------

``results.csv`` records every submitted molecule in generation order:

.. list-table::
   :header-rows: 1
   :widths: 22 14 64

   * - Column
     - Type
     - Description
   * - ``smiles``
     - String
     - Standardized canonical SMILES (or raw input if invalid).
   * - ``original_smiles``
     - String
     - Exact SMILES string submitted by the model.
   * - ``docking_score``
     - Float
     - Best valid-pose docking energy (kcal/mol; lower is better; ``NaN`` if skipped/failed).
   * - ``norm_score``
     - Float
     - Uncapped linearly normalized score relative to target calibration bounds.
   * - ``reward_score``
     - Float
     - Reward returned to the model (clipped to ``[0.0, 1.0]`` when ``clip_reward_upper_bound=True``).
   * - ``valid_pose_found``
     - Boolean
     - Whether at least one docked pose satisfied the core fragment RMSD threshold.
   * - ``dlg_path``
     - String
     - Path to the AutoDock-GPU ``.dlg`` file for the selected pose.
   * - ``pose_index``
     - Int
     - 0-based index of the selected pose within the ``.dlg`` file.
   * - ``best_any_score``
     - Float
     - Best docking energy across all poses regardless of RMSD.
   * - ``skip_reason``
     - String
     - ``null`` if scored normally, or one of ``invalid_molecule``, ``failed_2d_match``, ``failed_medchem_filter``, ``failed_ligand_prep``, ``failed_docking``, ``failed_rmsd``, ``budget_exhausted``.
   * - ``n_conformers``
     - Int
     - Number of protonation/tautomer conformer states docked.
   * - ``generation_round``
     - Int
     - 1-based batch call index to :meth:`~mockdock.MDOracle.score`.
   * - ``generation_index``
     - Int
     - 1-based monotonic emission index across the full run.
   * - ``oracle_call``
     - Int
     - 1-based in-budget oracle call index (``null`` for post-budget overflow rows).
