Evaluating Results
==================

**mockdock** provides :class:`~mockdock.MDEvaluator` and the ``mockdock`` CLI to compute all sampling, optimization, and chemical quality metrics from the MOCKDOCK paper without requiring GPU or docking resources.

Single-Run Evaluation
---------------------

Python API
^^^^^^^^^^

.. code-block:: python

   from mockdock import MDEvaluator

   evaluator = MDEvaluator("./my_run")

   # Structured report with Sampling, Optimization, Chemical Quality, and Cliff's Delta vs. Reference
   report = evaluator.evaluate(compare_reference=True)
   print(report.summary())

   # Access categorized metrics
   print(report.sampling["effective_yield_rate"])
   print(report.optimization["avg_top_100"])
   print(report.chemical_quality["eyr_mean_qed"])
   print(report.reference_comparison)

   # Per-molecule EYR quality table + optional external scorers
   mol_df = evaluator.compute_chemical_quality(
       scorers=["aizynthfinder"],  # or MolSkillScorer / StoplightScorer / custom callables
       save_scores=True,
   )

   # Running top-10 optimization curve
   traj_df = evaluator.compute_trajectory(k=10)

Command-Line Interface (CLI)
^^^^^^^^^^^^^^^^^^^^^^^^^^^^

.. code-block:: bash

   # Evaluate a run directory with Cliff's Delta vs. experimental reference series
   mockdock eval ./my_run --compare-ref

   # Evaluate at a sub-budget cutoff
   mockdock eval ./my_run --budget 500 --output ./my_run/eval_500.json

   # Evaluate a standalone CSV without status.json
   mockdock eval external_results.csv --benchmark CHK1 --budget 1000

   # Run optional chemical quality scorers on EYR molecules (saves scores_*.csv)
   mockdock score-quality ./my_run --scorers molskill,stoplight,aizynthfinder

Metric Suite
------------

1. Sampling Metrics (Paper Section 4.2)
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

.. list-table::
   :header-rows: 1
   :widths: 28 72

   * - Metric
     - Description
   * - ``validity``
     - Fraction of generated SMILES that parse into chemically valid RDKit molecules.
   * - ``uniqueness``
     - Fraction of valid molecules that are structurally unique by canonical SMILES.
   * - ``fragment_adherence``
     - Fraction of unique valid molecules containing the required 2D core fragment.
   * - ``novelty``
     - Fraction of unique valid molecules absent from the model-visible seed set.
   * - ``effective_yield_rate``
     - Fraction of all generated molecules that are valid, unique, novel, and fragment-adherent (EYR).
   * - ``effective_medchem_pass``
     - Fraction of EYR molecules passing PAINS/BMS structural alerts and physchem bounds.
   * - ``internal_diversity``, ``scaffold_diversity``, ``snn``
     - Pairwise Morgan Tanimoto distance, unique Bemis-Murcko scaffold fraction, and nearest-neighbor similarity to seeds.

2. Optimization & Pose Metrics (Paper Sections 4.3 & 4.6)
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

.. list-table::
   :header-rows: 1
   :widths: 28 72

   * - Metric
     - Description
   * - ``avg_top_1``, ``avg_top_10``, ``avg_top_100``
     - Mean bounded reward score of the top-1, top-10, and top-100 unique molecules (zero-padded; ``null`` if budget < k).
   * - ``avg_top_*_uncapped``, ``auc_top_10_uncapped``
     - Uncapped normalized score equivalents (``max(norm_score, 0.0)``).
   * - ``auc_top_10``, ``auc_top_100``
     - Area under the running top-k reward trajectory over cumulative oracle calls.
   * - ``valid_pose_rate``
     - Fraction of docked compounds with a pose within the core RMSD threshold (<= 2.0 Å).
   * - ``best_docking_score``
     - Most favorable valid docking energy (kcal/mol) observed in the run.

3. Chemical Quality & Reference Comparison (Paper Section 4.4)
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

Per-molecule quality metrics are computed on the **Effective Yield Rate (EYR)** set and compared against the benchmark's full experimental reference series (pre-computed reference scores for all 7 targets are bundled with **mockdock**):

* **QED** (higher is better), **SA Score** (lower is better), **MW** & **cLogP** (always available via RDKit).
* **MolSkill** (lower is better), **STOPLIGHT** (lower is better), **AiZynthFinder State Score** (higher is better) — automatically loaded from sibling ``scores_*.csv`` files or computed on demand via :mod:`mockdock.scorers`.
* :meth:`~mockdock.MDEvaluator.compare_to_reference` computes **Cliff's Delta** (:math:`\delta \in [-1, 1]`), favorable-oriented effect size, **Wasserstein-1 distance**, two-sample **KS test**, and **Mann-Whitney U** p-value (with a configurable ``min_samples=10`` guard).

Multi-Run & Multi-Replicate Aggregation
---------------------------------------

Aggregate replicates across targets and models to reproduce Paper Tables 3, 4, and 5:

.. code-block:: python

   from mockdock import MDEvaluator

   suite = MDEvaluator.aggregate(["./runs/"], compare_reference=True)
   suite["runs"]                  # Per-run flat metrics table
   suite["summary_by_target"]     # Mean +/- std across replicates per (model, benchmark)
   suite["macro_summary"]         # Macro-averaged metrics across targets per model
   suite["quality_vs_reference"]  # Cliff's Delta & W1 vs. experimental reference series

Or via the CLI:

.. code-block:: bash

   mockdock aggregate ./runs/ --compare-ref --output-dir ./summary
