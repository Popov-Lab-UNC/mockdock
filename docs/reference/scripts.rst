Scripts & Automation
====================

For evaluating generative model runs and aggregating replicates, use the built-in ``mockdock`` CLI (``mockdock eval``, ``mockdock score-quality``, ``mockdock aggregate``) or :class:`~mockdock.MDEvaluator`.

The ``scripts/`` directory provides standalone pipelines for **creating and calibrating new benchmark targets**:

Dataset Generation Pipeline
---------------------------

``scripts/dataset/`` mines ChEMBL and PDB for co-crystallized protein-ligand series with direct-binding bioactivity data and computes Maximum Common Substructure (MCS) fragment constraints:

.. code-block:: bash

   pip install -e ".[dataset]"
   export CHEMBL_SQLITE_PATH=/path/to/chembl_36.db
   bash scripts/dataset/run_dataset_pipeline.sh all

Variance & Baseline Calibration
-------------------------------

``scripts/variance/run_variance.py`` runs multi-seed docking calibration on reference compounds to establish target energy bounds and validate correlation with experimental bioactivity:

.. code-block:: bash

   python scripts/variance/run_variance.py \
     --config src/mockdock/configs/CHK1.toml \
     --run-dir variance_runs/CHK1 \
     --output-dir variance_analysis/CHK1 \
     --n-iters 5

Standalone Docking Workflow
---------------------------

``scripts/docking/run_workflow.py`` executes the AutoDock-GPU docking workflow directly on a candidate benchmark config:

.. code-block:: bash

   python scripts/docking/run_workflow.py --config src/mockdock/configs/CHK1.toml
