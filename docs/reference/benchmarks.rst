Benchmark Tasks
===============

**mockdock** provides a curated suite of seven structure-grounded benchmark tasks for evaluating fragment-constrained molecular generation. Each benchmark pairs a high-resolution protein–ligand crystal structure with a bioactivity-annotated chemical series and an experimental Maximum Common Substructure (MCS) constraint.

Fragment Constraints (MCS Anchors)
----------------------------------

.. image:: ../../assets/figure2_fragments.png
   :alt: Chemical structures of the fragment constraints for each MOCKDOCK task
   :align: center
   :width: 85%

*Figure: Chemical structures of the conserved MCS fragment constraints across benchmark tasks, showing defined exit vectors and core scaffolds.*

Task Overview
-------------

.. list-table::
   :header-rows: 1
   :widths: 10 24 9 9 30 18

   * - Task
     - Target Protein
     - PDB ID
     - # Cmpds
     - Fragment SMILES
     - Calibration [high, low]
   * - **CHK1**
     - Checkpoint Kinase 1
     - ``2R0U``
     - 44
     - ``O=c1[nH]ccc2ccc3ccccc3c12``
     - ``[-11.79, -6.44]``
   * - **DPP4**
     - Dipeptidyl Peptidase IV
     - ``2HHA``
     - 36
     - ``CC(N)C(=O)N1CCCC1``
     - ``[-11.29, -8.78]``
   * - **ITK**
     - Interleukin-2 Inducible T-cell Kinase
     - ``3QGW``
     - 22
     - ``O=c1cccc[nH]1``
     - ``[-10.09, -7.67]``
   * - **PEPCK**
     - Phosphoenolpyruvate Carboxykinase
     - ``2GMV``
     - 21
     - ``Cn1c(=O)n(Cc2ccccc2F)c(=O)c2[nH]c(Cc3ccc(N)cc3)nc21``
     - ``[-11.79, -9.26]``
   * - **PptT**
     - Phosphopantetheinyl Transferase
     - ``8GKF``
     - 60
     - ``CC1=NC(=O)c2ccccc2N1``
     - ``[-18.15, -9.25]``
   * - **TTK**
     - Mitotic Kinase TTK / MPS1
     - ``3WZJ``
     - 25
     - ``NC(=O)c1ccc(-c2cnc[nH]2)cc1``
     - ``[-11.81, -7.87]``
   * - **VEGFR2**
     - Vascular Endothelial Growth Factor Receptor 2
     - ``3VHE``
     - 24
     - ``c1ncc2[nH]ccc2n1``
     - ``[-12.41, -9.56]``

.. note::
   For custom target systems, see :doc:`custom_benchmark` for step-by-step instructions on calibrating new AutoGrid maps and bioactivity thresholds.

Special Scaffold Constraints
----------------------------

PptT / LibINVENT Multi-Attachment Scaffold
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

For single-exit-vector generative models, PptT uses the default single-dummy fragment:

.. code-block:: text

   CC1=NC(c2c(N1)ccc([*])c2)=O

For scaffold decorators requiring two attachment points (such as LibINVENT), ``src/mockdock/configs/PptT.toml`` also provides a two-dummy scaffold:

.. code-block:: text

   O=C1N=C([*])Nc2c1cc([*])cc2
