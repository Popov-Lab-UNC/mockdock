Installation
============

Requirements
------------

* Python **>= 3.11**
* Linux or macOS
* **AutoDock-GPU** (tested with v1.6; NVIDIA GPU recommended)

Step 1: Install AutoDock-GPU
----------------------------

**mockdock** uses `AutoDock-GPU <https://github.com/ccsb-scripps/AutoDock-GPU>`_ (tested with **v1.6**) as its docking and scoring backend.

Download a pre-compiled binary directly from `GitHub Releases <https://github.com/ccsb-scripps/AutoDock-GPU/releases>`_ or compile from source following the instructions in the `AutoDock-GPU repository <https://github.com/ccsb-scripps/AutoDock-GPU>`_.

Custom AutoDock-GPU Executable Path
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

By default, **mockdock** searches for an ``adgpu`` executable on your system ``PATH``. You can specify a custom binary location using either:

1. The ``ADGPU_EXECUTABLE`` environment variable:

.. code-block:: bash

   export ADGPU_EXECUTABLE=/custom/path/to/adgpu

2. Or the ``adgpu_executable`` parameter in Python:

.. code-block:: python

   from mockdock import MDOracle

   oracle = MDOracle("CHK1", adgpu_executable="/custom/path/to/adgpu")

Step 2: Install mockdock
------------------------

Install **mockdock** in editable mode:

.. code-block:: bash

   git clone https://github.com/Popov-Lab-UNC/mockdock.git
   cd mockdock
   pip install -e .

Or using `uv <https://github.com/astral-sh/uv>`_:

.. code-block:: bash

   git clone https://github.com/Popov-Lab-UNC/mockdock.git
   cd mockdock
   uv venv
   uv sync

Optional Extras
---------------

.. list-table::
   :header-rows: 1
   :widths: 22 78

   * - Extra
     - Purpose
   * - ``[aizynthfinder]``
     - Installs `AiZynthFinder <https://github.com/MolecularAI/aizynthfinder>`_ (v4+ ONNX backend, Python 3.11–3.12) for retrosynthetic feasibility scoring.
   * - ``[receptor]``
     - Installs ProDy for preparing new custom benchmark receptors from raw PDB/mmCIF files.
   * - ``[dataset]``
     - Installs ``tqdm``, ``pyyaml``, and ``pandas`` for running the ChEMBL/PDB dataset-mining scripts under ``scripts/dataset/``.
   * - ``[docs]``
     - Installs Sphinx, Shibuya theme, and MyST parser for building documentation locally.
   * - ``[all]``
     - Installs ``receptor``, ``dataset``, and ``docs`` together (compatible with Python 3.11–3.13).

Optional Chemical Quality Scorers
---------------------------------

QED, SA Score, MW, and cLogP are always available out of the box via RDKit, and pre-computed full-series reference scores for all seven benchmarks are bundled inside **mockdock**.

To additionally score your generated molecules with the three external tools from the paper:

1. **AiZynthFinder** (PyPI optional extra, Python 3.11–3.12):

   .. code-block:: bash

      pip install -e ".[aizynthfinder]"
      download_public_data ~/.mockdock/aizynthfinder

   Alternatively, point to an existing config or isolated environment via ``MOCKDOCK_AIZYNTH_CONFIG`` and ``MOCKDOCK_AIZYNTH_PYTHON``.

2. **MolSkill** (GitHub-only, isolated environment recommended due to legacy PyTorch Lightning pins):

   Install `microsoft/molskill <https://github.com/microsoft/molskill>`_ in a dedicated conda/venv environment, then set:

   .. code-block:: bash

      export MOCKDOCK_MOLSKILL_PYTHON=/path/to/molskill-env/bin/python

3. **STOPLIGHT** (GitHub-only standalone repository):

   Clone `jimmyjbling/Stoplight <https://github.com/jimmyjbling/Stoplight>`_, install its ``requirements.txt`` in a dedicated environment, and set:

   .. code-block:: bash

      export MOCKDOCK_STOPLIGHT_DIR=/path/to/Stoplight
      export MOCKDOCK_STOPLIGHT_PYTHON=/path/to/stoplight-env/bin/python

Cache & Scratch Directory
-------------------------

**mockdock** caches global resources (such as downloaded ChEMBL bioactivity datasets and custom AutoGrid files) in ``~/.mockdock/`` by default. Override this location with:

.. code-block:: bash

   export MOCKDOCK_CACHE_DIR=/path/to/shared/mockdock_cache
