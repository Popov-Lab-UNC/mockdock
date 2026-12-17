# Paper Baseline Experiment Runners

This directory contains the reference experiment runners used to evaluate the nine chemical language models (CLMs) in the MOCKDOCK paper:

- **ACEGEN** (`acegen-a2c`, `acegen-ahc`, `acegen-ppo`, `acegen-ppod`, `acegen-reinforce`, `acegen-reinvent`): Autoregressive RL with PromptSMILES fragment conditioning.
- **LibINVENT** (`libinvent`): Reaction-based scaffold decoration via REINVENT4.
- **GenMol** (`genmol`): Masked discrete diffusion model.
- **InVirtuoGen** (`invirtuogen`): Continuous-time discrete flow model.

Each subdirectory contains a `run.py` entrypoint (and model-specific configuration/plugin files). Install the respective generative model in its own environment alongside `mockdock`, then run `python exps/<model>/run.py --help` for CLI options.

After running experiments, evaluate individual runs or aggregate replicates across targets using `mockdock eval` / `mockdock aggregate` (or `MDEvaluator` in Python).
