"""
AceGen-REINVENT x mockdock Benchmark Evaluation
=============================================
Runs AceGen's REINVENT algorithm against the mockdock benchmarks.

mockdock-specific adaptations:
  - Scoring via MDOracle (docking-based, fragment-constrained).
  - Fragment conditioning: the benchmark's required fragment is converted to a
    PromptSMILES scaffold, forcing the model to generate fragment-containing
    molecules throughout training.
  - Initial compounds: the lowest-quartile bioactivity compounds from ChEMBL
    are pre-scored through the oracle before the RL loop begins. This warms up
    the docking infrastructure and establishes baseline docking data.
  - Experience replay: REINVENT includes a prioritised replay buffer that
    accumulates high-reward generated molecules during training.
"""

from __future__ import annotations

# ── Algorithm identity (only these three lines change between algorithm folders) ──
ALGORITHM = "reinvent"  # identifies this experiment in outputs/logs
SCRIPT_NAME = "reinvent"  # subfolder name under acegen-open/scripts/
FUNCTION_NAME = "run_reinvent"  # callable inside that script

import importlib.util
import logging
import os
import pathlib
import sys

import click
import torch
import yaml
from omegaconf import OmegaConf, open_dict

from mockdock import MDOracle

EXPS_ROOT = pathlib.Path(__file__).resolve().parent.parent
if str(EXPS_ROOT) not in sys.path:
    sys.path.insert(0, str(EXPS_ROOT))

from common.acegen_warmup import warmstart_acegen_model
from common.warmup import select_initial_compounds

logging.basicConfig(
    level=logging.INFO,
    format="[%(asctime)s] %(levelname)s %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger(__name__)

SCRIPT_DIR = pathlib.Path(__file__).resolve().parent
ACEGEN_ROOT = (
    SCRIPT_DIR.parents[2] / "acegen-open"
)  # benchmark/exps/<folder>/../../../acegen-open
BENCHMARKS = ["DPP4", "CHK1", "ITK", "PEPCK", "TTK", "VEGFR2", "PptT"]


# ── Interface bridge ──────────────────────────────────────────────────────────


class MDTask:
    """Adapts MDOracle to the (smiles: list) -> list[float] interface
    that AceGen algorithm functions expect, with a .finished property."""

    def __init__(self, oracle: MDOracle):
        self.oracle = oracle
        self.name = f"mockdock_{oracle.benchmark_name}"

    @property
    def finished(self) -> bool:
        return self.oracle.status != "active"

    def __call__(self, smiles: list) -> list:
        scores_dict = self.oracle.score(smiles)
        return [float(scores_dict.get(smi, 0.0)) for smi in smiles]


# ── Initial compound warmup ───────────────────────────────────────────────────


def warmup_oracle(oracle: MDOracle, output_dir: pathlib.Path, n: int = 25) -> None:
    """Pre-score a small set of initial compounds to warm up docking and
    establish baseline data.  Uses at most *n* oracle calls."""
    initial_df = oracle.get_initial_compounds()
    if initial_df.is_empty():
        log.info("No initial compounds available for warmup.")
        return

    smiles_col = "canonical_smiles"
    subset = initial_df.head(n)
    smiles_list = subset[smiles_col].to_list()

    if "score" in subset.columns:
        log.info(
            "Using pre-computed docking scores for %d warmup compounds.",
            len(smiles_list),
        )
        scores = {
            row["canonical_smiles"]: row["score"]
            for row in subset.iter_rows(named=True)
        }
    else:
        log.info("Warming up oracle with %d initial compounds …", len(smiles_list))
        scores = oracle.score(smiles_list)

    nonzero = sum(1 for v in scores.values() if v > 0)
    log.info("Warmup complete: %d/%d compounds scored > 0.", nonzero, len(smiles_list))

    # Save warmup results alongside the main outputs
    warmup_csv = output_dir / "initial_compounds_warmup.csv"
    with open(warmup_csv, "w") as fh:
        fh.write("smiles,score\n")
        for smi, score in scores.items():
            fh.write(f"{smi},{score}\n")
    log.info("Warmup results saved to %s", warmup_csv)


# ── Algorithm import ──────────────────────────────────────────────────────────


def _import_algorithm_fn(acegen_root: pathlib.Path):
    """Import the algorithm function from the acegen-open scripts directory."""
    script_path = acegen_root / "scripts" / SCRIPT_NAME / f"{SCRIPT_NAME}.py"
    if not script_path.exists():
        raise FileNotFoundError(
            f"AceGen script not found: {script_path}\n"
            f"Make sure acegen-open is at {acegen_root}"
        )
    # Use unique module name to avoid conflicts when importing multiple scripts.
    spec = importlib.util.spec_from_file_location(
        f"_acegen_{ALGORITHM}_script", script_path
    )
    module = importlib.util.module_from_spec(spec)
    _saved_cwd = os.getcwd()
    spec.loader.exec_module(module)  # executes module-level os.chdir("/tmp")
    os.chdir(_saved_cwd)  # restore immediately
    return getattr(module, FUNCTION_NAME)


# ── Config builder ────────────────────────────────────────────────────────────


def _build_cfg(
    base_cfg, benchmark: str, seed: int, budget: int, output_dir: pathlib.Path
):
    """Merge base config with per-run dynamic values."""
    import datetime

    ts = datetime.datetime.now().strftime("%Y_%m_%d_%H%M%S")
    save_dir = str(output_dir / f"{ALGORITHM}_{benchmark}_{ts}")
    os.makedirs(save_dir, exist_ok=True)

    with open_dict(base_cfg):
        base_cfg.seed = seed
        base_cfg.total_smiles = budget
        base_cfg.log_dir = str(output_dir)
        base_cfg.save_dir = save_dir
        base_cfg.experiment_name = f"mockdock_{benchmark}"
        base_cfg.agent_name = ALGORITHM
        base_cfg.logger_backend = None

    # Persist config snapshot for reproducibility
    with open(pathlib.Path(save_dir) / "config.yaml", "w") as fh:
        yaml.dump(
            OmegaConf.to_container(base_cfg, resolve=True), fh, default_flow_style=False
        )

    return base_cfg


# ── Single benchmark run ──────────────────────────────────────────────────────


def run_benchmark(
    benchmark: str,
    budget: int,
    seed: int,
    outputs_root: pathlib.Path,
    acegen_root: pathlib.Path,
    n_warmup: int,
    warmup_epochs: int,
    warmup_lr: float,
    clip_reward_upper_bound: bool,
    run_parent: pathlib.Path,
    require_pose_rmsd: bool | None = None,
):
    log.info("=" * 60)
    log.info(" Benchmark : %s", benchmark)
    log.info(" Algorithm : %s", ALGORITHM)
    log.info(" Budget    : %d", budget)
    log.info(" Seed      : %d", seed)
    log.info("=" * 60)

    output_dir = outputs_root / benchmark
    output_dir.mkdir(parents=True, exist_ok=True)

    # ── Oracle ────────────────────────────────────────────────────────────────
    # Each benchmark gets its own subdirectory inside the shared run_parent folder.
    benchmark_run_dir = run_parent / benchmark
    benchmark_run_dir.mkdir(parents=True, exist_ok=True)
    oracle = MDOracle(
        benchmark,
        budget=budget,
        run_dir=benchmark_run_dir,
        clip_reward_upper_bound=clip_reward_upper_bound,
        require_pose_rmsd=require_pose_rmsd,
    )
    log.info("Run directory: %s", oracle.run_dir)

    # ── Initial compound warmup ────────────────────────────────────────────────
    warmup_compounds = select_initial_compounds(
        oracle, n_warmup=n_warmup, output_dir=output_dir
    )

    remaining = oracle.budget_remaining
    log.info("Oracle budget remaining after warmup: %d", remaining)

    # ── Load config ────────────────────────────────────────────────────────────
    config_path = SCRIPT_DIR / "config.yaml"
    cfg = OmegaConf.load(config_path)
    if warmup_compounds and warmup_epochs > 0:
        warmup_model = warmstart_acegen_model(
            base_model_name=cfg.model,
            warmup_compounds=warmup_compounds,
            output_dir=output_dir,
            benchmark=benchmark,
            epochs=warmup_epochs,
            lr=warmup_lr,
            seed=seed,
        )
        with open_dict(cfg):
            cfg.model = warmup_model
    cfg = _build_cfg(cfg, benchmark, seed, remaining, output_dir)

    # ── Fragment conditioning via oracle.fragment_smiles_with_dummies ────────
    if oracle.fragment_smiles_with_dummies:
        log.info(
            "Fragment SMILES with dummies: %s", oracle.fragment_smiles_with_dummies
        )
        # promptsmiles recognises bare `*` and `(*)` but not `[*]`; normalise here.
        promptsmiles_smi = oracle.fragment_smiles_with_dummies.replace("[*]", "*")
        if promptsmiles_smi != oracle.fragment_smiles_with_dummies:
            log.info("Normalised for PromptSMILES: %s", promptsmiles_smi)
        with open_dict(cfg):
            cfg.promptsmiles = promptsmiles_smi
    else:
        log.warning(
            "fragment_smiles_with_dummies not set for %s — running without scaffold conditioning. "
            "Add it to mockdock/configs/%s.yaml to enable PromptSMILES.",
            benchmark,
            benchmark,
        )

    # ── Import algorithm function ──────────────────────────────────────────────
    run_fn = _import_algorithm_fn(acegen_root)

    # ── Run RL training ────────────────────────────────────────────────────────
    from acegen.script_helpers import set_seed

    set_seed(seed)

    import time

    task = MDTask(oracle)
    log.info("Starting %s RL loop …", ALGORITHM)
    t0 = time.time()
    try:
        run_fn(cfg, task)
    finally:
        total_time = time.time() - t0
        oracle_time = oracle._total_prep_time + oracle._total_dock_time + oracle._total_analysis_time
        total_gen_time_sec = max(0.0, total_time - oracle_time)
        n_gen = max(1, len(oracle.results_df))
        
        try:
            oracle.export_top_poses(n=10)
        except Exception as exc:
            log.warning("Could not export top poses: %s", exc)
        oracle.save_metrics(
            extra={
                "model": f"acegen-{ALGORITHM}",
                "seed": seed,
                "total_generation_time_sec": total_gen_time_sec,
                "n_generated_ligands": n_gen,
            }
        )
        log.info(
            "Benchmark %s complete. Budget used: %d/%d, rounds: %d",
            benchmark,
            oracle.budget_used,
            oracle.max_budget,
            oracle.generation_round,
        )
    torch.cuda.empty_cache()


# ── CLI ────────────────────────────────────────────────────────────────────────


@click.command()
@click.option(
    "--benchmark",
    "benchmarks",
    multiple=True,
    type=click.Choice(BENCHMARKS, case_sensitive=False),
    help="Benchmark(s) to run. Defaults to all configured benchmarks.",
)
@click.option(
    "--budget",
    default=1000,
    show_default=True,
    help="Maximum oracle (docking) calls per benchmark.",
)
@click.option("--seed", default=0, show_default=True, help="Random seed.")
@click.option(
    "--out",
    default=None,
    help="Output directory root. Defaults to <script_dir>/outputs.",
)
@click.option(
    "--acegen-root",
    default=None,
    help="Path to the acegen-open repository. Auto-detected if not given.",
)
@click.option(
    "--n-warmup",
    default=25,
    show_default=True,
    help="Number of initial compounds to use for supervised warm-start (0 to skip).",
)
@click.option(
    "--warmup-epochs",
    default=5,
    show_default=True,
    type=int,
    help="Number of supervised NLL warm-start epochs on initial compounds (0 to skip).",
)
@click.option(
    "--warmup-lr",
    default=1e-4,
    show_default=True,
    type=float,
    help="Learning rate for supervised warm-start on initial compounds.",
)
@click.option(
    "--run-dir",
    default=None,
    help="Parent directory for all benchmark outputs. Defaults to <script_dir>/run_<timestamp>.",
)
@click.option(
    "--clip-reward-upper-bound/--no-clip-reward-upper-bound",
    default=True,
    show_default=True,
    help="Cap reward_score at 1.0 (minimum 0.0 is always enforced).",
)
@click.option(
    "--require-pose-rmsd/--no-require-pose-rmsd",
    default=None,
    help="Gate rewards by fragment pose RMSD (defaults to benchmark config if not set).",
)
def main(
    benchmarks,
    budget,
    seed,
    out,
    acegen_root,
    n_warmup,
    warmup_epochs,
    warmup_lr,
    run_dir,
    clip_reward_upper_bound,
    require_pose_rmsd,
):
    """Run AceGen-REINVENT against mockdock benchmarks."""
    import datetime

    benchmarks = list(benchmarks) if benchmarks else BENCHMARKS
    outputs_root = pathlib.Path(out) if out else SCRIPT_DIR / "outputs"
    outputs_root.mkdir(parents=True, exist_ok=True)
    acegen_path = pathlib.Path(acegen_root) if acegen_root else ACEGEN_ROOT

    if not acegen_path.exists():
        raise SystemExit(
            f"acegen-open not found at {acegen_path}. "
            "Pass --acegen-root or ensure it is at the expected location."
        )

    # Create a single timestamped parent directory shared across all benchmarks.
    # Layout: run_<timestamp>/<BENCHMARK>/poses/, results_full.csv, results.yaml, …
    if run_dir is not None:
        run_parent = pathlib.Path(run_dir)
    else:
        ts = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
        run_parent = SCRIPT_DIR / f"run_{ts}"
    run_parent.mkdir(parents=True, exist_ok=True)
    log.info("Run parent       : %s", run_parent)

    log.info("acegen-open root : %s", acegen_path)
    log.info("Benchmarks       : %s", benchmarks)
    log.info("Output root      : %s", outputs_root)
    log.info("Clip upper bound : %s", clip_reward_upper_bound)

    for bm in benchmarks:
        run_benchmark(
            benchmark=bm,
            budget=budget,
            seed=seed,
            outputs_root=outputs_root,
            acegen_root=acegen_path,
            n_warmup=n_warmup,
            warmup_epochs=warmup_epochs,
            warmup_lr=warmup_lr,
            clip_reward_upper_bound=clip_reward_upper_bound,
            run_parent=run_parent,
            require_pose_rmsd=require_pose_rmsd,
        )

    log.info("All benchmarks complete.")


if __name__ == "__main__":
    main()
