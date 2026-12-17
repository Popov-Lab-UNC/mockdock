# Standard library imports
import json
import math
import os
import tempfile
import time
from pathlib import Path

# Third-party imports
import polars as pl
from rdkit import Chem

# Local imports
from .analysis import DockingAnalyzer
from .docking import AutoDockGPUOracle
from .filters import MDFilters
from .ligand_prep import LigandPreparer
from .loader import BenchmarkLoader
from .utils import (
    check_2d_match,
    detect_gpus,
    effective_cpu_count,
    resolve_backend,
    standardize_smiles,
)

# ReceptorPreparer (requires prody) is imported lazily below — only needed
# when no pre-built grid is found.


class MDOracle:
    """
    mockdock Oracle — Fragment-Constrained Generative Model Benchmark.

    Provides a standardized interface for benchmarking generative models
    against specific protein-ligand systems using fragment-constrained docking.
    """

    def __init__(
        self,
        benchmark_name: str,
        budget: int = 1000,
        docking_backend: str = "autodock_gpu",
        clip_reward_upper_bound: bool | None = None,
        require_pose_rmsd: bool | None = None,
        scratch_dir: str | Path | None = None,
        run_dir: str | Path | None = None,
        n_cpus: int | None = None,
        n_gpus: int | None = None,
        adgpu_executable: str | None = None,
        model: str | None = None,
        fragment_smiles: str | None = None,
        overwrite: bool = False,
    ):
        """
        Initialize the oracle for a specific benchmark.

        Args:
            benchmark_name: Name of the benchmark (e.g. 'CHK1', 'DPP4', 'ITK',
                'PEPCK', 'TTK', 'VEGFR2'). Run MDOracle.list_benchmarks() for
                the full list.
            budget: Total number of compounds allowed to be scored.
            docking_backend: Backend to use ('autodock_gpu' or 'auto').
            clip_reward_upper_bound: Whether to cap reward_score at 1.0.
                A minimum of 0.0 is always enforced. If None, use the benchmark
                config value (defaults to True in config loader).
            require_pose_rmsd: Whether to gate rewards by fragment pose RMSD.
                If None, use the benchmark config value.
            scratch_dir: Directory to store persistent cache assets (grids,
                bioactivity data). Defaults to ~/.mockdock.
            run_dir: Directory for this run's outputs (docking results, live CSV,
                metrics, top poses). Defaults to ./run_<timestamp>/ in CWD.
            n_cpus: Number of CPUs for parallel operations. Autodetected if None.
            n_gpus: Number of GPUs for docking. Autodetected if None.
        """
        # ── Public state ──────────────────────────────────────────────
        self.benchmark_name = benchmark_name
        self.max_budget = budget
        self.budget_used = 0
        self._generation_round = 0
        self.n_cpus = n_cpus or effective_cpu_count()
        self.n_gpus = n_gpus if n_gpus is not None else detect_gpus()
        self.results_df = pl.DataFrame()
        self._results_list: list[dict] = []  # accumulates all results for TOML output
        # Timing accumulators
        self._total_prep_time = 0.0
        self._total_dock_time = 0.0
        self._total_analysis_time = 0.0
        self._n_prepped = 0
        self._n_docked = 0

        # ── Backend settings (private) ────────────────────────────────
        self._docking_backend = docking_backend
        self._resolved_backend = None
        self._backend_config = {
            "adgpu_executable": adgpu_executable
            or os.environ.get("ADGPU_EXECUTABLE", AutoDockGPUOracle.DEFAULT_ADGPU_EXECUTABLE),
            "n_poses": 10,
        }

        # ── Load config & bioactivity ──────────────────────────────────
        self._model = model
        self._loader = BenchmarkLoader(benchmark_name, scratch_dir=scratch_dir)
        if fragment_smiles is not None:
            self._fragment_smiles = fragment_smiles
        elif hasattr(self._loader, "get_fragment_smiles"):
            self._fragment_smiles = self._loader.get_fragment_smiles(model)
        else:
            self._fragment_smiles = getattr(self._loader, "fragment_smiles", "")
        self._filters = MDFilters(active_rulesets=["PAINS", "BMS"])
        self._clip_reward_upper_bound = (
            self._loader.clip_reward_upper_bound
            if clip_reward_upper_bound is None
            else bool(clip_reward_upper_bound)
        )
        self._require_pose_rmsd = (
            self._loader.require_pose_rmsd if require_pose_rmsd is None else bool(require_pose_rmsd)
        )

        # ── Directory layout (all private) ────────────────────────────
        # scratch_dir: persistent CACHE for pre-built receptor grids.
        # run_dir: all per-run outputs (poses, CSVs, YAML, metrics, SDF).
        _default_cache = os.environ.get("MOCKDOCK_CACHE_DIR")
        _scratch = (
            Path(scratch_dir).resolve()
            if scratch_dir
            else Path(_default_cache).resolve()
            if _default_cache
            else Path.home() / ".mockdock"
        )
        _pkg = Path(__file__).parent
        self._pkg_grids_dir = _pkg / "grids"
        self._grids_base_dir = _scratch / "grids"
        self._grid_dir = self._grids_base_dir / self.structure_id
        # Lazy: cache dirs are created only when actually needed (before first ChEMBL
        # fetch or grid generation) so that a fresh install with pre-built grids and
        # bundled bioactivity data never creates directories unnecessarily.

        # ── Timestamped run directory ──────────────────────────────────
        # This is the visible output directory for all run-specific artifacts.
        # Unlike scratch_dir (which is a persistent cache), run_dir lives in the
        # user's current working directory so it is easy to find.
        if run_dir is not None:
            self._run_dir = Path(run_dir).resolve()
        else:
            timestamp = time.strftime("%Y%m%d_%H%M%S")
            candidate = Path.cwd() / f"run_{timestamp}"
            idx = 1
            while candidate.exists() and not overwrite:
                candidate = Path.cwd() / f"run_{timestamp}_{idx}"
                idx += 1
            self._run_dir = candidate

        status_file = self._run_dir / "status.json"
        results_file = self._run_dir / "results.csv"
        if not overwrite and (status_file.exists() or results_file.exists()):
            raise FileExistsError(
                f"Run directory '{self._run_dir}' already contains status.json or results.csv "
                f"from a previous run. Pass overwrite=True to overwrite."
            )

        self._run_dir.mkdir(parents=True, exist_ok=True)
        self._results_dir = self._run_dir / "poses"
        self._results_dir.mkdir(parents=True, exist_ok=True)

        if overwrite:
            for fname in [
                "results.csv",
                "results.toml",
                "eval_metrics.json",
                "status.json",
                "metrics.json",
            ]:
                stale = self._run_dir / fname
                if stale.exists():
                    stale.unlink()
            if self._results_dir.exists():
                for stale in self._results_dir.glob("*"):
                    if stale.is_file() and stale.suffix.lower() in [".dlg", ".pdbqt"]:
                        stale.unlink()

        print(f"[mockdock] Run directory: {self._run_dir}")

        # ── Lazy-initialised components (private) ─────────────────────
        self._docking_oracle = None
        self._ligand_preparer = None
        self._docking_analyzer = None

        # Write initial status.json with zeroed counters
        self._write_status()

    # ──────────────────────────────────────────────────────────────────
    # Public API
    # ──────────────────────────────────────────────────────────────────

    @property
    def run_dir(self) -> Path:
        """Timestamped run directory for this oracle session."""
        return self._run_dir

    @property
    def generation_round(self) -> int:
        """Number of score() batch calls made so far (i.e., generation rounds)."""
        return self._generation_round

    @property
    def fragment_smiles(self) -> str:
        """Fragment SMILES that every submitted molecule must contain."""
        return self._fragment_smiles

    @property
    def fragment_smiles_with_dummies(self) -> str | None:
        """Fragment SMILES with (*) dummy attachment point(s) for PromptSMILES
        scaffold decoration.  Returns None if not yet set in the benchmark config TOML."""
        return self._loader.fragment_smiles_with_dummies

    @property
    def libinvent_scaffold_with_dummies(self) -> str | None:
        """LibInvent-specific scaffold with two attachment points when needed."""
        return self._loader.libinvent_scaffold_with_dummies

    @property
    def config(self) -> dict:
        """Key benchmark configuration parameters."""
        return {
            "rmsd_threshold": self._loader.rmsd_threshold,
            "require_fragment_match": self._loader.require_fragment_match,
            "require_pose_rmsd": self._require_pose_rmsd,
            "filter_during_optimization": self._loader.filter_during_optimization,
            "clip_reward_upper_bound": self._clip_reward_upper_bound,
            "low_score": self._loader.low_score,
            "high_score": self._loader.high_score,
        }

    @property
    def status(self) -> str:
        return "finished" if self.budget_used >= self.max_budget else "active"

    @property
    def budget_remaining(self) -> int:
        return max(0, self.max_budget - self.budget_used)

    @property
    def require_pose_rmsd(self) -> bool:
        """Whether fragment pose RMSD gating is enforced."""
        if hasattr(self, "_require_pose_rmsd"):
            return self._require_pose_rmsd
        return getattr(self._loader, "require_pose_rmsd", True)

    @require_pose_rmsd.setter
    def require_pose_rmsd(self, value: bool) -> None:
        self._require_pose_rmsd = bool(value)

    @property
    def rmsd_threshold(self) -> float:
        """RMSD threshold for pose validity."""
        return self._loader.rmsd_threshold

    @property
    def ligand_resname(self) -> str | None:
        """Residue name of the reference ligand."""
        return self._loader.ligand_resname

    @property
    def structure_id(self) -> str:
        """Structure ID (or PDB ID) of the benchmark system."""
        return self._loader.structure_id

    def set_backend_config(self, **kwargs):
        """Override default backend settings (e.g. n_poses)."""
        self._backend_config.update(kwargs)

    @classmethod
    def list_benchmarks(cls) -> list[str]:
        """Return all canonical benchmark names bundled with the mockdock package."""
        return BenchmarkLoader.list_benchmarks()

    def get_initial_compounds(self) -> pl.DataFrame:
        """
        Retrieve the initial compound set (lowest-quartile bioactivity).
        These are provided to the generative model as starting points.
        """
        initial_df = self._loader.get_initial_compounds()
        if initial_df.is_empty():
            return initial_df

        has_score = "score" in initial_df.columns
        print(
            f"[mockdock] Prepared {len(initial_df)} initial compounds"
            + (" [pre-computed docking scores available]" if has_score else "")
        )
        return initial_df

    def get_validation_compounds(self) -> pl.DataFrame:
        """
        Retrieve the validation compound set (above-lowest-quartile bioactivity).
        These are used to evaluate oracle performance.
        """
        validation_df = self._loader.get_validation_compounds()
        if validation_df.is_empty():
            return validation_df

        print(f"[mockdock] Prepared {len(validation_df)} validation compounds")
        return validation_df

    def evaluate(self, **kwargs) -> dict:
        """
        Compute post-hoc evaluation metrics for this oracle run.

        Delegates to ``MDEvaluator.from_oracle(self, **kwargs).compute_metrics()``.
        """
        from .evaluator import MDEvaluator

        return MDEvaluator.from_oracle(self, **kwargs).compute_metrics()

    def score(self, smiles_list: list[str]) -> dict[str, float]:
        """Dock a list of SMILES and return normalised scores."""
        self._generation_round += 1
        if self.budget_used >= self.max_budget:
            print("[mockdock] Oracle budget exhausted.")
            # Keep complete accounting: even after budget exhaustion, record
            # every model-emitted SMILES so results.csv remains a full audit log.
            exhausted_rows = []
            for smi in smiles_list:
                r = self._create_skipped_result(smi, "budget_exhausted", smi)
                r["oracle_call"] = None
                exhausted_rows.append(r)
            self._update_results_df(exhausted_rows)
            return {smi: 0.0 for smi in smiles_list}

        self._ensure_components()

        # 1. Budget cap (maintain original order)
        available_budget = self.max_budget - self.budget_used
        process_smiles = smiles_list[:available_budget]
        out_of_budget_smiles = smiles_list[available_budget:]

        # 2. Pre-filter and standardize while preserving original SMILES
        # valid_tasks: list of (slot_idx, canonical, original)
        # skipped_results: list of (slot_idx, result_dict)
        process_slots = list(enumerate(process_smiles))
        valid_tasks, skipped_results = self._filter_smiles(process_slots)

        final_scores = {smi: 0.0 for smi in smiles_list}

        if valid_tasks:
            # 3. Preparation and Docking
            with tempfile.TemporaryDirectory(prefix="mockdock_prep_") as tmp_dir:
                temp_path = Path(tmp_dir)
                process_canonicals = [t[1] for t in valid_tasks]
                docking_tasks = self._prepare_ligands(process_canonicals, temp_path)

                # Run docking (accepts list[dict], returns list[dict])
                docking_raw_results = self._run_docking(docking_tasks)

                # 4. Analysis
                scores_dict, batch_results = self._analyze_results(valid_tasks, docking_raw_results)
                final_scores.update(scores_dict)

            in_budget_results = sorted(
                skipped_results + batch_results, key=lambda x: x.get("slot_index", 0)
            )
        else:
            in_budget_results = sorted(skipped_results, key=lambda x: x.get("slot_index", 0))

        # Stamp oracle_call for in-budget rows
        for i, r in enumerate(in_budget_results):
            r["oracle_call"] = self.budget_used + 1 + i

        # Budget exhausted rows (oracle_call is None)
        exhausted_results = []
        for smi in out_of_budget_smiles:
            r = self._create_skipped_result(smi, "budget_exhausted", smi)
            r["oracle_call"] = None
            exhausted_results.append(r)

        # 5. Finalize round
        self.budget_used += len(process_smiles)
        n_valid = len(valid_tasks)
        print(
            f"[mockdock] Round {self._generation_round}: processed {len(process_smiles)} molecules "
            f"({n_valid} passed pre-dock filters) (budget {self.budget_used}/{self.max_budget})"
        )
        self._update_results_df(in_budget_results + exhausted_results)

        return final_scores

    def _filter_smiles(self, process_slots: list[tuple[int, str]] | list[str]):
        """Standardize and filter SMILES based on validity and 2D constraint."""
        valid_tasks = []  # list of (slot_idx, canonical, original)
        skipped_results = []  # list of dicts

        for idx, item in enumerate(process_slots):
            if isinstance(item, tuple):
                slot_idx, smi = item
            else:
                slot_idx, smi = idx, item

            canonical = standardize_smiles(smi)
            if canonical is None:
                r = self._create_skipped_result(smi, "invalid_molecule", smi)
                r["slot_index"] = slot_idx
                skipped_results.append(r)
                continue

            mol = Chem.MolFromSmiles(canonical)
            if mol is None:
                r = self._create_skipped_result(smi, "invalid_molecule", smi)
                r["slot_index"] = slot_idx
                skipped_results.append(r)
                continue

            if self._loader.require_fragment_match and not check_2d_match(
                mol, self._docking_analyzer.fragment_mol
            ):
                r = self._create_skipped_result(canonical, "failed_2d_match", smi)
                r["slot_index"] = slot_idx
                skipped_results.append(r)
            elif self._loader.filter_during_optimization and not self._filters.passes(mol):
                r = self._create_skipped_result(canonical, "failed_medchem_filter", smi)
                r["slot_index"] = slot_idx
                skipped_results.append(r)
            else:
                valid_tasks.append((slot_idx, canonical, smi))

        return valid_tasks, skipped_results

    def _create_skipped_result(
        self, smiles: str, reason: str, original_smiles: str | None = None
    ) -> dict:
        return {
            "smiles": smiles,
            "original_smiles": original_smiles or smiles,
            "docking_score": float("nan"),
            "norm_score": 0.0,
            "reward_score": 0.0,
            "valid_pose_found": False,
            "dlg_path": None,
            "best_any_score": float("nan"),
            "skip_reason": reason,
            "n_conformers": 0,
        }

    def _prepare_ligands(self, smiles_list: list[str], tmp_dir: Path) -> list[dict]:
        t0 = time.time()
        # Returns list of {'smiles': str, 'pdbqt_paths': [Path]}
        tasks = self._ligand_preparer.prepare_batch(smiles_list, tmp_dir)
        self._total_prep_time += time.time() - t0
        self._n_prepped += len(smiles_list)
        return tasks

    def _run_docking(self, docking_tasks: list[dict]) -> list[dict]:
        t0 = time.time()
        results = self._docking_oracle.dock_batch(docking_tasks, chunk_idx=self.budget_used)
        self._total_dock_time += time.time() - t0
        self._n_docked += len(docking_tasks)
        return results

    def _analyze_results(self, process_tasks, raw_results):
        t0 = time.time()
        batch_results = []
        final_scores_list = []

        for task_idx, task in enumerate(process_tasks):
            if len(task) == 3:
                slot_idx, canonical, original = task
            else:
                slot_idx, canonical, original = task_idx, task[0], task[1]

            task_results = raw_results[task_idx]

            best_valid, valid_pose_found, best_any, best_dlg, best_pose_idx = (
                self._filter_poses_for_molecule(canonical, task_results)
            )

            skip_reason = None
            if len(task_results) == 0:
                skip_reason = "failed_ligand_prep"
            elif math.isnan(best_any):
                skip_reason = "failed_docking"
            elif math.isnan(best_valid) and self.require_pose_rmsd:
                skip_reason = "failed_rmsd"

            norm_score = 0.0
            # With require_pose_rmsd, reward only if a pose exists under the RMSD cap.
            rmsd_reward_ok = (not self.require_pose_rmsd) or (
                skip_reason != "failed_rmsd" and valid_pose_found and math.isfinite(best_valid)
            )
            if (
                rmsd_reward_ok
                and valid_pose_found
                and math.isfinite(best_valid)
                and self._loader.low_score is not None
                and self._loader.high_score is not None
            ):
                denom = self._loader.low_score - self._loader.high_score
                if abs(denom) > 1e-6:
                    norm_score = (self._loader.low_score - best_valid) / denom
                else:
                    norm_score = 1.0 if best_valid <= self._loader.high_score else 0.0

            clip_reward_upper_bound = getattr(self, "_clip_reward_upper_bound", True)
            reward_score = (
                min(max(norm_score, 0.0), 1.0) if clip_reward_upper_bound else max(norm_score, 0.0)
            )
            final_scores_list.append((original, reward_score))
            batch_results.append(
                {
                    "smiles": canonical,
                    "original_smiles": original,
                    "docking_score": best_valid,
                    "norm_score": norm_score,
                    "reward_score": reward_score,
                    "valid_pose_found": valid_pose_found,
                    "dlg_path": best_dlg,
                    "pose_index": best_pose_idx,
                    "best_any_score": best_any,
                    "skip_reason": skip_reason,
                    "n_conformers": len(task_results),
                    "slot_index": slot_idx,
                }
            )

        self._total_analysis_time += time.time() - t0
        # Return dict of original -> score.
        # Note: if input had duplicates, the last score for that SMILES will be in the dict.
        # This is usually what models expect.
        return dict(final_scores_list), batch_results

    def _filter_poses_for_molecule(self, smiles: str, states: list[dict]):
        best_valid = float("nan")
        best_any = float("nan")
        best_dlg = None
        best_pose_idx = -1
        valid_pose_found = False

        for state in states:
            dlg_path = state["dlg_path"]
            if not dlg_path:
                continue
            best_v, passed, _, best_a, _, best_v_idx, best_a_idx = (
                self._docking_analyzer.filter_poses_by_rmsd(dlg_path)
            )
            if math.isnan(best_any) or best_a < best_any:
                best_any = best_a

            if passed:
                valid_pose_found = True

            if self.require_pose_rmsd:
                if passed:
                    if math.isnan(best_valid) or best_v < best_valid:
                        best_valid = best_v
                        best_dlg = str(dlg_path)
                        best_pose_idx = best_v_idx
            else:
                if not math.isnan(best_a):
                    if math.isnan(best_valid) or best_a < best_valid:
                        best_valid = best_a
                        best_dlg = str(dlg_path)
                        best_pose_idx = best_a_idx

        return best_valid, valid_pose_found, best_any, best_dlg, best_pose_idx

    def export_top_poses(
        self,
        n: int = 10,
        output_path: str | Path | None = None,
    ) -> Path:
        """
        Export the top-N docked poses as a single SDF file.
        Uses DockingAnalyzer (meeko) to extract real docked coordinates from DLG/PDBQT.

        Args:
            n: Number of top molecules to export.
            output_path: Path for the SDF. Defaults to run_dir/top_{n}_poses.sdf.

        Returns:
            Path to the written SDF file.
        """
        if self.results_df.is_empty():
            raise RuntimeError("No results to export.")
        if output_path is None:
            output_path = self._run_dir / f"{self.benchmark_name}_top_{n}_poses.sdf"
        else:
            output_path = Path(output_path)

        top_df = (
            self.results_df.filter(pl.col("skip_reason").is_null())
            .sort("reward_score", descending=True)
            .unique(subset=["smiles"], keep="first")
            .head(n)
        )
        self._ensure_components()
        self._docking_analyzer.save_best_poses_sdf(
            output_path=output_path,
            results_df=top_df,
            score_col="docking_score",
            dlg_col="dlg_path",
        )
        print(f"[mockdock] Exported top {n} poses to {output_path}")
        return output_path

    def fetch_poses(self, smiles: str | None = None, top_n: int = 10) -> list:
        """
        Return RDKit molecules with actual docked 3D coordinates.

        Args:
            smiles: If given, fetch poses only for this SMILES.
            top_n: Otherwise, return poses for the top-N scoring molecules.

        Returns:
            List of RDKit Mol objects with docked coordinates.
        """
        from meeko import PDBQTMolecule, RDKitMolCreate

        if self.results_df.is_empty():
            return []

        if smiles is not None:
            df = self.results_df.filter(pl.col("smiles") == smiles)
        else:
            df = (
                self.results_df.filter(pl.col("skip_reason").is_null())
                .sort("reward_score", descending=True)
                .unique(subset=["smiles"], keep="first")
                .head(top_n)
            )

        mols = []
        for row in df.filter(pl.col("dlg_path").is_not_null()).iter_rows(named=True):
            pose_file = Path(row["dlg_path"])
            if not pose_file.exists():
                continue
            try:
                is_dlg = pose_file.suffix.lower() == ".dlg"
                pdbqt_mol = PDBQTMolecule.from_file(str(pose_file), is_dlg=is_dlg, skip_typing=True)
                rdkit_mols = RDKitMolCreate.from_pdbqt_mol(pdbqt_mol)
                if rdkit_mols:
                    best = rdkit_mols[0]
                    best.SetProp("SMILES", row["smiles"])
                    best.SetProp("docking_score", str(row["docking_score"]))
                    best.SetProp("norm_score", str(row.get("norm_score", "")))
                    best.SetProp("reward_score", str(row.get("reward_score", "")))
                    mols.append(best)
            except Exception as e:
                print(f"[mockdock] fetch_poses: could not read {pose_file}: {e}")
        return mols

    def save_metrics(self, extra: dict | None = None) -> Path:
        """
        Save timing and performance metrics to metrics.json in the run directory.

        Args:
            extra: Additional key/value pairs to include (e.g. model name, seed).

        Returns:
            Path to the written metrics file.
        """
        n_total = len(self.results_df) if not self.results_df.is_empty() else 0
        n_generated_ligands = n_total
        avg_oracle_time_per_mol = (
            self._total_prep_time / max(1, self._n_prepped)
            + self._total_dock_time / max(1, self._n_docked)
            + self._total_analysis_time / max(1, self._n_docked)
        )
        total_generation_time = 0.0
        if extra and "total_generation_time_sec" in extra:
            total_generation_time = float(extra["total_generation_time_sec"])
        if extra and "n_generated_ligands" in extra:
            n_generated_ligands = int(extra["n_generated_ligands"])
        avg_generation_time = total_generation_time / max(1, n_generated_ligands)

        metrics: dict = {
            "benchmark": self.benchmark_name,
            "budget_used": self.budget_used,
            "budget_total": self.max_budget,
            "generation_rounds": self._generation_round,
            "n_molecules_total": int(n_total),
            "n_molecules_attempted": int(self._n_docked),
            "total_gen_time": round(total_generation_time, 2),
            "avg_gen_time_per_mol": round(avg_generation_time, 4),
            "total_eval_time": round(
                self._total_prep_time + self._total_dock_time + self._total_analysis_time,
                2,
            ),
            "avg_eval_time_per_mol": round(avg_oracle_time_per_mol, 4),
            "total_time": round(
                total_generation_time
                + self._total_prep_time
                + self._total_dock_time
                + self._total_analysis_time,
                2,
            ),
            "avg_time_per_mol": round(
                avg_generation_time + avg_oracle_time_per_mol,
                4,
            ),
        }
        if extra:
            metrics.update(extra)

        metrics_path = self._run_dir / "metrics.json"
        with open(metrics_path, "w") as f:
            json.dump(metrics, f, indent=2, default=str)
        print(f"[mockdock] Metrics saved to {metrics_path}")
        return metrics_path

    # ──────────────────────────────────────────────────────────────────
    # Private helpers
    # ──────────────────────────────────────────────────────────────────

    def _print_verbose_init(self):
        sep = "═" * 44
        print(f"[mockdock] {sep}")
        print(f"[mockdock] Benchmark: {self.benchmark_name}")
        print(f"[mockdock] Backend:   {self._resolved_backend.upper()}")
        print(f"[mockdock] Hardware:  {self.n_cpus} CPUs, {self.n_gpus} GPUs")
        print(f"[mockdock] {sep}")

    def _resolve_backend(self) -> str:
        """Resolve which docking backend to use."""
        return resolve_backend(
            requested_backend=self._docking_backend,
            n_gpus=self.n_gpus,
            adgpu_executable=self._backend_config.get("adgpu_executable", "adgpu"),
        )

    def _ensure_components(self):
        """Lazily initialise docking components and locate/build grid maps."""
        if self._docking_oracle is not None:
            return

        self._resolved_backend = self._resolve_backend()
        self._print_verbose_init()

        # Locate grid: package-bundled first, then scratch
        fld_files = []
        pkg_grid_dir = self._pkg_grids_dir / self.structure_id
        if pkg_grid_dir.exists():
            fld_files = list(pkg_grid_dir.glob("*.maps.fld"))
            if fld_files:
                self._grid_dir = pkg_grid_dir
                print(f"[mockdock] Using pre-built package grids for {self.structure_id}")

        if not fld_files:
            fld_files = list(self._grid_dir.glob("*.maps.fld"))
            if fld_files:
                print(f"[mockdock] Using scratch grids for {self.structure_id}")

        if not fld_files:
            print(
                f"[mockdock] No pre-built grid found — preparing receptor for {self.structure_id}..."
            )
            try:
                from .receptor import ReceptorPreparer
            except ImportError as e:
                raise ImportError(
                    "Receptor preparation requires 'prody', which is an optional dependency. "
                    "Install it with: pip install mockdock[receptor]  or  conda install -c conda-forge prody"
                ) from e
            # Lazily create the scratch grid dir before first write
            self._grid_dir.mkdir(parents=True, exist_ok=True)
            preparer = ReceptorPreparer(
                autogrid_executable="autogrid4",
                mk_prepare_receptor_executable="mk_prepare_receptor.py",
                reduce2_executable="mmtbx.reduce2",
            )
            fld_path = preparer.prepare_receptor_and_grid(
                self.structure_id,
                ligand_resname=self._loader.ligand_resname,
                output_dir=self._grids_base_dir / self.structure_id,
                allow_bad_res=True,
            )
        else:
            fld_path = fld_files[0]
            print(f"[mockdock] Using existing grids for {self.structure_id}: {fld_path.name}")

        # Analyzer
        ref_path = self._grid_dir / f"{self.structure_id}_ligand_corrected.sdf"
        if not ref_path.exists():
            ref_path = self._grid_dir / f"{self.structure_id}_ligand.pdb"
        self._docking_analyzer = DockingAnalyzer(
            reference_ligand_path=ref_path if ref_path.exists() else None,
            fragment_smiles=self.fragment_smiles,
            rmsd_threshold=self._loader.rmsd_threshold,
        )

        # Preparer
        self._ligand_preparer = LigandPreparer(n_cpus=self.n_cpus)

        # Docking oracle
        self._docking_oracle = AutoDockGPUOracle(
            receptor_file=fld_path,
            adgpu_executable=self._backend_config["adgpu_executable"],
            save_dir=self._results_dir,
            n_poses=self._backend_config["n_poses"],
            n_cpus=self.n_cpus,
            n_gpus=self.n_gpus,
        )

    def _update_results_df(self, new_results: list[dict]):
        """
        Append new results to the in-memory results DataFrame.

        We enforce a stable schema here so that Polars does not infer mismatched
        dtypes (e.g. `Null` for columns that are initially all None) across
        different batches, which would otherwise cause SchemaError on concat.

        All SMILES are recorded — including those skipped due to 2D fragment
        mismatch — so that post-hoc novelty/uniqueness analysis is possible.
        """
        if not new_results:
            return

        # Stamp every row with the current generation round and a global
        # generation index (monotonic across the full run).
        start_idx = len(self.results_df) + 1
        for i, row in enumerate(new_results):
            row.setdefault("generation_round", self._generation_round)
            row.setdefault("generation_index", start_idx + i)
            row.setdefault("reward_score", 0.0)
            row.setdefault("norm_score", row["reward_score"])

        # Stable schema for all result batches
        schema = {
            "smiles": pl.Utf8,
            "original_smiles": pl.Utf8,
            "docking_score": pl.Float64,
            "norm_score": pl.Float64,
            "reward_score": pl.Float64,
            "valid_pose_found": pl.Boolean,
            "dlg_path": pl.Utf8,
            "pose_index": pl.Int64,
            "best_any_score": pl.Float64,
            "skip_reason": pl.Utf8,
            "n_conformers": pl.Int64,
            "generation_round": pl.Int64,
            "generation_index": pl.Int64,
            "oracle_call": pl.Int64,
        }

        new_df = pl.DataFrame(new_results, schema=schema)

        if self.results_df.is_empty():
            self.results_df = new_df
        else:
            # Ensure existing frame matches the same schema; cast when necessary.
            self.results_df = self.results_df.cast(schema, strict=False)
            self.results_df = pl.concat([self.results_df, new_df])

        # Accumulate for TOML (kept separately so we don't re-serialize the whole DF)
        self._results_list.extend(new_results)

        self._flush_results()

    def _flush_results(self):
        """Write live-updating outputs to the run directory after every scored batch.

        Outputs:
          results.csv  — ALL scored SMILES in generation order (including
                              2D-mismatched/skipped), so post-hoc novelty/uniqueness
                              analysis works without any data loss.
          results.toml — Same data sorted by reward_score DESC, human-readable TOML.
          status.json  — Summary counters / best scores for live monitoring
        """
        if self.results_df.is_empty():
            return

        # ── CSV (all SMILES, generation order) ─────────────────────
        live_csv = self._run_dir / "results.csv"
        self.results_df.write_csv(live_csv)

        # ── TOML (all SMILES, sorted by reward_score DESC) ──────────
        sorted_results = sorted(
            self._results_list,
            key=lambda r: r.get("reward_score") or 0.0,
            reverse=True,
        )

        # Convert NaN / None to null-friendly values
        def _clean(v):
            if isinstance(v, float) and math.isnan(v):
                return None
            return v

        toml_lines = []
        for r in sorted_results:
            toml_lines.append("[[results]]")

            def _escape_str(s: str) -> str:
                return (
                    s.replace("\\", "\\\\")
                    .replace('"', '\\"')
                    .replace("\n", "\\n")
                    .replace("\r", "\\r")
                )

            toml_lines.append(f'smiles = "{_escape_str(r["smiles"])}"')

            orig_smiles = r.get("original_smiles")
            if orig_smiles is not None:
                toml_lines.append(f'original_smiles = "{_escape_str(orig_smiles)}"')
            else:
                toml_lines.append('original_smiles = ""')

            # Float values (with nan handling)
            for k in ["reward_score", "norm_score", "docking_score"]:
                val = _clean(r.get(k))
                if val is not None:
                    toml_lines.append(f"{k} = {val}")
                else:
                    toml_lines.append(f"{k} = nan")

            # Integer values
            for k in ["generation_round", "generation_index"]:
                val = r.get(k)
                if val is not None:
                    toml_lines.append(f"{k} = {int(val)}")
                else:
                    toml_lines.append(f"{k} = 0")

            call_val = r.get("oracle_call")
            if call_val is not None:
                toml_lines.append(f"oracle_call = {int(call_val)}")
            else:
                toml_lines.append("oracle_call = 0")

            # Boolean values
            val_pose = r.get("valid_pose_found")
            toml_lines.append(f"valid_pose_found = {'true' if val_pose else 'false'}")

            # String value
            reason = r.get("skip_reason")
            if reason is not None:
                toml_lines.append(f'skip_reason = "{_escape_str(reason)}"')
            else:
                toml_lines.append('skip_reason = ""')

            toml_lines.append("")

        toml_path = self._run_dir / "results.toml"
        with open(toml_path, "w") as f:
            f.write("\n".join(toml_lines))

        # ── Status JSON (summary for live monitoring) ────────────────────
        self._write_status()

    def _write_status(self):
        """Write status.json atomically to the run directory."""
        if not self.results_df.is_empty():
            sr = pl.col("skip_reason")
            success_df = self.results_df.filter(sr.is_null() & pl.col("valid_pose_found"))
            n_total = len(self.results_df)
            n_success = len(success_df)
            n_skipped_2d = len(self.results_df.filter(pl.col("skip_reason") == "failed_2d_match"))
            n_skipped_filter = len(
                self.results_df.filter(pl.col("skip_reason") == "failed_medchem_filter")
            )
            n_invalid = len(self.results_df.filter(pl.col("skip_reason") == "invalid_molecule"))
            n_budget_exhausted = len(
                self.results_df.filter(pl.col("skip_reason") == "budget_exhausted")
            )
            n_attempted = n_total - n_invalid - n_skipped_2d - n_skipped_filter - n_budget_exhausted
            best_reward = float(success_df["reward_score"].max()) if n_success > 0 else 0.0
            best_norm = float(success_df["norm_score"].max()) if n_success > 0 else 0.0
            best_docking = (
                float(success_df["docking_score"].min()) if n_success > 0 else float("nan")
            )
        else:
            n_total = 0
            n_success = 0
            n_skipped_2d = 0
            n_skipped_filter = 0
            n_invalid = 0
            n_attempted = 0
            best_reward = 0.0
            best_norm = 0.0
            best_docking = float("nan")

        def _json_clean(v):
            if isinstance(v, float) and (math.isnan(v) or math.isinf(v)):
                return None
            if not isinstance(v, (str, int, float, bool, type(None))):
                return str(v)
            return v

        status = {
            "schema_version": 1,
            "benchmark": getattr(self, "benchmark_name", ""),
            "model": getattr(self, "_model", None),
            "fragment_smiles": getattr(self, "fragment_smiles", ""),
            "budget_total": getattr(self, "max_budget", None),
            "budget_used": getattr(self, "budget_used", 0),
            "generation_round": getattr(self, "_generation_round", 0),
            "n_molecules_total": n_total,
            "n_molecules_invalid": n_invalid,
            "n_molecules_skipped_2d": n_skipped_2d,
            "n_molecules_skipped_filter": n_skipped_filter,
            "n_molecules_attempted": n_attempted,
            "n_molecules_success": n_success,
            "best_reward_score": best_reward,
            "best_norm_score": best_norm,
            "best_docking_score": best_docking,
            "require_pose_rmsd": getattr(self, "require_pose_rmsd", True),
            "rmsd_threshold": getattr(self, "rmsd_threshold", 2.0),
            "clip_reward_upper_bound": getattr(self, "_clip_reward_upper_bound", True),
        }
        status_clean = {k: _json_clean(v) for k, v in status.items()}

        tmp_file = tempfile.NamedTemporaryFile(
            mode="w",
            dir=self._run_dir,
            prefix=".status_",
            suffix=".tmp",
            delete=False,
        )
        tmp_path = Path(tmp_file.name)
        try:
            json.dump(status_clean, tmp_file, indent=2, allow_nan=False)
            tmp_file.flush()
            os.fsync(tmp_file.fileno())
            tmp_file.close()
            os.replace(tmp_path, self._run_dir / "status.json")
        except Exception:
            tmp_file.close()
            if tmp_path.exists():
                try:
                    tmp_path.unlink()
                except OSError:
                    pass
            raise
